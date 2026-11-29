# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in checks against a disposable PostgreSQL database, never a deployed service."""

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.lifecycle import Lifecycle
from geonemo.knowledge.embedding_retrieval.registry import PostgresRegistry


@pytest.fixture
def registry():
    url = os.environ.get("GEONEMO_RETRIEVAL_TEST_DATABASE_URL")
    if not url:
        pytest.skip("disposable retrieval PostgreSQL fixture not configured")
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    if conninfo_to_dict(url).get("dbname") != "retrieval_qualification":
        pytest.fail("retrieval integration tests require the disposable qualification database")
    registry = PostgresRegistry(url)
    registry.migrate()
    corpus = "qualification-" + uuid4().hex
    try:
        yield registry, corpus
    finally:
        with psycopg.connect(url) as connection:
            connection.execute(
                "DELETE FROM geonemo_retrieval.records WHERE corpus_id=%s", (corpus,)
            )


def test_transaction_rollback_and_bounded_pages(registry):
    store, corpus = registry
    with store.transaction(corpus) as tx:
        tx.put(corpus, "test", "a", {"value": 1})
        tx.put(corpus, "test", "b", {"value": 2})
    with pytest.raises(RuntimeError, match="interrupted"):
        with store.transaction(corpus) as tx:
            tx.put(corpus, "test", "a", {"value": 99})
            raise RuntimeError("interrupted")
    with store.transaction(corpus) as tx:
        assert tx.page(corpus, "test", limit=1) == [("a", {"value": 1})]
        assert tx.page(corpus, "test", after="a", limit=1) == [("b", {"value": 2})]
    with pytest.raises(RuntimeError, match="requires its corpus"):
        store.get(corpus, "test", "a")


def test_receipt_batch_observes_committed_state_without_writer_lock(registry):
    store, corpus = registry
    with store.transaction(corpus) as tx:
        tx.put(corpus, "dataset_fragment", "a", {"value": 1})
        tx.put(corpus, "dataset_fragment", "b", {"value": 2})
        tx.put(corpus, "other", "a", {"value": 99})
    # A separate reader can fetch committed receipts while a writer holds the
    # corpus lock. Its single statement cannot expose that writer's partial state.
    reader = PostgresRegistry(store.database_url)
    with store.transaction(corpus) as tx:
        tx.put(corpus, "dataset_fragment", "a", {"value": 3})
        assert reader.read_many(corpus, "dataset_fragment", ["a", "b", "missing"]) == {
            "a": {"value": 1},
            "b": {"value": 2},
        }
    assert reader.read_many(corpus, "dataset_fragment", ["a"]) == {"a": {"value": 3}}
    with store.transaction(corpus) as tx:
        tx.delete(corpus, "dataset_fragment", "a")
    assert reader.read_many(corpus, "dataset_fragment", ["a"]) == {}
    assert reader.read_many(corpus + "-other", "dataset_fragment", ["b"]) == {}


def test_workspace_inventory_reads_committed_compact_state_without_writer_lock(registry):
    store, corpus = registry
    with store.transaction(corpus) as tx:
        tx.put(corpus, "corpus", corpus, {"id": corpus})
        tx.put(corpus, "dataset", "visibility", {"datasets": []})
        tx.put(corpus, "metadata", "display", {"display_name": "Committed"})
        tx.put(corpus, "artifact", "private", {"private": True})
        for owner in ["alice", "bob"]:
            tx.put(corpus, "job", owner, {"request": {"owner_id": owner}, "state": "running"})
    reader = PostgresRegistry(store.database_url)
    with store.transaction(corpus) as tx:
        tx.put(corpus, "metadata", "display", {"display_name": "Pending"})
        rows = {
            identifier: (records, jobs)
            for identifier, records, jobs in reader.workspace_inventory("alice")
        }
        assert rows[corpus] == (
            {
                "corpus": {"id": corpus},
                "visibility": {"datasets": []},
                "display": {"display_name": "Committed"},
            },
            {"running": 1},
        )
    rows = {identifier: records for identifier, records, _ in reader.workspace_inventory("alice")}
    assert rows[corpus]["display"]["display_name"] == "Pending"


def test_mutation_gate_waits_for_dataset_provisioning_commit(registry):
    from concurrent.futures import TimeoutError
    from threading import Event
    from types import SimpleNamespace

    from geonemo.knowledge.embedding_retrieval.service import RetrievalService

    store, corpus = registry
    reader = PostgresRegistry(store.database_url)
    service = SimpleNamespace(dataset_corpora=object(), lifecycle=SimpleNamespace(registry=reader))
    started = Event()

    def attempt():
        started.set()
        with pytest.raises(RetrievalError, match="host-local import") as error:
            RetrievalService._writable(service, corpus)
        assert error.value.code == "FIXED_CORPUS"

    with ThreadPoolExecutor(max_workers=1) as workers:
        with store.transaction(corpus) as tx:
            tx.put(corpus, "dataset", "binding", {"state": "provisioning"})
            pending = workers.submit(attempt)
            assert started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                pending.result(timeout=0.1)
        pending.result(timeout=5)


def test_concurrent_writers_serialize_without_lost_updates(registry):
    store, corpus = registry
    with store.transaction(corpus) as tx:
        tx.put(corpus, "test", "counter", {"value": 0})

    def increment(_):
        # Independent registry instances/connections model separate workers.
        worker = PostgresRegistry(store.database_url)
        with worker.transaction(corpus) as tx:
            value = tx.get(corpus, "test", "counter")
            tx.put(corpus, "test", "counter", {"value": value["value"] + 1})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(increment, range(20)))
    with store.transaction(corpus) as tx:
        assert tx.get(corpus, "test", "counter") == {"value": 20}


def test_restart_preserves_outbox_and_fences_expired_worker(registry):
    from geonemo.knowledge.embedding_retrieval.reference import MemorySources

    store, corpus = registry
    now = [100.0]
    lifecycle = Lifecycle(store, clock=lambda: now[0])
    source = MemorySources().add("gkb", "document", b"persisted source")
    lifecycle.create_corpus(corpus, maintained=True, automatic=True)
    lifecycle.reconcile(corpus, [source], watermark="source-cursor")
    job = lifecycle.submit(
        corpus,
        source=source,
        recipe_id="recipe",
        space_id="space",
        grant_id="disposable",
        idempotency_key="request",
    )
    claim = lifecycle.claim(corpus, job["id"], "first", seconds=10)
    now[0] += 11
    restarted = Lifecycle(PostgresRegistry(store.database_url), clock=lambda: now[0])
    recovered = restarted.claim(corpus, job["id"], "replacement")
    assert recovered["epoch"] > claim["epoch"]
    with pytest.raises(RetrievalError, match="no longer owns"):
        lifecycle.checkpoint(corpus, job["id"], claim["epoch"])
    assert restarted.corpus(corpus)["source_watermark"] == "source-cursor"
    with restarted.registry.transaction(corpus) as tx:
        assert len(tx.page(corpus, "outbox")) == 1


def test_dispatch_discovers_queued_and_expired_jobs(registry):
    from geonemo.knowledge.embedding_retrieval.reference import MemorySources

    store, corpus = registry
    now = [100.0]
    lifecycle = Lifecycle(store, clock=lambda: now[0])
    source = MemorySources().add("gkb", "dispatch", b"source")
    lifecycle.create_corpus(corpus, maintained=True)
    lifecycle.reconcile(corpus, [source])
    job = lifecycle.submit(
        corpus,
        source=source,
        recipe_id="recipe",
        space_id="space",
        grant_id="fixture",
        idempotency_key="dispatch",
    )
    assert job["id"] in {row["id"] for row in store.runnable(now=now[0])}
    lifecycle.claim(corpus, job["id"], "worker", seconds=10)
    assert job["id"] not in {row["id"] for row in store.runnable(now=now[0])}
    now[0] += 11
    assert job["id"] in {row["id"] for row in store.runnable(now=now[0])}


def test_shared_corpus_and_source_artifact_pages_are_bounded(registry):
    from dataclasses import asdict

    from geonemo.knowledge.embedding_retrieval.reference import MemorySources

    store, corpus = registry
    lifecycle = Lifecycle(store)
    lifecycle.create_corpus(corpus)
    source = MemorySources().add("gkb", "a", b"known")
    lifecycle.reconcile(corpus, [source], initial=True)
    assert store.corpora(source_key=source.key, limit=1)[0]["id"] == corpus
    assert store.corpora(source_key="missing", limit=1) == []
    assert all(row["id"] > corpus for row in store.corpora(after=corpus, limit=1))
    assert store.corpora(after=corpus[:-1], limit=1)[0]["id"] == corpus
    with store.transaction(corpus) as tx:
        tx.put(corpus, "artifact", "a", {"representation": {"source": asdict(source)}})
        tx.put(corpus, "artifact", "b", {"representation": {"source": {"authority": "other"}}})
        assert [key for key, _ in tx.artifacts(corpus, source, limit=1)] == ["a"]
        assert tx.artifacts(corpus, source, after="a") == []
        assert [key for key, _ in tx.artifacts(corpus, None, limit=1)] == ["a"]
    with pytest.raises(ValueError):
        store.corpora(limit=0)


def test_prepared_job_restarts_from_postgres_and_immutable_shard(registry, tmp_path):
    import base64
    import hashlib
    import json
    from contextlib import nullcontext

    from geonemo.client.retrieval import PreparedImportCreate
    from geonemo.core.access.security import Principal
    from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
    from geonemo.knowledge.embedding_retrieval.contracts import EmbeddingSpace, Recipe
    from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
    from geonemo.knowledge.embedding_retrieval.host import RetrievalHost
    from geonemo.knowledge.embedding_retrieval.reference import FixtureEncoder, MemorySources
    from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile

    store, corpus = registry
    sources = MemorySources()
    source = sources.add("gkb", "prepared-restart", b"canonical source")
    recipe = Recipe("producer", "fixture:1", "text/plain", "text/utf8-v1")
    space = EmbeddingSpace("synthetic-offline-fixture", "fixture:1", recipe.id, 8)
    index = ExactIndex()

    def forbidden(*args, **kwargs):
        pytest.fail("durable producer job reopened source/preparation")

    def compose(database):
        return RetrievalHost(
            database,
            FilesystemArtifacts(tmp_path),
            index,
            {"gkb": sources},
            [recipe],
            [space],
            [RetrievalProfile((space.id,))],
            {recipe.preparer: forbidden},
            {space.id: FixtureEncoder()},
            authorize=lambda *args: None,
            execution_grant=lambda *args: "private-fixture-grant",
            admit=lambda *args: nullcontext(),
            query_admit=lambda *args: nullcontext(),
            maintenance_admit=lambda *args: nullcontext(),
            allow_prepared_inputs=True,
        )

    first = compose(store)
    first.lifecycle.create_corpus(corpus)
    first.lifecycle.reconcile(corpus, [source], initial=True)
    content = b"known prepared input"
    request = PreparedImportCreate(
        source_key=source.key,
        recipe_id=recipe.id,
        space_id=space.id,
        execution_setup_id="fixture",
        idempotency_key="prepared-restart",
        producer="offline",
        producer_revision="a" * 40,
        items=[
            {
                "locator_json": '{"member":0}',
                "schema_id": recipe.output_schema,
                "content_digest": hashlib.sha256(content).hexdigest(),
                "content_base64": base64.b64encode(content).decode(),
            }
        ],
    )
    owner = Principal("fixture-owner", frozenset({"tools:execute"}))
    submitted = first.service.submit_prepared(owner, corpus, request)
    restarted = compose(PostgresRegistry(store.database_url))
    assert restarted.service.submit_prepared(owner, corpus, request) == submitted
    persisted = restarted.lifecycle.job(corpus, submitted["id"])
    assert "content_base64" not in json.dumps(persisted["request"])
    sources.read = forbidden
    completed = restarted.worker.pipeline.run(corpus, submitted["id"], recipe, space)
    assert completed["state"] == "completed"
    assert len(completed["receipts"]["artifacts"]) == 1


def test_gkb_source_page_uses_project_and_keyset_boundaries(registry, monkeypatch):
    from contextlib import contextmanager

    import psycopg

    from geonemo.knowledge.gkb.catalog import PostgresArtifactCatalog

    store, _ = registry
    with psycopg.connect(store.database_url) as connection:
        # Session-local metadata is enough to exercise the actual bounded SQL;
        # canonical source resolution remains a separate adapter contract.
        connection.execute(
            "CREATE TEMP TABLE gkb_artifacts "
            "(artifact_id text PRIMARY KEY, project_id text NOT NULL)"
        )
        connection.cursor().executemany(
            "INSERT INTO gkb_artifacts VALUES (%s,%s)",
            [("a", "coast"), ("b", "outside"), ("c", "coast"), ("d", "coast")],
        )

        @contextmanager
        def connect():
            yield connection

        catalog = PostgresArtifactCatalog(store.database_url)
        monkeypatch.setattr(catalog, "verify_schema", lambda: None)
        monkeypatch.setattr(catalog, "_connect", connect)
        assert catalog.source_page("coast", limit=1) == ["a"]
        assert catalog.source_page("coast", after="a", limit=1) == ["c"]
        assert catalog.source_page("coast", after="c", limit=1) == ["d"]
        assert catalog.source_page("coast", after="d", limit=1) == []
        assert catalog.source_page("coast' OR true --", limit=1) == []
        connection.execute("ALTER TABLE gkb_artifacts ADD COLUMN commit_sequence bigint")
        connection.execute(
            "UPDATE gkb_artifacts SET commit_sequence=CASE artifact_id "
            "WHEN 'a' THEN 1 WHEN 'b' THEN 99 WHEN 'c' THEN 2 ELSE 3 END"
        )
        assert catalog.source_watermark("coast") == "3"
        assert catalog.source_watermark("outside") == "99"
        assert catalog.source_watermark("missing") == "0"
        with pytest.raises(ValueError, match="budget"):
            catalog.source_page("coast", limit=257)


def test_dataset_operation_lock_excludes_other_writer_but_allows_reads(registry):
    store, corpus = registry
    other = PostgresRegistry(store.database_url)
    with store.exclusive(corpus):
        with pytest.raises(RuntimeError, match="already running"):
            with other.exclusive(corpus):
                pytest.fail("second dataset writer was admitted")
        with other.transaction(corpus) as tx:
            tx.put(corpus, "test", "readable", {"value": 1})
        with other.exclusive(corpus + "-independent"):
            pass
    # Closing the first operation releases its session lock for a fresh worker.
    with other.exclusive(corpus):
        with other.transaction(corpus) as tx:
            assert tx.get(corpus, "test", "readable") == {"value": 1}


def test_dataset_operation_interruption_releases_session_lock(registry):
    store, corpus = registry
    with pytest.raises(OSError, match="interrupted"):
        with store.exclusive(corpus):
            raise OSError("interrupted")
    with PostgresRegistry(store.database_url).exclusive(corpus):
        pass


@pytest.mark.parametrize("interrupted_kind", ["source", "outbox"])
def test_initial_corpus_capture_is_atomic_and_retryable_after_restart(
    registry, monkeypatch, interrupted_kind
):
    from geonemo.knowledge.embedding_retrieval.reference import MemorySources

    store, corpus = registry
    authority = MemorySources()
    sources = [authority.add("gkb", str(index), b"canonical source") for index in range(2)]
    put = store.put
    writes = 0

    def interrupted(corpus_id, kind, key, value):
        nonlocal writes
        put(corpus_id, kind, key, value)
        if kind == interrupted_kind:
            writes += 1
            if writes == 2:
                raise OSError("interrupted initial capture")

    monkeypatch.setattr(store, "put", interrupted)
    with pytest.raises(OSError, match="interrupted initial capture"):
        Lifecycle(store).create_corpus(corpus, sources=sources)
    restarted = Lifecycle(PostgresRegistry(store.database_url))
    with restarted.registry.transaction(corpus) as tx:
        assert tx.get(corpus, "corpus", corpus) is None
        assert tx.page(corpus, "source") == []
        assert tx.page(corpus, "outbox") == []
    created = restarted.create_corpus(corpus, sources=sources)
    assert created["revision"] == 1 and created["counts"]["sources"] == 2
    with restarted.registry.transaction(corpus) as tx:
        assert len(tx.page(corpus, "source")) == 2
        assert len(tx.page(corpus, "outbox")) == 2
    with pytest.raises(RetrievalError, match="already exists"):
        restarted.create_corpus(corpus, sources=sources)
