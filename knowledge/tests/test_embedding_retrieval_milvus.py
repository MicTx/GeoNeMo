# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline projection tests: shared batching, durable receipts and fail-closed publication."""

import hashlib
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import pytest

from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import (
    EmbeddingSpace,
    PreparedInput,
    Recipe,
    Representation,
    RetrievalError,
    SourceRevision,
    canonical,
)
from geonemo.knowledge.embedding_retrieval.milvus import MilvusBatchIndex
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry


class Client:
    def __init__(self):
        self.rows = {}
        self.calls = []
        self.hits = []
        self.loaded = False

    def upsert(self, collection, rows):
        self.calls.append((collection, len(rows)))
        self.rows.update({row["id"]: row for row in rows})

    def flush(self, collection, **kwargs):
        self.calls.append(("flush", collection))

    def get_collection_stats(self, collection):
        return {"row_count": len(self.rows)}

    def describe_index(self, collection, name):
        return {"state": "Finished", "pending_index_rows": 0, "indexed_rows": len(self.rows)}

    def list_indexes(self, collection):
        return [
            "vector",
            "corpus",
            "active",
            "authority",
            "source_id",
            "media_type",
            "metadata_keys",
            "metadata_public",
            "metadata_types_public",
        ]

    def load_collection(self, collection, **kwargs):
        if kwargs.get("refresh") and not self.loaded:
            raise RuntimeError("pinned coordinator rejects refresh before initial load")
        self.loaded = True

    def _get_connection(self):
        return self

    def get_query_segment_info(self, collection, **kwargs):
        from types import SimpleNamespace

        return [SimpleNamespace(segmentID=1)]

    def search(self, collection, **kwargs):
        self.query = kwargs
        return [self.hits]


@pytest.fixture
def projection(tmp_path):
    recipe = Recipe("fixture", "fixture-v1", "text/plain", "text/utf8-v1")
    space = EmbeddingSpace(
        "synthetic-offline-fixture", "fixture-v1", recipe.id, 32, metric="squared_l2"
    )
    store, registry, client, now = (
        FilesystemArtifacts(tmp_path),
        MemoryRegistry(),
        Client(),
        [100.0],
    )

    def verify(collection, batch_id, description):
        return {
            "collection": collection,
            "batch_id": batch_id,
            "gpu_constructed": True,
            "segment_ids": [1],
            "bundle_digest": "fixture-only",
        }

    index = MilvusBatchIndex(
        client,
        registry,
        store,
        admit=lambda *args: nullcontext(),
        verify_build=verify,
        clock=lambda: now[0],
    )
    scope, _ = index._scope(space)
    with registry.transaction(scope) as tx:
        tx.put(scope, "configuration", "space", asdict(space))

    def stage(n, count=256, *, job_id=None, attempt=None):
        source = SourceRevision("fixture", f"source-{n}", "revision", "text/plain")
        inputs = []
        for i in range(count):
            content = f"{n}:{i}".encode()
            inputs.append(
                PreparedInput(
                    Representation(
                        source,
                        recipe.id,
                        canonical({"position": i}),
                        hashlib.sha256(content).hexdigest(),
                        recipe.output_schema,
                    ),
                    content,
                )
            )
        refs = store.write(
            inputs,
            [[float(i)] * 32 for i in range(count)],
            space,
            attempt_id=attempt or f"attempt-{n}",
        )
        return index.build("corpus", 1, space, refs, store, job_id=job_id), refs

    return index, client, space, now, stage


def test_small_jobs_wait_then_share_one_physical_construction_batch(projection):
    index, client, space, _, stage = projection
    first, refs = stage(0)
    assert not index.ready(first)
    assert index.flush(space)["state"] == "waiting"
    assert client.rows == {}
    generations = [first] + [stage(i)[0] for i in range(1, 4)]
    result = index.flush(space)
    assert result["state"] == "ready" and result["vectors"] == 1024
    assert all(index.ready(g) for g in generations)
    collections = {collection for collection, _ in client.calls if collection != "flush"}
    assert len(collections) == 1
    assert all(size <= 256 for collection, size in client.calls if collection != "flush")
    assert index.flush(space)["vectors"] == 0
    # Replaying staged receipts never writes vectors or creates a new generation.
    assert index.build("corpus", 1, space, refs, index.store) == first


def test_competing_queued_jobs_publish_only_selected_generation_through_worker(projection):
    from types import SimpleNamespace

    from geonemo.knowledge.embedding_retrieval.lifecycle import Lifecycle
    from geonemo.knowledge.embedding_retrieval.pipeline import Pipeline
    from geonemo.knowledge.embedding_retrieval.serving import root
    from geonemo.knowledge.embedding_retrieval.worker import Worker

    index, client, space, now, stage = projection
    lifecycle = Lifecycle(index.registry, clock=lambda: now[0])
    lifecycle.create_corpus("corpus", maintained=True)
    source = SourceRevision("fixture", "source-0", "revision", "text/plain")
    lifecycle.reconcile("corpus", [source])
    recipe = Recipe("fixture", "fixture-v1", "text/plain", "text/utf8-v1")
    jobs, staged = [], []
    for number in range(4):
        job = lifecycle.submit(
            "corpus",
            source=source,
            recipe_id=recipe.id,
            space_id=space.id,
            grant_id="offline-only",
            idempotency_key=f"competing-{number}",
        )
        generation, refs = stage(0, job_id=job["id"], attempt=job["attempt_id"])
        claimed = lifecycle.claim("corpus", job["id"], "retention")
        lifecycle.persist("corpus", job["id"], claimed["epoch"], refs)
        lifecycle.defer_index("corpus", job["id"], claimed["epoch"])
        jobs.append(job)
        staged.append((generation, refs))
    scope, _ = index._scope(space)
    frozen = []
    verify = index.verify_build

    def capture_frozen(*args):
        with index.registry.transaction(scope) as tx:
            frozen.append(tx.get(scope, "build", "active"))
        return verify(*args)

    index.verify_build = capture_frozen
    assert index.flush(space)["vectors"] == 1024
    index.verify_build = verify
    assert {row["generation"] for row in client.rows.values() if row["active"]} == {
        staged[-1][0].id
    }
    pipeline = Pipeline(
        lifecycle,
        {"fixture": SimpleNamespace(eligible=lambda rows, **_: {r.id for r in rows})},
        {},
        {},
        index.store,
        index,
        admit=lambda *args: nullcontext(),
    )
    worker = Worker(pipeline, {recipe.id: recipe}, {space.id: space})
    worker.run_once()
    assert [lifecycle.job("corpus", job["id"])["state"] for job in jobs] == [
        "failed",
        "failed",
        "failed",
        "completed",
    ]
    assert all(
        lifecycle.job("corpus", job["id"])["error"] == "SUPERSEDED_GENERATION" for job in jobs[:-1]
    )
    assert all(lifecycle.job("corpus", job["id"])["receipts"]["artifacts"] for job in jobs)
    with index.registry.transaction("corpus") as tx:
        value = root(tx, "corpus")
        assert value["state"] == "ready" and value["barriers"] == 0
        assert value["spaces"][space.id] == {"complete_sources": 1, "vectors": 256}
    active = next(row for row in client.rows.values() if row["active"])
    client.hits = [{"id": active["id"], "distance": 0.0, "entity": active}]
    assert (
        index.search_corpus("corpus", space, [0.0] * 32, limit=1)[0].artifact.id
        == active["artifact"]
    )
    # A replay of an older intent cannot reselect it or make it publishable.
    first, refs = staged[0]
    assert index.build("corpus", 1, space, refs, index.store, job_id=jobs[0]["id"]) == first
    with pytest.raises(RetrievalError) as error:
        index.ready(first)
    assert error.value.code == "SUPERSEDED_GENERATION"
    # Re-enter after row readiness/publication but before final build cleanup.
    # Superseded rows are frozen members too, and must remain inactive on replay.
    calls = len(client.calls)
    with index.registry.transaction(scope) as tx:
        tx.put(scope, "build", "active", frozen[0])
    assert index.flush(space)["batch_id"] == frozen[0]["batch_id"]
    assert len(client.calls) == calls
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "ready"
        assert root(tx, "corpus")["barriers"] == 0


def test_selection_change_after_frozen_write_cannot_publish_and_requires_gpu_cleanup(projection):
    from geonemo.knowledge.embedding_retrieval.serving import generation_published, root

    index, client, space, now, stage = projection
    staged = [stage(i) for i in range(4)]
    old, refs = staged[0]
    verify = index.verify_build
    newer = []

    def supersede_after_write(*args):
        newer.append(stage(0, job_id="replacement", attempt="replacement"))
        return verify(*args)

    index.verify_build = supersede_after_write
    assert index.flush(space)["state"] == "ready"
    index.verify_build = verify
    with index.registry.transaction("corpus") as tx:
        for generation, members in staged[1:]:
            generation_published(tx, "corpus", generation, members, len(members))
    with pytest.raises(RetrievalError) as error:
        with index.registry.transaction("corpus") as tx:
            generation_published(tx, "corpus", old, refs, len(refs))
    assert error.value.code == "SUPERSEDED_GENERATION"
    assert index.flush(space)["state"] == "waiting"
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "updating"
    extras = [stage(i) for i in range(4, 6)]
    assert index.flush(space)["state"] == "ready"
    with index.registry.transaction("corpus") as tx:
        for generation, members in newer + extras:
            generation_published(tx, "corpus", generation, members, len(members))
        assert root(tx, "corpus")["state"] == "ready"
    assert not any(row["active"] for row in client.rows.values() if row["generation"] == old.id)


def test_staged_selection_crash_replays_without_reselecting_older_job(projection, monkeypatch):
    from geonemo.knowledge.embedding_retrieval.serving import generation_published, root

    index, client, space, _, stage = projection
    put = index.registry.put

    def interrupt_before_queue(corpus, kind, key, value):
        if kind == "pending":
            raise RuntimeError("crash after selection commit")
        return put(corpus, kind, key, value)

    monkeypatch.setattr(index.registry, "put", interrupt_before_queue)
    with pytest.raises(RuntimeError, match="selection commit"):
        stage(0, job_id="old-job", attempt="old-attempt")
    scope, _ = index._scope(space)
    with index.registry.transaction(scope) as tx:
        assert tx.page(scope, "pending") == []
        assert tx.page(scope, "generation")[0][1]["state"] == "staged"
    monkeypatch.setattr(index.registry, "put", put)
    staged = [stage(0, job_id=f"job-{n}", attempt=f"attempt-{n}") for n in range(1, 4)]
    old, _ = stage(0, job_id="old-job", attempt="old-attempt")
    assert index.flush(space)["vectors"] == 1024
    selected, refs = staged[-1]
    with index.registry.transaction("corpus") as tx:
        generation_published(tx, "corpus", selected, refs, len(refs))
        assert root(tx, "corpus")["state"] == "ready"
    assert {row["generation"] for row in client.rows.values() if row["active"]} == {selected.id}
    with pytest.raises(RetrievalError) as error:
        index.ready(old)
    assert error.value.code == "SUPERSEDED_GENERATION"


def test_cancelled_selection_before_write_constructs_inactive_and_resolves_barrier(projection):
    from geonemo.knowledge.embedding_retrieval.serving import root

    index, client, space, _, stage = projection
    staged = [stage(0, job_id=f"job-{n}", attempt=f"attempt-{n}") for n in range(4)]
    with index.registry.transaction("corpus") as tx:
        tx.put("corpus", "job", "job-3", {"state": "cancelled", "request": {}})
    assert index.flush(space)["vectors"] == 1024
    assert all(not row["active"] for row in client.rows.values())
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "ready"
        assert tx.get("corpus", "artifact", staged[-1][1][0].id) is not None
    assert index.flush(space)["vectors"] == 0
    with pytest.raises(RetrievalError) as error:
        index.ready(staged[-1][0])
    assert error.value.code == "SUPERSEDED_GENERATION"


def test_cancelled_replacement_preserves_published_rows_and_requires_actual_minimum(projection):
    from geonemo.knowledge.embedding_retrieval.serving import generation_published, root

    index, client, space, _, stage = projection
    initial = [stage(n) for n in range(4)]
    index.flush(space)
    with index.registry.transaction("corpus") as tx:
        for generation, refs in initial:
            generation_published(tx, "corpus", generation, refs, len(refs))
    stage(0, job_id="cancelled", attempt="cancelled")
    stage(4)
    stage(5)
    with index.registry.transaction("corpus") as tx:
        tx.put("corpus", "job", "cancelled", {"state": "cancelled", "request": {}})
    calls = len(client.calls)
    result = index.flush(space)
    assert result["state"] == "waiting" and result["vectors"] == 768
    assert len(client.calls) == calls
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "ready"
    stage(6)
    assert index.flush(space)["vectors"] == 1024
    assert all(
        row["active"] for row in client.rows.values() if row["generation"] == initial[0][0].id
    )


@pytest.mark.parametrize("newer_state", [None, "pending", "ready"])
def test_cancel_after_activation_restores_counted_predecessor_or_keeps_newer_closure(
    projection, newer_state
):
    from geonemo.knowledge.embedding_retrieval.serving import generation_published, root

    index, client, space, _, stage = projection
    initial = [stage(n) for n in range(4)]

    def publish(staged):
        with index.registry.transaction("corpus") as tx:
            for generation, refs in staged:
                generation_published(tx, "corpus", generation, refs, len(refs))

    index.flush(space)
    publish(initial)
    predecessor = initial[0][0]
    replacement, _ = stage(0, job_id="cancel-during-write", attempt="cancel-during-write")
    extras = [stage(n) for n in (4, 5)]
    with index.registry.transaction("corpus") as tx:
        tx.put("corpus", "job", "cancel-during-write", {"state": "running", "request": {}})
    upsert = client.upsert

    def cancel_after_freeze(*args, **kwargs):
        with index.registry.transaction("corpus") as tx:
            tx.put("corpus", "job", "cancel-during-write", {"state": "cancelled", "request": {}})
        return upsert(*args, **kwargs)

    client.upsert = cancel_after_freeze
    index.flush(space)
    client.upsert = upsert
    publish(extras)
    assert not any(r["active"] for r in client.rows.values() if r["generation"] == predecessor.id)
    newer = [stage(0, job_id="newer", attempt="newer")] if newer_state else []
    if newer_state == "ready":
        # A bounded recovery cursor can reach the old publication on a later pass.
        recover = index.recover
        index.recover = lambda *args: 0
        more = [stage(n) for n in (6, 7)]
        index.flush(space)
        publish(more)
        index.recover = recover
        later = [stage(n) for n in (8, 9, 10)]
    else:
        later = [stage(n) for n in ((6,) if newer_state else (6, 7))]
    assert index.flush(space)["state"] == "ready"
    publish(later)
    if newer_state:
        with index.registry.transaction("corpus") as tx:
            assert root(tx, "corpus")["state"] == "updating"
        publish(newer)
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "ready"
    assert not any(r["active"] for r in client.rows.values() if r["generation"] == replacement.id)
    assert all(
        r["active"] is (newer_state is None)
        for r in client.rows.values()
        if r["generation"] == predecessor.id
    )
    selected = (newer or initial)[0][0]
    assert any(r["active"] for r in client.rows.values() if r["generation"] == selected.id)


def test_missing_gpu_receipt_never_publishes_and_retry_reuses_stable_rows(projection):
    index, client, space, now, stage = projection
    generations = [stage(i)[0] for i in range(4)]
    original = index.verify_build
    index.verify_build = lambda *args: {}
    with pytest.raises(RetrievalError, match="GPU construction"):
        index.flush(space)
    assert not any(index.ready(g) for g in generations)
    original_rows = set(client.rows)
    construction_calls = list(client.calls)
    with pytest.raises(RetrievalError, match="already leased"):
        index.flush(space)
    now[0] += 601
    index.verify_build = original
    assert index.flush(space)["state"] == "ready"
    assert set(client.rows) == original_rows
    assert client.calls == construction_calls


def test_restarted_verifier_finishes_frozen_batch_before_new_generations(projection):
    index, client, space, now, stage = projection
    generations = [stage(i)[0] for i in range(4)]
    verify = index.verify_build
    index.verify_build = lambda *args: {}
    with pytest.raises(RetrievalError):
        index.flush(space)
    scope, _ = index._scope(space)
    with index.registry.transaction(scope) as tx:
        active = tx.get(scope, "build", "active")
    assert active["flushed"] and active["index_description"]["indexed_rows"] == 1024
    later = stage(4)[0]
    calls = list(client.calls)
    now[0] += 601
    restarted = MilvusBatchIndex(
        client,
        index.registry,
        index.store,
        admit=lambda *args: nullcontext(),
        verify_build=verify,
        clock=lambda: now[0],
    )
    result = restarted.flush(space)
    assert result["batch_id"] == active["batch_id"] and result["vectors"] == 1024
    assert client.calls == calls
    assert all(restarted.ready(g) for g in generations)
    assert not restarted.ready(later)
    with index.registry.transaction(scope) as tx:
        assert tx.get(scope, "build", "active") is None
    assert restarted.flush(space)["vectors"] == 256


def test_uncertain_flush_replays_same_intent_and_does_not_absorb_later_work(projection):
    index, client, space, now, stage = projection
    generations = [stage(i)[0] for i in range(4)]
    flush = client.flush

    def unavailable(*args, **kwargs):
        raise RuntimeError("transport interrupted")

    client.flush = unavailable
    with pytest.raises(RuntimeError, match="interrupted"):
        index.flush(space)
    row_ids = set(client.rows)
    later = stage(4)[0]
    now[0] += 601
    client.flush = flush
    assert index.flush(space)["vectors"] == 1024
    assert set(client.rows) == row_ids
    assert all(index.ready(g) for g in generations) and not index.ready(later)


def test_expired_flush_cannot_checkpoint_completed_construction(projection):
    index, client, space, now, stage = projection
    generations = [stage(i)[0] for i in range(4)]
    flush = client.flush

    def expired(*args, **kwargs):
        flush(*args, **kwargs)
        now[0] += 601

    client.flush = expired
    with pytest.raises(RetrievalError, match="lease was lost"):
        index.flush(space)
    scope, _ = index._scope(space)
    with index.registry.transaction(scope) as tx:
        assert tx.get(scope, "build", "active")["flushed"] is False
    assert not any(index.ready(g) for g in generations)


def test_expired_builder_cannot_publish(projection):
    index, _, space, now, stage = projection
    generations = [stage(i)[0] for i in range(4)]
    original = index.verify_build

    def delayed(*args):
        now[0] += 601
        return original(*args)

    index.verify_build = delayed
    with pytest.raises(RetrievalError, match="lease was lost"):
        index.flush(space)
    assert not any(index.ready(g) for g in generations)


def test_construction_reads_four_shards_for_1024_vectors(projection, monkeypatch):
    index, client, space, _, stage = projection
    for n in range(4):
        stage(n)
    opened, original = [], Path.open

    def counted(path, mode="r", *args, **kwargs):
        if path.parent == index.store.root and mode == "rb":
            opened.append(path.name)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    assert index.flush(space)["vectors"] == 1024
    assert len(opened) == len(set(opened)) == 4
    assert len(client.rows) == 1024
    for row in client.rows.values():
        assert len(set(row["vector"])) == 1


def test_constructible_batch_fences_before_first_upsert_and_waits_for_publication(projection):
    from geonemo.knowledge.embedding_retrieval.serving import generation_published, root

    index, client, space, _, stage = projection
    staged = [stage(i) for i in range(4)]
    observed = []
    original = client.upsert

    def guarded(*args, **kwargs):
        with index.registry.transaction("corpus") as tx:
            observed.append(root(tx, "corpus")["state"])
        return original(*args, **kwargs)

    client.upsert = guarded
    index.flush(space)
    assert observed and set(observed) == {"updating"}
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "updating"
        for generation, refs in staged:
            generation_published(tx, "corpus", generation, refs, len(refs))
        assert root(tx, "corpus")["state"] == "ready"


def test_small_retirement_leaves_sealed_rows_until_constructible_batch(projection):
    from geonemo.knowledge.embedding_retrieval.serving import generation_published, root

    index, client, space, _, stage = projection
    staged = [stage(i) for i in range(4)]
    index.flush(space)
    with index.registry.transaction("corpus") as tx:
        for generation, refs in staged:
            generation_published(tx, "corpus", generation, refs, len(refs))
        version = root(tx, "corpus")["version"]
    source = staged[0][1][0].representation.source
    index.retire("corpus", space, source.key)
    prior_calls = len(client.calls)
    assert index.flush(space)["state"] == "waiting"
    assert len(client.calls) == prior_calls
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["version"] == version
    assert all(row["active"] for row in client.rows.values())
    for i in range(4, 8):
        stage(i)
    assert index.flush(space)["state"] == "ready"
    old_id = staged[0][0].id
    assert all(not row["active"] for row in client.rows.values() if row["generation"] == old_id)


def test_cancelled_ready_publication_recovers_from_originals_without_unsafe_unfence(projection):
    from geonemo.knowledge.embedding_retrieval.lifecycle import Lifecycle
    from geonemo.knowledge.embedding_retrieval.serving import generation_published, root

    index, client, space, _, stage = projection
    lifecycle = Lifecycle(index.registry)
    lifecycle.create_corpus("corpus", maintained=True)
    staged = [stage(i) for i in range(4)]
    lifecycle.reconcile("corpus", [refs[0].representation.source for _, refs in staged])
    scope, _ = index._scope(space)
    first = staged[0][0]
    with index.registry.transaction(scope) as tx:
        row = tx.get(scope, "generation", first.id)
        row["job_id"] = "cancelled-job"
        tx.put(scope, "generation", first.id, row)
    with index.registry.transaction("corpus") as tx:
        tx.put("corpus", "job", "cancelled-job", {"state": "running", "request": {}})
    index.flush(space)
    with index.registry.transaction("corpus") as tx:
        tx.put("corpus", "job", "cancelled-job", {"state": "cancelled", "request": {}})
        for generation, refs in staged[1:]:
            generation_published(tx, "corpus", generation, refs, len(refs))
    prior_calls = len(client.calls)
    assert index.flush(space)["state"] == "waiting"
    assert len(client.calls) == prior_calls
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "updating"
        assert tx.get("corpus", "artifact", staged[0][1][0].id) is not None
    later = [stage(i) for i in range(4, 8)]
    index.flush(space)
    with index.registry.transaction("corpus") as tx:
        for generation, refs in later:
            generation_published(tx, "corpus", generation, refs, len(refs))
        assert root(tx, "corpus")["state"] == "ready"
    assert all(not row["active"] for row in client.rows.values() if row["generation"] == first.id)


def test_collection_query_uses_only_bounded_predicate_and_trusted_receipts(projection):
    from geonemo.knowledge.embedding_retrieval.contracts import identity
    from geonemo.knowledge.embedding_retrieval.serving import generation_published

    index, client, space, _, stage = projection
    staged = [stage(i) for i in range(4)]
    index.flush(space)
    generation, refs = staged[0]
    with index.registry.transaction("corpus") as tx:
        for g, batch in staged:
            generation_published(tx, "corpus", g, batch, len(batch))
    client.hits = [
        {
            "id": identity("index_row", [generation.id, refs[0].id]),
            "distance": 1.0,
            "entity": {
                "artifact": refs[0].id,
                "generation": generation.id,
                "corpus": "corpus",
                "active": True,
            },
        }
    ]
    hits = index.search_corpus("corpus", space, [1.0] * 32, limit=10)
    assert hits[0].artifact == refs[0]
    assert 'corpus == "corpus" and active == true' == client.query["filter"]
    assert refs[0].id not in client.query["filter"]
    assert client.query["ignore_growing"] is True
    assert client.query["search_params"]["params"]["search_list_size"] <= 240
    assert "vector" not in client.query["output_fields"]


@pytest.mark.parametrize("failure", ["failed_scalar", "missing_scalar", "pending_scalar"])
def test_vector_readiness_cannot_publish_without_every_scalar_index(
    projection, monkeypatch, failure
):
    import geonemo.knowledge.embedding_retrieval.milvus as milvus
    from geonemo.knowledge.embedding_retrieval.serving import root

    index, client, space, _, stage = projection
    generations = [stage(i)[0] for i in range(4)]
    original = client.describe_index
    if failure == "missing_scalar":
        client.list_indexes = lambda collection: ["vector"]
    else:

        def describe(collection, name):
            result = original(collection, name)
            if name == "metadata_public":
                result.update(
                    state="Failed" if failure == "failed_scalar" else "Finished",
                    pending_index_rows=1 if failure == "pending_scalar" else 0,
                )
            return result

        client.describe_index = describe
    timestamps = iter([0.0, 1000.0])
    monkeypatch.setattr(milvus.time, "monotonic", lambda: next(timestamps))
    verified = []
    index.verify_build = lambda *args: verified.append(args)
    with pytest.raises(RetrievalError, match="construction timed out"):
        index.flush(space)
    assert not verified and not any(index.ready(generation) for generation in generations)
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "updating"


def test_attested_but_unloaded_segment_never_publishes(projection, monkeypatch):
    import geonemo.knowledge.embedding_retrieval.milvus as milvus
    from geonemo.knowledge.embedding_retrieval.serving import root

    index, client, space, _, stage = projection
    generations = [stage(i)[0] for i in range(4)]
    client.get_query_segment_info = lambda *args, **kwargs: []
    timestamps = iter([0.0, 0.0, 1000.0])
    monkeypatch.setattr(milvus.time, "monotonic", lambda: next(timestamps))
    with pytest.raises(RetrievalError, match="entered serving view"):
        index.flush(space)
    assert not any(index.ready(generation) for generation in generations)
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "updating"


def test_replay_after_workers_published_does_not_recreate_resolved_barriers(projection):
    from geonemo.knowledge.embedding_retrieval.serving import generation_published, root

    index, client, space, now, stage = projection
    staged = [stage(i) for i in range(4)]
    captured = []
    verify = index.verify_build
    scope, _ = index._scope(space)

    def retain_active(*args):
        with index.registry.transaction(scope) as tx:
            captured.append(tx.get(scope, "build", "active"))
        return verify(*args)

    index.verify_build = retain_active
    index.flush(space)
    with index.registry.transaction("corpus") as tx:
        for generation, refs in staged:
            generation_published(tx, "corpus", generation, refs, len(refs))
        version = root(tx, "corpus")["version"]
        assert root(tx, "corpus")["state"] == "ready"
    # Recreate the state of a crash after worker publication but before the
    # construction coordinator deleted its already-flushed active intent.
    with index.registry.transaction(scope) as tx:
        tx.put(scope, "build", "active", captured[0])
    prior = list(client.calls)
    now[0] += 601
    index.flush(space)
    assert client.calls == prior
    with index.registry.transaction("corpus") as tx:
        assert root(tx, "corpus")["state"] == "ready"
        assert root(tx, "corpus")["version"] == version


def test_fifo_retirement_progresses_ahead_of_later_ingress_and_replays_stably(projection):
    from dataclasses import replace

    from geonemo.knowledge.embedding_retrieval.serving import generation_published

    index, client, space, now, stage = projection
    index.policy = replace(index.policy, max_batch=1024)
    staged = [stage(i) for i in range(4)]
    index.flush(space)
    with index.registry.transaction("corpus") as tx:
        for generation, refs in staged:
            generation_published(tx, "corpus", generation, refs, len(refs))
    source = staged[0][1][0].representation.source
    index.retire("corpus", space, source.key)
    later = [stage(i) for i in range(4, 11)]
    scope, _ = index._scope(space)
    with index.registry.transaction(scope) as tx:
        queued = tx.page(scope, "pending", limit=32)
        retirement_id = queued[0][1]["generation_id"]
        assert tx.get(scope, "generation", retirement_id)["retirement"]
    verify = index.verify_build
    index.verify_build = lambda *args: {}
    with pytest.raises(RetrievalError, match="GPU construction"):
        index.flush(space)
    with index.registry.transaction(scope) as tx:
        frozen = tx.get(scope, "build", "active")
        assert frozen["generation_ids"] == [retirement_id] + [g.id for g, _ in later[:3]]
    stage(11)  # Ingress after interruption cannot replace the frozen FIFO head.
    writes = list(client.calls)
    now[0] += 601
    index.verify_build = verify
    assert index.flush(space)["batch_id"] == frozen["batch_id"]
    assert client.calls == writes
    with index.registry.transaction(scope) as tx:
        assert tx.get(scope, "generation", retirement_id)["state"] == "ready"
        assert tx.get(scope, "generation", later[3][0].id)["state"] == "pending"
    assert all(
        not row["active"] for row in client.rows.values() if row["generation"] == staged[0][0].id
    )
