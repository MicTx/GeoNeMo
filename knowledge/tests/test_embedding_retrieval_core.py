# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline identity, durable boundary, fencing and fixed-pipeline contracts."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest

from geonemo.knowledge.embedding_retrieval import EmbeddingSpace, Recipe
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError, canonical
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.lifecycle import Lifecycle
from geonemo.knowledge.embedding_retrieval.pipeline import Budget, Pipeline, artifact_ref
from geonemo.knowledge.embedding_retrieval.reference import (
    FixtureEncoder,
    MemorySources,
    TextChunks,
)
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry


@pytest.fixture
def setup(tmp_path):
    sources = MemorySources()
    source = sources.add("gkb", "document-1", b"coastal observations")
    recipe = Recipe("text-chunks", "fixture@sha256:1", "text/plain", "text/utf8-v1")
    space = EmbeddingSpace("synthetic-offline-fixture", "fixture:1", recipe.id, 8)
    now = [100.0]
    lifecycle = Lifecycle(MemoryRegistry(), clock=lambda: now[0])
    lifecycle.create_corpus("test", maintained=True)
    lifecycle.reconcile("test", [source], watermark="1")
    job = lifecycle.submit(
        "test",
        source=source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="offline-only",
        idempotency_key="test-request",
    )
    artifacts, index = FilesystemArtifacts(tmp_path), ExactIndex()
    pipeline = Pipeline(
        lifecycle,
        {"gkb": sources},
        {recipe.preparer: TextChunks()},
        {space.id: FixtureEncoder()},
        artifacts,
        index,
        admit=lambda job, stage: nullcontext(),
    )
    return sources, source, recipe, space, now, lifecycle, job, artifacts, index, pipeline


def test_contract_identity_distinguishes_scientific_changes(setup):
    _, source, recipe, space, *_ = setup
    assert replace(space, weights_digest="new-weights").id != space.id
    assert replace(space, output="patch-token").id != space.id
    assert replace(recipe, parameters_json=canonical({"characters": 16})).id != recipe.id
    assert replace(source, revision="new-revision").key == source.key
    assert replace(source, revision="new-revision").id != source.id
    assert (
        replace(recipe, parameters_json=' { "b": 2, "a": 1 } ').id
        == replace(
            recipe,
            parameters_json='{"a":1,"b":2}',
        ).id
    )


@pytest.mark.parametrize("vector", [[0] * 8, [float("nan")] * 8, [True] * 8, [1] * 7, [1e39] * 8])
def test_invalid_vectors_never_reach_artifacts(setup, vector):
    _, source, recipe, space, _, _, _, artifacts, _, _ = setup
    inputs = list(TextChunks().prepare(source, b"coastal observations", recipe))
    with pytest.raises(ValueError):
        artifacts.write(inputs, [vector], space, attempt_id="attempt")
    assert list(artifacts.root.iterdir()) == []


def test_pipeline_records_durable_receipts_and_exact_search(setup):
    _, source, recipe, space, _, lifecycle, job, artifacts, index, pipeline = setup
    result = pipeline.run("test", job["id"], recipe, space)
    assert result["state"] == "completed"
    ref = artifact_ref(result["receipts"]["artifacts"][0])
    generation = index.generations[result["receipts"]["generation_id"]]
    vector = artifacts.read(ref, space)
    hits = index.search(generation, space, vector, limit=1, eligible_ids={ref.id})
    assert hits[0].score == pytest.approx(1)
    assert hits[0].artifact.representation.source == source
    assert lifecycle.corpus("test")["manifest_id"] is not None
    assert index.search(generation, space, vector, limit=1, eligible_ids=set()) == []


def test_shard_corruption_and_forged_provenance_are_rejected(setup):
    _, _, recipe, space, _, _, job, artifacts, _, pipeline = setup
    result = pipeline.run("test", job["id"], recipe, space)
    ref = artifact_ref(result["receipts"]["artifacts"][0])
    with pytest.raises(ValueError, match="immutable manifest"):
        artifacts.read(replace(ref, attempt_id="forged"), space)
    with pytest.raises(ValueError, match="identifier"):
        artifacts.read(replace(ref, shard_id="../outside"), space)
    path = artifacts.root / ref.shard_id
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        artifacts.read(ref, space)


def test_expired_worker_cannot_checkpoint_or_publish(setup):
    _, _, _, _, now, lifecycle, job, *_ = setup
    claimed = lifecycle.claim("test", job["id"], "worker-1", seconds=10)
    now[0] += 11
    other = lifecycle.claim("test", job["id"], "worker-2")
    assert other["epoch"] > claimed["epoch"]
    with pytest.raises(RetrievalError, match="no longer owns"):
        lifecycle.checkpoint("test", job["id"], claimed["epoch"], stage="resolved")


def test_unknown_inference_outcome_requires_explicit_attempt(setup):
    _, _, _, _, now, lifecycle, job, *_ = setup
    claimed = lifecycle.claim("test", job["id"], "worker-1", seconds=10)
    lifecycle.checkpoint(
        "test", job["id"], claimed["epoch"], receipts={"inference_started": True}, seconds=10
    )
    now[0] += 11
    paused = lifecycle.claim("test", job["id"], "worker-2")
    assert paused["state"] == "paused"
    assert paused["error"] == "AMBIGUOUS_PROVIDER_OUTCOME"
    with pytest.raises(RetrievalError, match="explicit new attempt"):
        lifecycle.action("test", job["id"], "resume")
    lifecycle.action("test", job["id"], "resume", retry_ambiguous=True)
    retry = lifecycle.claim("test", job["id"], "worker-3")
    assert retry["attempt_id"] != claimed["attempt_id"]


def test_cancel_fences_inflight_worker(setup):
    _, _, _, _, _, lifecycle, job, *_ = setup
    claimed = lifecycle.claim("test", job["id"], "worker")
    lifecycle.action("test", job["id"], "cancel")
    with pytest.raises(RetrievalError):
        lifecycle.checkpoint("test", job["id"], claimed["epoch"], stage="persisted")


def test_cancel_during_artifact_write_cannot_register_originals(setup):
    _, _, recipe, space, _, lifecycle, job, artifacts, _, pipeline = setup
    write = artifacts.write
    retained = []

    def cancelled_write(*args, **kwargs):
        refs = write(*args, **kwargs)
        retained.extend(refs)
        lifecycle.action("test", job["id"], "cancel")
        return refs

    artifacts.write = cancelled_write
    with pytest.raises(RetrievalError, match="no longer owns"):
        pipeline.run("test", job["id"], recipe, space)
    assert retained and artifacts.read(retained[0], space)
    with lifecycle.registry.transaction("test") as tx:
        assert tx.get("test", "artifact", retained[0].id) is None
    assert not lifecycle.job("test", job["id"])["receipts"].get("artifacts")


def test_retry_index_failure_does_not_repeat_inference(setup):
    _, _, recipe, space, now, lifecycle, job, _, index, pipeline = setup
    original = index.build
    calls = []

    class CountingEncoder(FixtureEncoder):
        def encode(self, *args, **kwargs):
            calls.append(1)
            return super().encode(*args, **kwargs)

    pipeline.encoders[space.id] = CountingEncoder()

    def failed(*args, **kwargs):
        raise RuntimeError("interrupted build")

    index.build = failed
    with pytest.raises(RuntimeError, match="interrupted build"):
        pipeline.run("test", job["id"], recipe, space)
    assert lifecycle.job("test", job["id"])["stage"] == "persisted"
    index.build = original
    now[0] += 61
    assert pipeline.run("test", job["id"], recipe, space)["state"] == "completed"
    assert calls == [1]


def test_waiting_for_shared_index_releases_lease_and_reuses_artifacts(setup):
    _, _, recipe, space, _, lifecycle, job, _, index, pipeline = setup
    ready = index.ready
    index.ready = lambda generation: False
    pending = pipeline.run("test", job["id"], recipe, space)
    assert pending["state"] == "queued" and pending["stage"] == "persisted"
    assert pending["lease_until"] == 0
    assert lifecycle.corpus("test")["manifest_id"] is None

    class NoInference:
        def encode(self, *args, **kwargs):
            pytest.fail("waiting for a shared index repeated inference")

    pipeline.encoders[space.id] = NoInference()
    index.ready = ready
    completed = pipeline.run("test", job["id"], recipe, space)
    assert completed["state"] == "completed"
    assert completed["receipts"]["artifacts"] == pending["receipts"]["artifacts"]


def test_changed_source_cannot_publish_completed_inference(setup):
    sources, source, recipe, space, _, lifecycle, job, _, _, pipeline = setup

    class UpdatingEncoder(FixtureEncoder):
        def encode(self, *args, **kwargs):
            sources.add("gkb", source.source_id, b"changed content")
            return super().encode(*args, **kwargs)

    pipeline.encoders[space.id] = UpdatingEncoder()
    with pytest.raises(RetrievalError, match="changed or became inaccessible"):
        pipeline.run("test", job["id"], recipe, space)
    assert lifecycle.corpus("test")["manifest_id"] is None


def test_idempotency_conflict_and_transaction_rollback(setup):
    _, source, recipe, space, _, lifecycle, job, *_ = setup
    arguments = dict(
        source=source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="offline-only",
        idempotency_key="test-request",
    )
    assert lifecycle.submit("test", **arguments)["id"] == job["id"]
    with pytest.raises(RetrievalError, match="different intent"):
        lifecycle.submit("test", **(arguments | {"space_id": "other-space"}))
    with pytest.raises(RuntimeError):
        with lifecycle.registry.transaction("test") as tx:
            tx.put("test", "test", "bad", {"value": 1})
            raise RuntimeError("rollback")
    assert lifecycle.registry.get("test", "test", "bad") is None


def test_preparation_budget_does_not_invoke_encoder(setup):
    _, _, recipe, space, _, lifecycle, job, _, _, pipeline = setup
    with pytest.raises(RetrievalError, match="budget"):
        pipeline.run("test", job["id"], recipe, space, budget=Budget(input_bytes=1))
    assert not lifecycle.job("test", job["id"])["receipts"].get("inference_started")


def test_interrupted_preparation_restarts_without_backwards_checkpoint(setup):
    _, _, recipe, space, now, lifecycle, job, _, _, pipeline = setup
    claimed = lifecycle.claim("test", job["id"], "old-worker", seconds=10)
    lifecycle.checkpoint("test", job["id"], claimed["epoch"], stage="prepared", seconds=10)
    now[0] += 11
    result = pipeline.run("test", job["id"], recipe, space)
    assert result["state"] == "completed"
    assert result["attempt_id"] != claimed["attempt_id"]


def test_revocation_outbox_and_reconciliation_replay(setup):
    _, source, _, _, _, lifecycle, *_ = setup
    first = lifecycle.corpus("test")
    assert lifecycle.reconcile("test", [source])["revision"] == first["revision"]
    revoked = lifecycle.reconcile("test", [], revoked=[source.key], watermark="2")
    assert revoked["counts"]["sources"] == 0
    assert lifecycle.eligible("test", [source], historical=True) == set()
    with lifecycle.registry.transaction("test") as tx:
        assert len(tx.page("test", "outbox")) == 2


def test_execution_receipts_are_retained_without_changing_representation_identity(setup):
    _, source, recipe, space, _, _, _, artifacts, _, _ = setup
    (prepared,) = TextChunks().prepare(source, b"coastal observations", recipe)
    receipt = replace(prepared, execution_json='{"route":"fixture","elapsed_ns":123}')
    assert receipt.representation.id == prepared.representation.id
    (ref,) = artifacts.write([receipt], [[1.0] * space.dimension], space, attempt_id="receipt-test")
    assert ref.execution_json == receipt.execution_json
    assert artifacts.read(ref, space) == (1.0,) * space.dimension
    with pytest.raises(ValueError, match="immutable manifest"):
        artifacts.read(replace(ref, execution_json="{}"), space)


def test_long_encoder_stage_renews_fenced_lease(setup):
    import time

    _, _, recipe, space, _, lifecycle, job, _, _, pipeline = setup
    lifecycle.clock = time.monotonic

    class SlowEncoder(FixtureEncoder):
        def encode(self, *args, **kwargs):
            time.sleep(1.2)
            return super().encode(*args, **kwargs)

    pipeline.encoders[space.id] = SlowEncoder()
    result = pipeline.run("test", job["id"], recipe, space, budget=Budget(lease_seconds=1))
    assert result["state"] == "completed"


def test_bounded_reads_verify_each_shard_once_and_recheck_on_retry(setup, monkeypatch):
    _, source, recipe, space, _, _, _, artifacts, _, _ = setup
    recipe = replace(recipe, parameters_json=canonical({"characters": 4}))
    space = replace(space, preparation_id=recipe.id)
    inputs = list(TextChunks().prepare(source, b"abcdefgh", recipe))
    refs = artifacts.write(inputs, [[1.0] * 8, [2.0] * 8], space, attempt_id="one")
    other = artifacts.write(inputs[:1], [[3.0] * 8], space, attempt_id="two")
    opened, original = [], Path.open

    def counted(path, mode="r", *args, **kwargs):
        if path.parent == artifacts.root and mode == "rb":
            opened.append(path.name)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    assert artifacts.read_many((refs[1], other[0], refs[0], refs[1]), space) == (
        (2.0,) * 8,
        (3.0,) * 8,
        (1.0,) * 8,
        (2.0,) * 8,
    )
    assert opened == [refs[0].shard_id, other[0].shard_id]
    with pytest.raises(ValueError, match="immutable manifest"):
        artifacts.read_many((refs[0], replace(refs[1], attempt_id="forged")), space)
    path = artifacts.root / refs[0].shard_id
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        artifacts.read_many(refs, space)


def test_artifact_read_batches_reject_member_and_byte_overruns_before_io(setup, monkeypatch):
    _, source, recipe, space, _, _, _, artifacts, _, _ = setup
    inputs = list(TextChunks().prepare(source, b"coastal observations", recipe))
    refs = artifacts.write(inputs, [[1.0] * 8], space, attempt_id="one")
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("overrun opened storage"))
    with pytest.raises(ValueError, match="member budget"):
        artifacts.read_many(iter(refs * 257), space)
    artifacts.max_bytes = 31
    with pytest.raises(ValueError, match="byte budget"):
        artifacts.read_many(refs, space)


def test_originals_target_is_immutable_and_does_not_publish_or_reencode(setup):
    _, source, recipe, space, _, lifecycle, _, artifacts, index, pipeline = setup
    args = dict(
        source=source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="offline-only",
        idempotency_key="originals",
        target="originals",
    )
    job = lifecycle.submit("test", **args)
    result = pipeline.run("test", job["id"], recipe, space)
    assert result["state"] == "completed" and result["stage"] == "persisted"
    assert result["lease_until"] == 0 and result["worker"] is None
    assert not index.generations and lifecycle.corpus("test")["manifest_id"] is None
    assert len(artifacts.read(artifact_ref(result["receipts"]["artifacts"][0]), space)) == 8
    assert lifecycle.submit("test", **args) == result
    with pytest.raises(RetrievalError, match="not runnable"):
        pipeline.run("test", job["id"], recipe, space)
    with pytest.raises(RetrievalError, match="different intent"):
        lifecycle.submit("test", **(args | {"target": "searchable"}))


@pytest.mark.parametrize("fault", ["default-target", "not-persisted", "cancelled", "stale"])
def test_originals_completion_requires_intent_receipts_and_current_lease(setup, fault, monkeypatch):
    _, source, recipe, space, _, lifecycle, _, _, _, pipeline = setup
    job = lifecycle.submit(
        "test",
        source=source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="offline-only",
        idempotency_key="fenced-originals",
        target="originals",
    )
    complete = lifecycle.complete_originals

    def changed(corpus_id, job_id, epoch):
        if fault == "cancelled":
            lifecycle.action(corpus_id, job_id, "cancel")
        elif fault == "stale":
            lifecycle.reconcile(corpus_id, [], revoked=[source.key], watermark="2")
        else:
            with lifecycle.registry.transaction(corpus_id) as tx:
                value = tx.get(corpus_id, "job", job_id)
                if fault == "default-target":
                    value["request"].pop("target")
                else:
                    value["stage"] = "embedded"
                tx.put(corpus_id, "job", job_id, value)
        return complete(corpus_id, job_id, epoch)

    monkeypatch.setattr(lifecycle, "complete_originals", changed)
    with pytest.raises((ValueError, RetrievalError)):
        pipeline.run("test", job["id"], recipe, space)
    assert lifecycle.job("test", job["id"])["state"] != "completed"
