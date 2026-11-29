# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable dispatch, fair indexing waits and safe failure recovery."""

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.worker import Worker
from test_embedding_retrieval_core import setup as core_setup

setup = core_setup


def worker(setup):
    return Worker(setup[-1], {setup[2].id: setup[2]}, {setup[3].id: setup[3]})


def test_worker_discovers_and_completes_durable_jobs(setup):
    runner = worker(setup)
    assert runner.run_once() == [{"job_id": setup[6]["id"], "state": "completed"}]
    assert runner.run_once() == []


def test_disabled_package_pauses_without_repeated_dispatch(setup):
    setup[-1].encoders.clear()
    runner = worker(setup)
    runner.run_once()
    job = setup[5].job("test", setup[6]["id"])
    assert job["state"] == "paused" and job["error"] == "DISABLED_CAPABILITY"
    assert runner.run_once() == []


def test_unknown_provider_failure_pauses_and_does_not_store_exception_text(setup):
    class FailedEncoder:
        def encode(self, *args, **kwargs):
            raise RuntimeError("private provider details")

    setup[-1].encoders[setup[3].id] = FailedEncoder()
    runner = worker(setup)
    runner.run_once()
    job = setup[5].job("test", setup[6]["id"])
    assert job["state"] == "paused" and job["error"] == "AMBIGUOUS_PROVIDER_OUTCOME"
    assert "private provider" not in str(job)
    assert runner.run_once() == []


def test_invalid_source_fails_before_inference_without_repeated_dispatch(setup):
    class InvalidInput:
        def prepare(self, *args):
            raise RetrievalError("INVALID_SOURCE", "private source details")

    setup[-1].preparers[setup[2].preparer] = InvalidInput()
    runner = worker(setup)
    runner.run_once()
    job = setup[5].job("test", setup[6]["id"])
    assert job["state"] == "failed" and job["error"] == "INVALID_SOURCE"
    assert not job["receipts"].get("inference_started")
    assert "private source" not in str(job)
    setup[4][0] += 3600
    assert runner.run_once() == []


def test_index_failure_backs_off_then_resumes_without_inference(setup):
    index, pipeline = setup[8:]
    original = index.build

    def failed(*args, **kwargs):
        raise RuntimeError("private backend details")

    index.build = failed
    runner = worker(setup)
    runner.run_once()
    job = setup[5].job("test", setup[6]["id"])
    assert job["state"] == "queued" and job["receipts"]["artifacts"]
    assert runner.run_once() == []
    index.build = original

    # Rebuilding retained artifacts must work even when inference/preparation
    # extensions have been removed, not merely when they happen not to be called.
    pipeline.encoders.clear()
    pipeline.preparers.clear()
    setup[4][0] += 31
    assert runner.run_once()[0]["state"] == "completed"


def test_waiting_index_jobs_do_not_starve_new_sources(setup):
    sources, _, recipe, space, _, lifecycle, first, _, index, _ = setup
    second_source = sources.add("gkb", "second", b"another source")
    lifecycle.reconcile("test", [second_source])
    second = lifecycle.submit(
        "test",
        source=second_source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="fixture",
        idempotency_key="second",
    )
    index.ready = lambda generation: False
    runner = worker(setup)
    runner.run_once(limit=1)
    runner.run_once(limit=1)
    for job in (first, second):
        current = lifecycle.job("test", job["id"])
        assert current["state"] == "queued" and current["stage"] == "persisted"
