# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference host recovery and admission across API/worker process boundaries."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from geonemo.client.retrieval import RetrievalSearch
from geonemo.knowledge.embedding_retrieval.host import RetrievalHost
from geonemo.knowledge.embedding_retrieval.maintenance import MaintenancePolicy
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile
from test_embedding_retrieval_core import setup as core_setup

setup = core_setup


def compose(setup, **kwargs):
    sources, _, recipe, space, _, lifecycle, _, artifacts, index, pipeline = setup
    return RetrievalHost(
        lifecycle.registry,
        artifacts,
        index,
        {"gkb": sources},
        [recipe],
        [space],
        [RetrievalProfile((space.id,))],
        pipeline.preparers,
        pipeline.encoders,
        authorize=lambda *args: None,
        execution_grant=lambda *args: "offline-grant",
        admit=lambda *args: nullcontext(),
        query_admit=lambda *args: nullcontext(),
        maintenance_admit=lambda *args: nullcontext(),
        **kwargs,
    )


def test_restarted_host_publishes_flushed_artifacts_without_reencoding(setup):
    index, pipeline = setup[-2:]
    ready = set()
    index.ready = lambda generation: generation.id in ready
    index.flush = lambda space: ready.update(index.generations)
    first = compose(setup)
    first.run_once()
    job = first.lifecycle.job("test", setup[6]["id"])
    assert job["state"] == "queued" and job["stage"] == "persisted"

    class QueryOnly:
        def encode(self, inputs, space, *, role):
            assert role == "query", "restart must not repeat document inference"
            return original.encode(inputs, space, role=role)

    original = pipeline.encoders[setup[3].id]
    pipeline.encoders[setup[3].id] = QueryOnly()
    restarted = compose(setup)
    restarted.run_once()
    assert restarted.lifecycle.job("test", job["id"])["state"] == "completed"
    profile = next(iter(restarted.service.profiles.values()))
    result = restarted.service.search(
        SimpleNamespace(user_id="fixture"),
        RetrievalSearch(
            corpus_id="test",
            profile_id=profile.id,
            execution_setup_id="fixture",
            queries={setup[3].id: {"kind": "text", "text": "coastal observations"}},
        ),
    )
    assert len(result["items"]) == 1 and not result["partial"]


def test_retention_only_worker_stages_artifacts_without_constructing_indexes(setup):
    index = setup[-2]
    index.ready = lambda generation: False

    def forbidden(space):
        pytest.fail("index construction was explicitly disabled")

    index.flush = forbidden
    host = compose(setup)
    host.run_once(build_indexes=False)
    job = host.lifecycle.job("test", setup[6]["id"])
    assert job["stage"] == "persisted" and job["state"] == "queued"
    assert job["receipts"]["artifacts"]


def test_host_drains_automatic_outbox_before_processing(setup):
    host = compose(
        setup,
        maintenance_policies={"automatic": MaintenancePolicy(((setup[3].id, "fixture"),), "owner")},
    )
    host.lifecycle.create_corpus("automatic", maintained=True, automatic=True)
    host.lifecycle.reconcile("automatic", [setup[1]])
    host.run_once()
    with host.lifecycle.registry.transaction("automatic") as tx:
        jobs = tx.page("automatic", "job")
    assert len(jobs) == 1 and jobs[0][1]["state"] == "completed"


def test_revoked_maintenance_does_not_block_other_work_or_leak_secrets(setup, caplog):
    host = compose(
        setup,
        maintenance_policies={"restricted": MaintenancePolicy(((setup[3].id, "grant"),), "owner")},
    )
    host.lifecycle.create_corpus("restricted", maintained=True, automatic=True)
    host.lifecycle.reconcile("restricted", [setup[1]])

    def denied(policy, space_id):
        raise RuntimeError("private credential details")

    host.maintenance.admit = denied
    result = host.run_once()
    assert result[0]["error"] == "EXECUTION_FAILED"
    assert host.lifecycle.job("test", setup[6]["id"])["state"] == "completed"
    assert "private credential" not in str(result) + caplog.text


def test_host_rejects_missing_encoder_before_any_work(setup):
    setup[-1].encoders.clear()
    with pytest.raises(ValueError, match="encoder"):
        compose(setup)
