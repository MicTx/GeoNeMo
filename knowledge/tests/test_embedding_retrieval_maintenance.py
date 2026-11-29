# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Maintained corpora queue idempotent work without tying publication to inference."""

from contextlib import nullcontext

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.maintenance import Maintenance, MaintenancePolicy
from test_embedding_retrieval_core import setup as core_setup

setup = core_setup


def automatic(setup):
    sources, source, _, space, _, lifecycle, *_ = setup
    lifecycle.create_corpus("maintained", maintained=True, automatic=True)
    lifecycle.reconcile("maintained", [source], watermark="source-page-1")
    policy = MaintenancePolicy(((space.id, "private-grant-ref"),), "owner")
    runner = Maintenance(lifecycle, {space.id: space}, admit=lambda *args: nullcontext())
    return sources, source, lifecycle, policy, runner


def test_outbox_replay_never_duplicates_logical_work(setup):
    _, _, lifecycle, policy, runner = automatic(setup)
    assert runner.run_once("maintained", policy) == 1
    with lifecycle.registry.transaction("maintained") as tx:
        first = tx.page("maintained", "job")
        key, event = tx.page("maintained", "outbox")[0]
        event["state"] = "pending"
        tx.put("maintained", "outbox", key, event)
    assert runner.run_once("maintained", policy) == 1
    with lifecycle.registry.transaction("maintained") as tx:
        assert tx.page("maintained", "job") == first


def test_revoked_execution_does_not_undo_source_publication(setup):
    _, _, lifecycle, policy, runner = automatic(setup)

    def revoked(policy, space_id):
        raise RetrievalError("EXECUTION_REVOKED", "owner disabled the execution grant")

    runner.admit = revoked
    with pytest.raises(RetrievalError, match="disabled"):
        runner.run_once("maintained", policy)
    assert lifecycle.corpus("maintained")["source_watermark"] == "source-page-1"
    with lifecycle.registry.transaction("maintained") as tx:
        assert tx.page("maintained", "outbox")[0][1]["state"] == "pending"
        assert tx.page("maintained", "job") == []


def test_source_update_creates_new_work_and_deletion_does_not_encode(setup):
    sources, source, lifecycle, policy, runner = automatic(setup)
    assert runner.run_once("maintained", policy) == 1
    changed = sources.add(source.authority, source.source_id, b"updated canonical content")
    lifecycle.reconcile("maintained", [changed], watermark="source-page-2")
    runner.run_once("maintained", policy)
    lifecycle.reconcile("maintained", [], revoked=[source.key])
    runner.run_once("maintained", policy)
    with lifecycle.registry.transaction("maintained") as tx:
        assert len(tx.page("maintained", "job")) == 2
    assert lifecycle.eligible("maintained", [source, changed]) == set()


def test_manual_corpus_never_creates_implicit_inference(setup):
    _, _, _, space, _, lifecycle, *_ = setup
    runner = Maintenance(lifecycle, {space.id: space}, admit=lambda *args: nullcontext())
    assert runner.run_once("test", MaintenancePolicy(((space.id, "grant"),), "owner")) == 0


def test_each_maintenance_branch_captures_its_own_execution_grant(setup):
    from dataclasses import replace

    _, _, lifecycle, _, _ = automatic(setup)
    first = setup[3]
    second = replace(first, output="second-fixture-output")
    policy = MaintenancePolicy(((first.id, "grant-one"), (second.id, "grant-two")), "owner")
    admitted = []

    def admit(selected, space_id):
        admitted.append((space_id, dict(selected.grants)[space_id]))
        return nullcontext()

    runner = Maintenance(lifecycle, {first.id: first, second.id: second}, admit=admit)
    assert runner.run_once("maintained", policy) == 1
    with lifecycle.registry.transaction("maintained") as tx:
        jobs = [value["request"] for _, value in tx.page("maintained", "job")]
    assert {(row["space_id"], row["grant_id"]) for row in jobs} == set(policy.grants)
    assert all(row["kind"] == "maintenance" for row in jobs)
    assert admitted == list(policy.grants)


def test_completed_coverage_reuses_existing_vectors_after_private_grant_rotation(setup):
    _, _, lifecycle, policy, runner = automatic(setup)
    assert runner.run_once("maintained", policy) == 1
    with lifecycle.registry.transaction("maintained") as tx:
        job = tx.page("maintained", "job")[0][1]
    pipeline, space, recipe = setup[-1], setup[3], setup[2]
    assert pipeline.run("maintained", job["id"], recipe, space)["state"] == "completed"
    with lifecycle.registry.transaction("maintained") as tx:
        key, event = tx.page("maintained", "outbox")[0]
        tx.put("maintained", "outbox", key, event | {"state": "pending"})
    runner.admit = lambda *args: pytest.fail("retained coverage borrowed an execution grant")
    rotated = MaintenancePolicy(((space.id, "rotated-private-grant"),), "owner")
    assert runner.run_once("maintained", rotated) == 1
    with lifecycle.registry.transaction("maintained") as tx:
        assert len(tx.page("maintained", "job")) == 1
