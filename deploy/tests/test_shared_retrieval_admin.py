# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cutover drains owned shared work without clearing live admissions."""

import importlib.util
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from geonemo.core.access.store import MemoryAccessStore
from geonemo.knowledge.embedding_retrieval.lifecycle import Lifecycle
from geonemo.knowledge.embedding_retrieval.reference import MemorySources
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry

spec = importlib.util.spec_from_file_location(
    "shared_admin",
    Path(__file__).resolve().parents[2] / "deploy/production/shared_retrieval_admin.py",
)
admin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(admin)


@pytest.fixture
def shared_admin(monkeypatch):
    registry, store = MemoryRegistry(), MemoryAccessStore()
    lifecycle = Lifecycle(registry)
    source = MemorySources().add("gkb", "test", b"canonical test")
    lifecycle.create_corpus("corpus", maintained=True, sources=[source])
    jobs = {}
    for name in ("clay", "remote"):
        store.put(
            "retrieval_execution",
            name,
            {
                "owner_id": "owner",
                "space_id": name,
                "binding": {"profile_id": "clay-s2" if name == "clay" else "nemotron-vl"},
            },
        )
        jobs[name] = lifecycle.submit(
            "corpus",
            source=source,
            recipe_id="recipe",
            space_id=name,
            grant_id=name,
            owner_id="owner",
            idempotency_key=name,
        )
    settings = SimpleNamespace(
        resolve_tools_database_url=lambda: "unused",
        resolve_agents_database_url=lambda: "unused",
        agent_platform_endpoint="http://fixture",
        clay_gpu_uuid="GPU-clay",
    )

    @contextmanager
    def connect(*args, **kwargs):
        yield SimpleNamespace(execute=lambda *a: SimpleNamespace(fetchone=lambda: ("records",)))

    snapshot = {
        "revision": 1,
        "applied_revision": 1,
        "observed_at": time.time(),
        "gpus": [
            {
                "uuid": "GPU-clay",
                "requests": [],
                "owners": [],
            }
        ],
    }
    monkeypatch.setattr("psycopg.connect", connect)
    monkeypatch.setattr("geonemo.core.config.Settings", lambda: settings)
    monkeypatch.setattr(
        "geonemo.knowledge.embedding_retrieval.registry.PostgresRegistry", lambda _: registry
    )
    monkeypatch.setattr("geonemo.core.access.store.PostgresAccessStore", lambda _: store)
    monkeypatch.setattr(
        "geonemo.tools.gpu_control.GpuControlClient",
        lambda _: SimpleNamespace(snapshot=lambda: snapshot),
    )
    return settings, lifecycle, store, jobs, snapshot


def test_pause_fences_only_owned_clay_and_preserves_actual_lease(shared_admin):
    settings, lifecycle, _, jobs, _ = shared_admin
    claimed = lifecycle.claim("corpus", jobs["clay"]["id"], "worker", seconds=60)
    assert admin.shared_clay_jobs(settings, pause=True) == 1
    paused = lifecycle.job("corpus", claimed["id"])
    assert paused["state"] == "paused" and paused["epoch"] > claimed["epoch"]
    assert paused["lease_until"] == claimed["lease_until"]
    assert lifecycle.job("corpus", jobs["remote"]["id"])["state"] == "queued"


def test_invalid_private_grant_owner_stops_cutover(shared_admin):
    settings, _, store, _, _ = shared_admin
    row = store.get("retrieval_execution", "clay")
    store.put("retrieval_execution", "clay", row | {"owner_id": "other"})
    with pytest.raises(RuntimeError, match="ownership"):
        admin.shared_clay_jobs(settings)


def test_expired_job_lease_cannot_waive_live_or_uncertain_gpu_admission(shared_admin):
    settings, _, _, _, snapshot = shared_admin
    assert admin.clay_inference_busy(settings) == 0
    snapshot["gpus"][0]["requests"] = [{"metadata": {"model": "clay-v1.5"}}]
    assert admin.clay_inference_busy(settings) == 1
    snapshot["gpus"][0]["requests"] = []
    snapshot["gpus"][0]["owners"] = [{"kind": "unknown"}]
    assert admin.clay_inference_busy(settings) == 1
    snapshot["observed_at"] -= 100
    with pytest.raises(RuntimeError, match="authority"):
        admin.clay_inference_busy(settings)
