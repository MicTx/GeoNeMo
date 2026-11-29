# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline authority, transport and operator-boundary tests."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from geonemo.core.access.security import AccessService
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.tools import gpu_admission
from geonemo.tools.gpu_admission import GpuUnavailable
from geonemo.tools.gpu_control import GpuControlClient

PATCHES = Path(__file__).parents[3] / "deploy/images/nemo-platform"


@pytest.fixture
def authority(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gpu_admission", gpu_admission)
    spec = importlib.util.spec_from_file_location("gpu_control", PATCHES / "gpu_control.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "gpu_control", module)
    monkeypatch.setenv("GEONEMO_GPU_POOL_UUIDS", '["GPU-one","GPU-two"]')
    monkeypatch.setenv("GEONEMO_GPU_POLICY_PATH", str(tmp_path / "gpu.sqlite3"))
    monkeypatch.setenv("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]")
    monkeypatch.setattr(module, "uuid_map", lambda: {0: "GPU-one", 2: "GPU-two"})
    module.store()
    return module


def transport_for(authority):
    def handle(request):
        try:
            code, result = authority.dispatch(
                request.method,
                request.url.path,
                json.loads(request.content) if request.content else {},
            )
        except GpuUnavailable:
            code, result = 503, {"detail": "GPU unavailable"}
        return httpx.Response(code, json=result)

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_allocation_obeys_policy_and_durable_other_process_leases(authority):
    spec = importlib.util.spec_from_file_location(
        "test_controlled_allocator", PATCHES / "gpu_policy.py"
    )
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    authority.store().set_enabled("GPU-one", False, 1, "alice")
    assert policy.allocate_gpu({0: None, 2: None}, "first", 1) == [2]
    # A second allocator map in another process still cannot claim the same device.
    with pytest.raises(RuntimeError):
        policy.allocate_gpu({0: None, 2: None}, "second", 1)


def test_resident_worker_cannot_use_allocation_as_unlimited_request_permission(authority):
    identity = {
        "uuid": "GPU-one",
        "worker_id": "worker",
        "job_id": "geonemo-vsl-s2-test",
        "workload_id": "step",
        "kind": "tool",
    }
    authority.dispatch(
        "POST", "/geonemo/gpus/admissions", {"request_id": "running", "metadata": {}}, identity
    )
    authority.store().set_enabled("GPU-one", False, 1, "alice")
    with pytest.raises(GpuUnavailable):
        authority.dispatch(
            "POST", "/geonemo/gpus/admissions", {"request_id": "next", "metadata": {}}, identity
        )
    assert (
        authority.dispatch(
            "POST", "/geonemo/gpus/finish", {"request_id": "other:running"}, identity
        )[0]
        == 403
    )
    assert authority.dispatch("PATCH", "/geonemo/gpus/policy", {}, identity)[0] == 403


def test_s1_allocated_run_can_initialize_after_drain(authority):
    authority.store().admit(
        "GPU-one", "allocation:one", {"kind": "allocation", "workload_id": "step"}
    )
    authority.store().set_enabled("GPU-one", False, 1, "alice")
    identity = {
        "uuid": "GPU-one",
        "worker_id": "worker",
        "job_id": "geonemo-vsl-s1-test",
        "workload_id": "step",
        "kind": "tool",
    }
    assert (
        authority.dispatch(
            "POST", "/geonemo/gpus/admissions", {"request_id": "running", "metadata": {}}, identity
        )[0]
        == 200
    )


def test_embedding_batches_share_one_admitted_logical_operation(authority):
    with transport_for(authority) as http:
        client = GpuControlClient("http://platform", client=http)
        with client.admission("GPU-one", metadata={"model": "clay"}):
            authority.store().set_enabled("GPU-one", False, 1, "alice")
            with client.admission("GPU-one", metadata={"model": "clay"}):
                assert len(authority.store().active()) == 1
        assert authority.store().active() == []
        with pytest.raises(GpuUnavailable):
            with client.admission("GPU-one"):
                pytest.fail("disabled GPU admitted new embedding work")


def test_api_requires_explicit_operator_and_conflicts_are_visible(authority, monkeypatch):
    monkeypatch.setenv("GEONEMO_AUTH_ENABLED", "1")
    settings = Settings(_env_file=None, auth_enabled=True, gpu_operator_user_ids=["alice"])
    access = AccessService(settings, MemoryAccessStore())
    runtime = SimpleNamespace(settings=settings, access=access)
    runtime.gpu_control = SimpleNamespace(
        set_enabled=lambda *args: {
            "revision": authority.store().set_enabled(*args)["revision"],
            "applied_revision": 2,
        }
    )
    app = create_app(runtime=runtime)
    app.state.runtime = runtime
    client = TestClient(app)
    user_token, _ = access.issue("bob", ["services:read", "tools:execute"], access.api_resource)
    operator, _ = access.issue("alice", ["gpu:manage"], access.api_resource)
    path = "/v1/status/gpus/GPU-one"
    assert (
        client.patch(
            path,
            json={"enabled": False, "revision": 1},
            headers={"Authorization": "Bearer " + user_token},
        ).status_code
        == 403
    )
    response = client.patch(
        path,
        json={"enabled": False, "revision": 1},
        headers={"Authorization": "Bearer " + operator},
    )
    assert response.status_code == 200
    assert response.json() == {"revision": 2, "applied_revision": 2}
    assert (
        client.patch(
            path,
            json={"enabled": True, "revision": 1},
            headers={"Authorization": "Bearer " + operator},
        ).status_code
        == 409
    )
    with pytest.raises(Exception) as error:
        access.issue("bob", ["gpu:manage"], access.api_resource)
    assert error.value.status_code == 403
    session = access.session("bob")
    assert "gpu:manage" not in access.browser(session).scopes


def test_snapshot_distinguishes_shared_external_unknown_and_missing_devices(authority, monkeypatch):
    rows = [
        {"index": 0, "uuid": "GPU-one", "model": "H100", "memory_total_bytes": 96},
        {"index": 7, "uuid": "GPU-outside", "model": "H100", "memory_total_bytes": 96},
    ]
    monkeypatch.setattr(authority, "inventory", lambda: rows)
    monkeypatch.setattr(authority, "gpu_processes", lambda: {"GPU-one": {"123", "999"}})
    attrs = {
        "HostConfig": {"DeviceRequests": [{"DeviceIDs": ["GPU-one"]}]},
        "Config": {"Labels": {"com.docker.compose.service": "clay"}},
        "NetworkSettings": {"Networks": {"production-backend": {}}},
    }
    container = SimpleNamespace(
        id="clay",
        name="Clay",
        attrs=attrs,
        top=lambda **kwargs: {"Titles": ["PID"], "Processes": [["123"]]},
    )
    closed = []
    monkeypatch.setenv("GEONEMO_NEMO_MANAGEMENT_NETWORK", "production-backend")
    import docker

    monkeypatch.setattr(
        docker,
        "from_env",
        lambda: SimpleNamespace(
            containers=SimpleNamespace(list=lambda: [container]), close=lambda: closed.append(True)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "resource_snapshot",
        SimpleNamespace(
            _dcgm_snapshot=lambda _: {
                "GPU-one": {"DCGM_FI_DEV_GPU_UTIL": 25, "DCGM_FI_DEV_FB_USED": 100}
            }
        ),
    )
    authority.store().admit("GPU-one", "active", {"kind": "embedding", "model": "clay"})
    authority.store().set_enabled("GPU-one", False, 1, "alice")
    from geonemo.client.gpu import GpuStatus

    status = GpuStatus.model_validate(authority.snapshot())
    one = next(row for row in status.gpus if row.uuid == "GPU-one")
    assert one.state == "draining"
    assert one.utilization_percent == 25
    assert {owner.kind for owner in one.owners} == {"embedding_model", "unknown"}
    missing = next(row for row in status.gpus if row.uuid == "GPU-two")
    assert not missing.present and missing.memory_used_bytes is None
    assert not next(row for row in status.gpus if row.uuid == "GPU-outside").selected
    assert status.audit[0]["before_enabled"] == 1
    assert status.audit[0]["enabled"] == 0
    assert closed == [True]


@pytest.mark.parametrize("owner,managed,expected", [
    ("ours", "jobs-controller", "tool_worker"),
    ("foreign", "jobs-controller", "external"),
    ("ours", "other", "external"),
])
def test_networkless_workers_are_attributed_only_to_the_owning_controller(
    authority, monkeypatch, owner, managed, expected,
):
    monkeypatch.setenv("NMP_JOBS_DOCKER_OWNER_ID", "ours")
    monkeypatch.setattr(authority, "inventory", lambda: [
        {"index": 0, "uuid": "GPU-one", "model": "H100", "memory_total_bytes": 96},
    ])
    monkeypatch.setattr(authority, "gpu_processes", dict)
    container = SimpleNamespace(id="cold", name="S1", attrs={
        "HostConfig": {"NetworkMode": "none", "DeviceRequests": [{"DeviceIDs": ["0"]}]},
        "Config": {"Labels": {
            "nmp.nvidia.com/job_id": "geonemo-vsl-s1-test",
            "nmp.nvidia.com/managed_by": managed,
            "nmp.nvidia.com/jobs_controller_instance_id": owner,
        }},
        "NetworkSettings": {"Networks": {"none": {}}},
    }, top=lambda **kwargs: {"Titles": ["PID"], "Processes": []})
    import docker

    monkeypatch.setattr(docker, "from_env", lambda: SimpleNamespace(
        containers=SimpleNamespace(list=lambda: [container]), close=lambda: None,
    ))
    monkeypatch.setitem(
        sys.modules, "resource_snapshot", SimpleNamespace(_dcgm_snapshot=lambda _: {})
    )
    row = next(g for g in authority.snapshot()["gpus"] if g["uuid"] == "GPU-one")
    assert row["owners"][0]["kind"] == expected


def test_restart_releases_abandoned_reservation_but_preserves_running_work(authority, monkeypatch):
    state = authority.store()
    for name in ["abandoned", "running"]:
        state.admit(
            "GPU-one",
            name,
            {"kind": "allocation", "workload_id": name, "allocator_process": "999999:1"},
        )
    monkeypatch.setattr(authority, "process_identity", lambda pid: (_ for _ in ()).throw(OSError()))
    authority.reconcile_allocations({0: "running"})
    assert [r["id"] for r in state.active()] == ["running"]
    assert (
        next(r for r in state.history() if r["id"] == "abandoned")["outcome"]
        == "allocator_restarted"
    )


def test_cold_worker_attribution_does_not_require_rebuilding_pinned_s1_image(authority):
    state = authority.store()
    state.admit("GPU-one", "allocation", {"kind": "allocation", "workload_id": "step"})
    run = "11111111222233334444555555555555"
    authority.annotate_job_allocation(
        {
            "labels": {
                "nmp.nvidia.com/job_id": "geonemo-vsl-s1-" + run + "-1",
                "nmp.nvidia.com/job_step_id": "step",
                "nmp.nvidia.com/job_step_name": "detect",
            }
        }
    )
    state.finish("allocation", "released")
    metadata = state.history()[0]["metadata"]
    assert metadata["run_id"] == "11111111-2222-3333-4444-555555555555"
    assert metadata["tool"] == "vessel_detection"
    assert metadata["model"] == "s1-circlenet-b5-fold0-v2"


def test_control_errors_match_core_port_and_admission_policy():
    from geonemo.core import gpu_port
    from geonemo.tools import gpu_admission
    from geonemo.tools.gpu_control import GpuUnavailable

    assert issubclass(GpuUnavailable, gpu_port.GpuUnavailable)
    assert issubclass(GpuUnavailable, gpu_admission.GpuUnavailable)
