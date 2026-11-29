# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def module():
    spec = importlib.util.spec_from_file_location(
        "gpu_leases_test", ROOT / "deploy/images/nemo-platform/gpu_leases.py"
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def row(device, *, owner="step-id", state="running", labels=None):
    return {
        "Id": owner,
        "State": {"Status": state},
        "Config": {
            "Labels": labels
            or {
                "nmp.nvidia.com/job_step_id": owner,
            }
        },
        "HostConfig": {"DeviceRequests": [{"DeviceIDs": [device], "Count": 0}]},
    }


def test_running_agent_job_and_pending_leases_survive_restart(monkeypatch):
    policy = module()
    monkeypatch.setenv("GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE", "production")
    agent = row(
        "0",
        labels={
            "nemo.nvidia.com/resource-scope": "production",
            "nemo.nvidia.com/deployment-workspace": "default",
            "nemo.nvidia.com/deployment-name": "observer",
        },
    )
    leases = policy.restore_leases(
        [
            agent,
            row("1"),
            row("2", owner="pending", state="created"),
            row("3", owner="finished", state="exited"),
        ],
        [0, 1, 2, 3],
    )
    assert leases == {0: "default/observer", 1: "step-id", 2: "pending", 3: None}


def test_reserved_leases_fail_closed(monkeypatch):
    policy = module()
    monkeypatch.setenv("GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE", "production")
    with pytest.raises(RuntimeError, match="reservation"):
        policy.restore_leases([row("7")], [0, 1])
    assert policy.restore_leases([row("GPU-external")], [0], {"GPU-external": 0}) == {0: "step-id"}


def test_foreign_agent_identity_cannot_be_reused_as_a_local_lease(monkeypatch):
    policy = module()
    monkeypatch.setenv("GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE", "production")
    agent = row(
        "0",
        labels={
            "nemo.nvidia.com/resource-scope": "another-stack",
            "nemo.nvidia.com/deployment-workspace": "default",
            "nemo.nvidia.com/deployment-name": "observer",
        },
    )
    assert policy.restore_leases([agent], [0]) == {0: "external:step-id"}


def pools():
    class Agent:
        def __init__(self, reserved_gpu_device_ids):
            self.gpu_to_workload_id = dict.fromkeys(reserved_gpu_device_ids)
            self._mutex = threading.Lock()

        def release_gpu(self, workload_id):
            return []

    class Jobs(Agent):
        pass

    return Agent, Jobs


def test_reserved_allocators_share_restored_state_and_one_lock(monkeypatch):
    policy = module()
    monkeypatch.setenv("GEONEMO_NEMO_GPU_RESERVED_UUIDS", '["GPU-clay"]')
    monkeypatch.setattr(policy, "discover_leases", lambda _: {0: "agent", 1: "job", 2: None})
    Agent, Jobs = pools()
    policy.install(Agent, Jobs)
    agent, jobs = Agent([0, 1, 2]), Jobs([0, 1, 2])
    assert agent._mutex is jobs._mutex
    assert agent.gpu_to_workload_id is jobs.gpu_to_workload_id
    with agent._mutex:
        agent.gpu_to_workload_id[2] = "new-agent"
    assert jobs.gpu_to_workload_id[2] == "new-agent"
    with pytest.raises(RuntimeError, match="inventories differ"):
        Jobs([0, 1])


def test_existing_non_reserved_pool_behavior_is_unchanged(monkeypatch):
    policy = module()
    monkeypatch.delenv("GEONEMO_NEMO_GPU_RESERVED_UUIDS", raising=False)
    monkeypatch.setattr(policy, "discover_leases", lambda _: pytest.fail("unexpected Docker read"))
    Agent, Jobs = pools()
    policy.install(Agent, Jobs)
    assert Agent([0]).gpu_to_workload_id is not Jobs([0]).gpu_to_workload_id


def test_locked_platform_pools_preserve_leases_and_prevent_cross_allocation(monkeypatch):
    from nemo_deployments_plugin.backends.docker.gpu import DockerGPUPool as AgentPool
    from nmp.common.docker.gpu_pool import DockerGPUPool as JobsPool
    from nmp.common.docker.gpu_pool import GPUAllocationError

    policy = module()
    monkeypatch.setenv("GEONEMO_NEMO_GPU_RESERVED_UUIDS", '["GPU-clay"]')
    monkeypatch.setattr(
        policy, "discover_leases", lambda _: {0: "default/agent", 1: "job", 2: None}
    )
    # Register the originals with pytest so these classes are restored afterwards.
    for pool_type in (AgentPool, JobsPool):
        monkeypatch.setattr(pool_type, "__init__", pool_type.__init__)
        monkeypatch.setattr(pool_type, "release_gpu", pool_type.release_gpu)
        monkeypatch.setattr(pool_type, "_geonemo_reserved_pool_guard", False, raising=False)
    policy.install(AgentPool, JobsPool)
    agent, jobs = AgentPool([0, 1, 2]), JobsPool([0, 1, 2])
    assert agent.gpu_to_workload_id is jobs.gpu_to_workload_id
    assert agent.allocate_gpu("default/new-agent") == [2]
    with pytest.raises(GPUAllocationError):
        jobs.allocate_gpu("new-job")
    assert agent.release_gpu("default/new-agent") == [2]
    assert jobs.allocate_gpu("new-job") == [2]
    assert jobs.get_allocated_workloads() == {0: "default/agent", 1: "job", 2: "new-job"}


@pytest.mark.parametrize("devices,count", [([], -1), (["7"], 0), (["0", "7"], 0)])
def test_external_device_access_does_not_occupy_platform_leases(devices, count):
    policy = module()
    external = row("7", labels={"devcontainer.local_folder": "/workspace"})
    external["HostConfig"]["DeviceRequests"] = [{"DeviceIDs": devices, "Count": count}]
    leases = policy.restore_leases([external, row("0")], [0, 1], scope="production")
    assert leases == {0: "step-id", 1: None}


@pytest.mark.parametrize("states", [("running", "created"), ("running", "running")])
def test_existing_shared_claims_block_new_allocation_until_both_release(monkeypatch, states):
    from nemo_deployments_plugin.backends.docker.gpu import DockerGPUPool as AgentPool
    from nmp.common.docker.gpu_pool import DockerGPUPool as JobsPool
    from nmp.common.docker.gpu_pool import GPUAllocationError

    policy = module()
    rows = [row("0", owner="one", state=states[0]), row("0", owner="two", state=states[1])]
    leases = policy.restore_leases(rows, [0, 2], scope="production")
    assert leases[0].startswith(policy.SHARED_PREFIX)
    monkeypatch.setenv("GEONEMO_NEMO_GPU_RESERVED_UUIDS", '["GPU-clay"]')
    monkeypatch.setattr(policy, "discover_leases", lambda _: leases)
    for pool_type in (AgentPool, JobsPool):
        monkeypatch.setattr(pool_type, "__init__", pool_type.__init__)
        monkeypatch.setattr(pool_type, "release_gpu", pool_type.release_gpu)
        monkeypatch.setattr(pool_type, "_geonemo_reserved_pool_guard", False, raising=False)
    policy.install(AgentPool, JobsPool)
    agent, jobs = AgentPool([0, 2]), JobsPool([0, 2])
    assert agent.allocate_gpu("new-agent") == [2]
    with pytest.raises(GPUAllocationError):
        jobs.allocate_gpu("new-job")
    assert jobs.release_gpu("one") == [0]
    assert agent.gpu_to_workload_id[0] == "two"
    with pytest.raises(GPUAllocationError):
        jobs.allocate_gpu("new-job")
    assert agent.release_gpu("two") == [0]
    assert jobs.allocate_gpu("new-job") == [0]


@pytest.mark.parametrize("fail", [False, True])
def test_discovery_closes_non_context_manager_sdk_client(monkeypatch, fail):
    import subprocess
    from types import SimpleNamespace

    import docker

    policy = module()
    closed = []

    def inventory(*, all):
        assert all
        if fail:
            raise RuntimeError("fixture Docker inventory failed")
        return [SimpleNamespace(attrs=row("0"))]

    client = SimpleNamespace(
        containers=SimpleNamespace(list=inventory), close=lambda: closed.append(True)
    )
    assert not hasattr(client, "__enter__")
    monkeypatch.setattr(docker, "from_env", lambda: client)
    monkeypatch.setenv("GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE", "production")
    monkeypatch.delenv("GEONEMO_NEMO_GPU_DEVICE_MAP", raising=False)
    monkeypatch.setattr(policy.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, "0, GPU-zero\n1, GPU-one\n"
    ))
    if fail:
        with pytest.raises(RuntimeError, match="fixture Docker inventory failed"):
            policy.discover_leases([0, 1])
    else:
        assert policy.discover_leases([0, 1]) == {0: "step-id", 1: None}
    assert closed == [True]


def test_explicit_pool_ignores_foreign_outside_leases_but_keeps_own_guard(monkeypatch):
    policy = module()
    monkeypatch.setenv("GEONEMO_GPU_POOL_UUIDS", '["GPU-one"]')
    monkeypatch.setenv("NEMO_JOBS_DEFAULT_DOCKER_NETWORK", "production-runtime")
    foreign = row("7", owner="foreign")
    foreign["HostConfig"]["NetworkMode"] = "development-runtime"
    assert policy.restore_leases([foreign], [1], scope="production") == {1: None}
    foreign["HostConfig"]["NetworkMode"] = "production-runtime"
    with pytest.raises(RuntimeError, match="reservation"):
        policy.restore_leases([foreign], [1], scope="production")
