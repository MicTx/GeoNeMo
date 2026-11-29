# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[4]
POLICY = ROOT / "deploy" / "images" / "nemo-platform" / "job_policy.py"


def _policy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NEMO_JOBS_DEFAULT_DOCKER_NETWORK", "isolated-agent-runtime")
    monkeypatch.setenv("GEONEMO_NEMO_JOBS_VOLUME", "isolated-jobs")
    monkeypatch.setenv("GEONEMO_NEMO_JOBS_TASK_IMAGE", "registry.invalid/task@sha256:" + "a" * 64)
    monkeypatch.setenv(
        "GEONEMO_NEMO_JOBS_HELPER_IMAGE", "registry.invalid/helper@sha256:" + "b" * 64
    )
    monkeypatch.setenv("GEONEMO_VESSEL_S1_WORKER_IMAGE", "registry.invalid/s1@sha256:" + "c" * 64)
    monkeypatch.setenv("GEONEMO_VESSEL_S2_WORKER_IMAGE", "registry.invalid/s2@sha256:" + "d" * 64)
    spec = importlib.util.spec_from_file_location("geonemo_test_job_policy", POLICY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_task_containers_are_non_root_bounded_and_unpublished(monkeypatch) -> None:
    policy = _policy(monkeypatch)
    original = {
        "name": "nemo-job-default-run-step",
        "image": "registry.invalid/task@sha256:" + "a" * 64,
        "mounts": [{"Type": "volume", "Source": "task-storage-isolated-job-task"}],
        "network": "isolated-agent-runtime",
    }

    hardened = policy.harden_job_container(original)

    assert hardened["user"] == "1000:1000"
    assert hardened["cap_drop"] == ["ALL"]
    assert "cap_add" not in hardened
    assert hardened["security_opt"] == ["no-new-privileges:true"]
    assert hardened["pids_limit"] == 512
    assert hardened["mem_limit"] == "8g"
    assert hardened["nano_cpus"] == 4_000_000_000
    assert original.keys() == {"name", "image", "mounts", "network"}
    assert "runtime" not in hardened


def test_storage_helpers_receive_only_required_filesystem_capabilities(monkeypatch) -> None:
    policy = _policy(monkeypatch)
    hardened = policy.harden_job_container(
        {
            "name": "job-init-default-run-step",
            "image": "registry.invalid/helper@sha256:" + "b" * 64,
            "volumes": {"isolated-jobs": {"bind": "/task-vol", "mode": "rw"}},
        }
    )

    assert "user" not in hardened
    assert hardened["cap_drop"] == ["ALL"]
    assert hardened["cap_add"] == ["CHOWN", "DAC_OVERRIDE", "FOWNER"]
    assert "runtime" not in hardened


def test_task_container_accepts_one_allocator_selected_nvidia_gpu(monkeypatch) -> None:
    policy = _policy(monkeypatch)
    hardened = policy.harden_job_container(
        {
            "name": "nemo-job-default-run-step",
            "image": "registry.invalid/task@sha256:" + "a" * 64,
            "mounts": [{"Type": "volume", "Source": "task-storage-job-task"}],
            "device_requests": [
                {
                    "Driver": "nvidia",
                    "Count": 0,
                    "DeviceIDs": ["2"],
                    "Capabilities": [["gpu"]],
                }
            ],
        }
    )

    assert hardened["device_requests"][0]["DeviceIDs"] == ["2"]
    assert hardened["runtime"] == "nvidia"


@pytest.mark.parametrize("gpu", [False, True])
def test_native_agent_runtime_keeps_single_gpu_request_and_uses_persistent_grants(monkeypatch, gpu):
    policy = _policy(monkeypatch)
    module = ast.parse((POLICY.parent / "sitecustomize.py").read_text())
    function = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_hardened_build_run_kwargs"
    )
    namespace = {
        "Any": Any,
        "_original_build_run_kwargs": lambda self, **args: dict(args),
        "validate_single_gpu_request": policy.validate_single_gpu_request,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "agent-runtime", "exec"), namespace)
    request = {"Driver": "nvidia", "Count": 0, "DeviceIDs": ["2"], "Capabilities": [["gpu"]]}
    arguments = {"device_requests": [request]} if gpu else {}
    hardened = namespace["_hardened_build_run_kwargs"](None, **arguments)
    if gpu:
        assert hardened["runtime"] == "nvidia"
        assert hardened["device_requests"] == [request]
    else:
        assert "runtime" not in hardened


def test_vessel_image_requires_one_gpu_and_receives_reviewed_resources(monkeypatch) -> None:
    policy = _policy(monkeypatch)
    base = {
        "name": "nemo-job-default-vessel-step",
        "image": "registry.invalid/s2@sha256:" + "d" * 64,
        "mounts": [{"Type": "volume", "Source": "task-storage-job-task"}],
    }
    with pytest.raises(RuntimeError, match="requires exactly one GPU"):
        policy.harden_job_container(base)
    base["device_requests"] = [
        {
            "Driver": "nvidia",
            "Count": 0,
            "DeviceIDs": ["1"],
            "Capabilities": [["gpu"]],
        }
    ]
    hardened = policy.harden_job_container(base)
    assert hardened["mem_limit"] == "32g"
    assert hardened["network"] == "none"
    assert hardened["nano_cpus"] == 8_000_000_000


@pytest.mark.parametrize("sensor,resident,controlled", [
    ("s1", False, True), ("s2", False, True),
    ("s2", True, False), ("s2", True, True),
])
def test_only_controlled_resident_s2_can_reach_private_admission(
    monkeypatch, sensor, resident, controlled,
):
    policy = _policy(monkeypatch)
    monkeypatch.setenv("GEONEMO_GPU_POOL_UUIDS", '["GPU-one"]' if controlled else "")
    image = "registry.invalid/" + sensor + "@sha256:" + ("c" if sensor == "s1" else "d") * 64
    hardened = policy.harden_job_container({
        "name": "geonemo-vsl-" + sensor + "-test",
        "image": image,
        "labels": {"nmp.nvidia.com/job_step_name": "initialized-s2" if resident else "detect"},
        "environment": {"NEMO_JOB_FILESET": "fileset", "GEONEMO_GPU_ADMISSION_ENDPOINT": "stale"},
        "device_requests": [{"Driver": "nvidia", "Count": 0, "DeviceIDs": ["2"],
                             "Capabilities": [["gpu"]]}],
    })
    if sensor == "s2" and resident and controlled:
        assert hardened["network"] == "isolated-agent-runtime"
        assert hardened["environment"]["GEONEMO_GPU_ADMISSION_ENDPOINT"] == (
            "http://nemo-platform:8080"
        )
    else:
        assert hardened["network"] == "none"
        assert "GEONEMO_GPU_ADMISSION_ENDPOINT" not in hardened["environment"]
    assert hardened["cap_drop"] == ["ALL"]
    assert hardened["security_opt"] == ["no-new-privileges:true"]


@pytest.mark.parametrize(
    "device_request",
    [
        {"Driver": "nvidia", "Count": -1, "DeviceIDs": ["0"], "Capabilities": [["gpu"]]},
        {
            "Driver": "nvidia",
            "Count": 0,
            "DeviceIDs": ["0", "1"],
            "Capabilities": [["gpu"]],
        },
        {"Driver": "other", "Count": 0, "DeviceIDs": ["0"], "Capabilities": [["gpu"]]},
        {"Driver": "nvidia", "Count": 0, "DeviceIDs": ["0"], "Capabilities": [["video"]]},
    ],
)
def test_task_container_rejects_unreviewed_gpu_requests(monkeypatch, device_request) -> None:
    policy = _policy(monkeypatch)
    with pytest.raises(RuntimeError, match="GPU request"):
        policy.harden_job_container(
            {
                "name": "nemo-job-default-run-step",
                "image": "registry.invalid/task@sha256:" + "a" * 64,
                "mounts": [{"Type": "volume", "Source": "task-storage-job-task"}],
                "device_requests": [device_request],
            }
        )


def test_storage_helper_rejects_gpu_request(monkeypatch) -> None:
    policy = _policy(monkeypatch)
    with pytest.raises(RuntimeError, match="helpers must not receive GPUs"):
        policy.harden_job_container(
            {
                "name": "job-init-default-run-step",
                "image": "registry.invalid/helper@sha256:" + "b" * 64,
                "volumes": {"isolated-jobs": {"bind": "/task-vol", "mode": "rw"}},
                "device_requests": [
                    {
                        "Driver": "nvidia",
                        "Count": 0,
                        "DeviceIDs": ["0"],
                        "Capabilities": [["gpu"]],
                    }
                ],
            }
        )


@pytest.mark.parametrize(
    "candidate",
    [
        {"name": "job-init-default-run-step"},
        {"name": "workload-token-write-deadbeef"},
        {"labels": {"nmp.nvidia.com/job_id": "run-step"}},
        {"labels": {"nmp.nvidia.com/managed_by": "jobs-controller"}},
    ],
)
def test_platform_job_container_detection(monkeypatch, candidate) -> None:
    policy = _policy(monkeypatch)
    assert policy.is_platform_job_container(candidate)


def test_platform_deployment_container_is_not_mistaken_for_job(monkeypatch) -> None:
    policy = _policy(monkeypatch)
    assert not policy.is_platform_job_container(
        {"name": "agent-deployment", "labels": {"nmp.nvidia.com/managed_by": "agents"}}
    )


@pytest.mark.parametrize(
    "candidate",
    [
        {"name": "job", "network": "host"},
        {"name": "job", "image": "registry.invalid/other@sha256:" + "c" * 64},
        {"name": "job", "ports": {8000: 50000}},
        {"name": "job", "privileged": True},
        {"name": "job", "mounts": [{"Type": "bind", "Source": "/tmp"}]},
        {"name": "job", "volumes": {"geonemo-services-postgres": {}}},
        {"name": "job", "volumes": {"unowned-volume": {}}},
        {"name": "job", "volumes": {"/var/run/docker.sock": {}}},
        {"name": "job", "pid_mode": "host"},
        {"name": "job", "ipc_mode": "host"},
        {"name": "job", "devices": ["/dev/kvm"]},
        {"name": "job", "device_requests": [{"Driver": "nvidia", "Count": -1}]},
        {
            "name": "job",
            "device_requests": [
                {
                    "Driver": "nvidia",
                    "Count": 0,
                    "DeviceIDs": ["0", "1"],
                    "Capabilities": [["gpu"]],
                }
            ],
        },
        {
            "name": "job-init-default-run-step",
            "device_requests": [
                {
                    "Driver": "nvidia",
                    "Count": 0,
                    "DeviceIDs": ["0"],
                    "Capabilities": [["gpu"]],
                }
            ],
        },
        {"name": "job", "extra_hosts": {"host.docker.internal": "host-gateway"}},
    ],
)
def test_job_policy_rejects_service_plane_escape(monkeypatch, candidate) -> None:
    policy = _policy(monkeypatch)
    with pytest.raises(RuntimeError):
        policy.harden_job_container(candidate)


def test_job_policy_requires_an_explicit_isolated_network(monkeypatch) -> None:
    monkeypatch.delenv("NEMO_JOBS_DEFAULT_DOCKER_NETWORK", raising=False)
    spec = importlib.util.spec_from_file_location("geonemo_test_job_policy_no_network", POLICY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(RuntimeError, match="isolated Docker network"):
        module.harden_job_container(
            {"name": "job", "image": "registry.invalid/task@sha256:" + "a" * 64}
        )
