# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time compatibility gate for the locked Platform 0.5 jobs runtime."""

from __future__ import annotations

import ast
import inspect
import json
import re
import textwrap
from pathlib import Path

import yaml
from nemo_agents_plugin.entities import ComputeSpecInline
from nemo_agents_plugin.jobs.execute import (
    ExecuteAgentJob,
    ExecuteAgentJobConfig,
    _compute_to_resources,
)
from nemo_platform.resources.jobs.jobs import JobsResource
from nemo_platform.resources.jobs.results import ResultsResource
from nemo_platform_plugin.config import NemoPlatformConfig
from nmp.core.jobs.controllers.backends.docker import DockerJobBackend, GPUDockerJobBackend

_DIGEST_IMAGE = re.compile(r"^[^\s]+@sha256:[0-9a-f]{64}$")


def _require_parameters(owner: type, method: str, required: set[str]) -> None:
    parameters = set(inspect.signature(getattr(owner, method)).parameters)
    if not required.issubset(parameters):
        raise RuntimeError(f"Platform SDK Jobs {method} signature changed")


def _docker_backend_has_gpu_allocation_contract() -> bool:
    tree = ast.parse(textwrap.dedent(inspect.getsource(GPUDockerJobBackend.configure_container)))
    allocates_requested_count = any(
        isinstance(node, ast.Call)
        and any(
            keyword.arg == "num_requested"
            and isinstance(keyword.value, ast.Name)
            and keyword.value.id == "num_gpus"
            for keyword in node.keywords
        )
        for node in ast.walk(tree)
    )
    assigns_device_requests = any(
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "device_requests"
        and isinstance(node.ctx, ast.Store)
        for node in ast.walk(tree)
    )
    creates_nvidia_request = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "DeviceRequest"
        and any(
            keyword.arg == "driver"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value == "nvidia"
            for keyword in node.keywords
        )
        for node in ast.walk(tree)
    )
    return allocates_requested_count and assigns_device_requests and creates_nvidia_request


def verify() -> dict[str, object]:
    from gpu_policy import physical_gpu_ids
    from nemo_deployments_plugin.backends.docker import gpu as deployment_gpu
    from nmp.common.docker import gpu_detection
    from nmp.common.docker.gpu_pool import DockerGPUPool as JobGPUPool
    from nmp.common.resources import manager as gpu_manager
    from nmp.core.jobs.controllers.reconciler import JobReconciler

    if not all(
        getattr(method, "_geonemo_cleanup_progress", False)
        for method in (JobReconciler.step, DockerJobBackend.check_step_is_terminal)
    ):
        raise RuntimeError("Platform cleanup must report completed lookup progress")

    if (
        gpu_detection.detect_gpu_device_ids is not physical_gpu_ids
        or gpu_manager.detect_gpu_device_ids is not physical_gpu_ids
        or deployment_gpu.detect_gpu_device_ids is not physical_gpu_ids
    ):
        raise RuntimeError("Platform Jobs must preserve physical GPU device IDs")
    if not all(
        getattr(pool, "_geonemo_reserved_pool_guard", False)
        for pool in (deployment_gpu.DockerGPUPool, JobGPUPool)
    ):
        raise RuntimeError("reservation-enabled allocators must preserve shared workload leases")
    config = yaml.safe_load(Path("/etc/geonemo/nemo-platform.yaml").read_text())
    platform_config = NemoPlatformConfig.model_validate(config["platform"])
    if platform_config.docker.get_reserved_gpu_ids() is not None:
        raise RuntimeError("Platform must discover every GPU exposed by its container")
    task_image = config["jobs"]["executor_defaults"]["docker"]["default_task_image"]
    if not isinstance(task_image, str) or not _DIGEST_IMAGE.fullmatch(task_image):
        raise RuntimeError("Platform Jobs default task image must be digest-pinned")
    execute_image = config["agents"]["deployments"]["default_image"]
    if execute_image != task_image:
        raise RuntimeError("native agent execution and Jobs task images must use one digest")
    helper_image = config["jobs"]["executor_defaults"]["docker"]["storage"][
        "volume_permissions_image"
    ]
    if not isinstance(helper_image, str) or not _DIGEST_IMAGE.fullmatch(helper_image):
        raise RuntimeError("Platform Jobs volume helper image must be digest-pinned")

    init_parameters = list(inspect.signature(DockerJobBackend.init).parameters)
    if init_parameters != ["self"]:
        raise RuntimeError("Platform 0.5 DockerJobBackend.init signature changed")
    if ExecuteAgentJob.name != "execute" or ExecuteAgentJob.container != "cpu-tasks":
        raise RuntimeError("Platform native agent execution job identity changed")
    if not all(
        callable(getattr(ExecuteAgentJob, method, None)) for method in ("to_spec", "compile", "run")
    ):
        raise RuntimeError("Platform native agent execution job contract changed")
    if not {"agent", "input", "environment", "timeout_seconds"}.issubset(
        ExecuteAgentJobConfig.model_fields
    ):
        raise RuntimeError("Platform native agent execution request changed")
    resources = _compute_to_resources(
        ComputeSpecInline.model_validate(
            {
                "resources": {
                    "requests": {"nvidia.com/gpu": "1"},
                    "limits": {"nvidia.com/gpu": "1"},
                }
            }
        )
    )
    if resources is None or resources.get("num_gpus") != 1:
        raise RuntimeError("Platform native agent GPU translation changed")
    cpu_resources = _compute_to_resources(
        ComputeSpecInline.model_validate(
            {
                "resources": {
                    "requests": {"cpu": "1", "memory": "1Gi"},
                    "limits": {"cpu": "4", "memory": "8Gi"},
                }
            }
        )
    )
    if not cpu_resources or cpu_resources.get("num_gpus", 0) != 0:
        raise RuntimeError("Platform hosted agent CPU translation changed")
    if not _docker_backend_has_gpu_allocation_contract():
        raise RuntimeError("Platform Docker GPU allocation contract changed")
    from nemo_agents_plugin.tasks.execute import __main__ as execute_task

    if not callable(getattr(execute_task, "main", None)):
        raise RuntimeError("Platform native agent execution task entrypoint changed")
    for method, required in {
        "retrieve": {"self", "name", "workspace"},
        "get_status": {"self", "name", "workspace"},
        "get_logs": {"self", "name", "workspace", "limit", "page_cursor"},
        "cancel": {"self", "name", "workspace"},
    }.items():
        _require_parameters(JobsResource, method, required)
    _require_parameters(ResultsResource, "list", {"self", "name", "workspace"})
    _require_parameters(
        ResultsResource,
        "download",
        {"self", "name", "job", "workspace"},
    )

    return {
        "platform_version": "0.5.0",
        "docker_jobs_supported": True,
        "agent_invocation_supported": True,
        "agent_invocation_reason": None,
        "agent_gpu_count": 0,
        "vessel_gpu_count": 1,
        "default_task_image": task_image,
    }


if __name__ == "__main__":
    destination = Path("/etc/geonemo/platform-job-capabilities.json")
    expected = json.loads(destination.read_text(encoding="utf-8"))
    actual = verify()
    if actual != expected:
        raise RuntimeError(
            "pinned Platform Jobs capabilities changed: " + json.dumps(actual, sort_keys=True)
        )
