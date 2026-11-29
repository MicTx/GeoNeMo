# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed Docker policy for containers created by the Platform Jobs backend."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

_HELPER_PREFIXES = (
    "job-init-",
    "job-cleanup-",
    "job-volume-",
    "workload-token-write-",
)
_HELPER_CAPABILITIES = ["CHOWN", "DAC_OVERRIDE", "FOWNER"]
_FORBIDDEN_MOUNT_MARKERS = (
    "docker.sock",
    "postgres",
    "geonemo-services-gkb",
    "geonemo-services-media",
)
_DIGEST_IMAGE = re.compile(r"^[^\s]+@sha256:[0-9a-f]{64}$")
_TASK_VOLUME_PREFIXES = (
    "task-storage-",
    "task-config-",
    "task-workload-identity-",
)


def bind_task_data_plane(arguments: dict[str, Any]) -> None:
    """Keep worker IO on its own network and resolve credentials before dispatch."""
    environment = arguments.get("environment") or {}
    if not isinstance(environment, Mapping) or not environment.get("NEMO_JOB_FILESET"):
        return
    environment = dict(environment)
    if environment.get("NEMO_JOB_SECRETS"):
        from nmp.core.jobs.controllers.backends.subprocess_runtime import inject_secret_env_vars

        inject_secret_env_vars(environment, secrets_url=os.environ["NMP_BASE_URL"])
        environment.pop("NEMO_JOB_SECRETS", None)
    endpoint = os.environ.get("GEONEMO_NEMO_TASK_DATA_ENDPOINT", "http://nemo-platform:8080")
    if os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip():
        environment["GEONEMO_GPU_ADMISSION_ENDPOINT"] = endpoint
    else:
        environment.pop("GEONEMO_GPU_ADMISSION_ENDPOINT", None)
    previous = environment.get("NMP_BASE_URL", "")
    for name in list(environment):
        if name == "NMP_BASE_URL" or (name.startswith("NMP_") and name.endswith("_URL")):
            environment[name] = endpoint
    logs = environment.get("NMP_JOB_LAUNCHER_OTLP_LOGS_ENDPOINT", "")
    if previous and logs.startswith(previous.rstrip("/") + "/"):
        environment["NMP_JOB_LAUNCHER_OTLP_LOGS_ENDPOINT"] = (
            endpoint.rstrip("/") + logs[len(previous.rstrip("/")) :]
        )
    arguments["environment"] = environment


def _runtime_network() -> str:
    network = os.environ.get("NEMO_JOBS_DEFAULT_DOCKER_NETWORK", "").strip()
    if not network or network in {"bridge", "host", "none"}:
        raise RuntimeError("Platform Jobs requires an explicit isolated Docker network")
    return network


def _validate_storage(arguments: Mapping[str, Any]) -> None:
    volumes = arguments.get("volumes") or {}
    if not isinstance(volumes, Mapping):
        raise RuntimeError("Platform Jobs supplied an invalid Docker volume mapping")
    sources = [str(source) for source in volumes]

    mounts = arguments.get("mounts") or []
    if not isinstance(mounts, list):
        raise RuntimeError("Platform Jobs supplied an invalid Docker mount list")
    for mount in mounts:
        source = str(mount.get("Source") or mount.get("source") or "")
        mount_type = str(mount.get("Type") or mount.get("type") or "volume")
        if mount_type == "bind":
            raise RuntimeError("Platform Jobs must not bind host paths")
        sources.append(source)

    for source in sources:
        lowered = source.casefold()
        if source.startswith("/") or any(marker in lowered for marker in _FORBIDDEN_MOUNT_MARKERS):
            raise RuntimeError("Platform Jobs requested forbidden service-plane storage")
        jobs_volume = os.environ.get("GEONEMO_NEMO_JOBS_VOLUME", "").strip()
        if not jobs_volume:
            raise RuntimeError("Platform Jobs requires an explicit named storage volume")
        if source != jobs_volume and not source.startswith(_TASK_VOLUME_PREFIXES):
            raise RuntimeError("Platform Jobs requested storage outside its owned volume set")


def _validate_image(arguments: Mapping[str, Any], *, helper: bool) -> None:
    image = str(arguments.get("image") or "").strip()
    if helper:
        candidates = {os.environ.get("GEONEMO_NEMO_JOBS_HELPER_IMAGE", "").strip()}
    else:
        candidates = {
            os.environ.get("GEONEMO_NEMO_JOBS_TASK_IMAGE", "").strip(),
            os.environ.get("GEONEMO_VESSEL_S1_WORKER_IMAGE", "").strip(),
            os.environ.get("GEONEMO_VESSEL_S2_WORKER_IMAGE", "").strip(),
        }
    allowed = {candidate for candidate in candidates if _DIGEST_IMAGE.fullmatch(candidate)}
    if image not in allowed:
        raise RuntimeError("Platform Jobs requested an unreviewed container image")


def validate_single_gpu_request(arguments: Mapping[str, Any], *, required: bool) -> None:
    """Admit only one allocator-selected NVIDIA GPU device."""

    requests = arguments.get("device_requests") or []
    if not requests:
        if required:
            raise RuntimeError("Agent workload requires exactly one GPU")
        return
    if not isinstance(requests, list) or len(requests) != 1:
        raise RuntimeError("Agent workload requires exactly one GPU request")
    request = requests[0]
    if not isinstance(request, Mapping):
        raise RuntimeError("Agent workload supplied an invalid GPU request")

    def field(name: str) -> Any:
        snake_name = re.sub(r"(?<!^)(?=[A-Z])", "_", name).casefold()
        return request.get(name, request.get(snake_name))

    device_ids = field("DeviceIDs")
    if (
        field("Driver") != "nvidia"
        or field("Count") not in {None, 0}
        or field("Capabilities") != [["gpu"]]
        or field("Options") not in (None, {})
        or not isinstance(device_ids, list)
        or len(device_ids) != 1
        or not isinstance(device_ids[0], str)
        or not device_ids[0].isdigit()
    ):
        raise RuntimeError("Agent workload supplied an unreviewed GPU request")


def harden_job_container(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and harden one Docker create request without mutating its input."""

    hardened = dict(arguments)
    expected_network = _runtime_network()
    requested_network = str(hardened.get("network") or expected_network)
    if requested_network != expected_network:
        raise RuntimeError("Platform Jobs attempted to escape its isolated Docker network")
    if hardened.get("ports") or hardened.get("publish_all_ports"):
        raise RuntimeError("Platform Jobs must not publish host ports")
    if hardened.get("privileged"):
        raise RuntimeError("Platform Jobs must not launch privileged containers")
    name = str(hardened.get("name") or "")
    helper = name.startswith(_HELPER_PREFIXES)
    _validate_image(hardened, helper=helper)
    _validate_storage(hardened)
    vessel_images = {
        os.environ.get("GEONEMO_VESSEL_S1_WORKER_IMAGE", "").strip(),
        os.environ.get("GEONEMO_VESSEL_S2_WORKER_IMAGE", "").strip(),
    }
    vessel = str(hardened.get("image") or "") in vessel_images
    validate_single_gpu_request(hardened, required=vessel)
    if helper and hardened.get("device_requests"):
        raise RuntimeError("Platform Jobs helpers must not receive GPUs")
    if hardened.get("device_requests"):
        # With Toolkit 1.18+, this uses CDI-backed OCI device grants rather
        # than runc's hook-only grants that a cgroup update can discard.
        hardened["runtime"] = "nvidia"
    for option in (
        "devices",
        "extra_hosts",
        "ipc_mode",
        "pid_mode",
        "uts_mode",
        "userns_mode",
        "volumes_from",
    ):
        if hardened.get(option):
            raise RuntimeError("Platform Jobs requested a forbidden Docker isolation option")
    # Resident S2 needs the isolated task plane for each GPU admission. Cold
    # vessel jobs remain admitted for their entire allocation without networking.
    resident_admission = (
        vessel
        and str(hardened.get("image") or "")
        == os.environ.get("GEONEMO_VESSEL_S2_WORKER_IMAGE", "").strip()
        and (hardened.get("labels") or {}).get("nmp.nvidia.com/job_step_name")
        == "initialized-s2"
        and bool(os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip())
    )
    hardened["network"] = "none" if vessel and not resident_admission else expected_network
    hardened["privileged"] = False
    hardened["cap_drop"] = ["ALL"]
    hardened["security_opt"] = ["no-new-privileges:true"]
    hardened["pids_limit"] = 512
    hardened["mem_limit"] = "32g" if vessel else "8g"
    hardened["nano_cpus"] = 8_000_000_000 if vessel else 4_000_000_000
    if helper:
        # Storage initialization and cleanup require only these filesystem
        # capabilities; task containers receive none.
        hardened["cap_add"] = list(_HELPER_CAPABILITIES)
    else:
        hardened["user"] = "1000:1000"
        hardened.pop("cap_add", None)
        bind_task_data_plane(hardened)
        if hardened["network"] == "none":
            environment = dict(hardened.get("environment") or {})
            environment.pop("GEONEMO_GPU_ADMISSION_ENDPOINT", None)
            hardened["environment"] = environment
    return hardened


def is_platform_job_container(arguments: Mapping[str, Any]) -> bool:
    """Return whether Docker create arguments belong to the Platform Jobs plane."""

    name = str(arguments.get("name") or "")
    if name.startswith(_HELPER_PREFIXES):
        return True
    labels = arguments.get("labels") or {}
    return isinstance(labels, Mapping) and (
        "nmp.nvidia.com/job_id" in labels
        or labels.get("nmp.nvidia.com/managed_by") == "jobs-controller"
    )


__all__ = [
    "harden_job_container",
    "is_platform_job_container",
    "validate_single_gpu_request",
]
