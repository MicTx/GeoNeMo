# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Security policy for the locked NeMo Platform 0.5 Docker executor.

Platform 0.5 does not expose these Docker SDK options in its executor config.  This
startup hook is deliberately small and version-coupled; contract tests make an
upstream change visible before the Platform image lock can be advanced.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import inspect
import json
import os
import re
import sys
from typing import Any

from docker.models.containers import ContainerCollection
from gpu_leases import install as install_gpu_leases
from gpu_policy import allocate_gpu, physical_gpu_ids
from job_policy import (
    harden_job_container,
    is_platform_job_container,
    validate_single_gpu_request,
)
from management_guard import install as install_management_guard
from nemo_deployments_plugin.backends.docker import gpu as deployment_gpu
from nemo_deployments_plugin.backends.docker.backend import (
    DockerDeploymentBackend,
)
from nemo_deployments_plugin.backends.docker.gpu import DockerGPUPool, GPUAllocationError
from nmp.common.docker import gpu_detection
from nmp.common.docker.gpu_pool import DockerGPUPool as JobGPUPool
from nmp.common.docker.gpu_pool import GPUAllocationError as JobGPUAllocationError
from nmp.common.resources import manager as gpu_manager
from reconciliation_progress import install_backend, install_reconciler
from resource_snapshot import start_resource_snapshotter

install_management_guard()

# Docker dispatch uses host device IDs, not ordinals inside this controller.
# Patch both the definition and Platform's eagerly imported function alias.
gpu_detection.detect_gpu_device_ids = physical_gpu_ids
gpu_manager.detect_gpu_device_ids = physical_gpu_ids
deployment_gpu.detect_gpu_device_ids = physical_gpu_ids
install_gpu_leases(DockerGPUPool, JobGPUPool)

_original_build_run_kwargs = DockerDeploymentBackend._build_run_kwargs
_original_extract_host_ports = DockerDeploymentBackend._extract_host_ports
_original_deployment_backend_init = DockerDeploymentBackend.init

_DEPLOYMENT_RESOURCE_SCOPE_ENV = "GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE"
_DEPLOYMENT_RESOURCE_SCOPE = re.compile(r"[a-z0-9](?:[a-z0-9._-]{0,126}[a-z0-9])?")


def _scoped_deployment_backend_init(self: Any) -> None:
    """Fence Docker reconciliation to one explicitly named Compose plane."""

    resource_scope = os.environ.get(_DEPLOYMENT_RESOURCE_SCOPE_ENV, "").strip()
    if not _DEPLOYMENT_RESOURCE_SCOPE.fullmatch(resource_scope):
        raise RuntimeError(
            f"{_DEPLOYMENT_RESOURCE_SCOPE_ENV} must be a lowercase, Docker-label-safe "
            "environment identity between 1 and 128 characters"
        )
    _original_deployment_backend_init(self)
    self._executor_config.resource_scope = resource_scope


DockerDeploymentBackend.init = _scoped_deployment_backend_init


def _hardened_build_run_kwargs(self: Any, **arguments: Any) -> dict[str, Any]:
    run_kwargs = _original_build_run_kwargs(self, **arguments)

    ports = run_kwargs.get("ports")
    if isinstance(ports, dict):
        run_kwargs["ports"] = {
            name: ("127.0.0.1", binding) if isinstance(binding, int) else binding
            for name, binding in ports.items()
        }

    # Candidate images are trusted executable code, but they never need root or
    # ambient Linux capabilities in the single-host prototype plane.
    run_kwargs["user"] = "1000:1000"
    run_kwargs["cap_drop"] = ["ALL"]
    run_kwargs["security_opt"] = ["no-new-privileges:true"]
    if run_kwargs.get("device_requests"):
        validate_single_gpu_request(run_kwargs, required=True)
        run_kwargs["runtime"] = "nvidia"
    return run_kwargs


DockerDeploymentBackend._build_run_kwargs = _hardened_build_run_kwargs


def _network_aware_extract_host_ports(
    self: Any, container: Any, *, protocol: str | None = None
) -> dict[int, int]:
    ports = _original_extract_host_ports(self, container, protocol=protocol)
    if ports or self._executor_config.endpoint_mode != "network":
        return ports

    # Docker intentionally does not publish host NAT mappings for an internal
    # network. Platform network mode reaches the workload by private DNS, so
    # declared container ports are sufficient for endpoint and probe creation.
    exposed = (container.attrs.get("Config") or {}).get("ExposedPorts") or {}
    result: dict[int, int] = {}
    for declaration in exposed:
        port, _, declared_protocol = str(declaration).partition("/")
        if protocol is not None and declared_protocol != protocol:
            continue
        if port.isdigit():
            result[int(port)] = int(port)
    return result


DockerDeploymentBackend._extract_host_ports = _network_aware_extract_host_ports


def _idempotent_allocate_gpu(
    self: DockerGPUPool, workload_id: str, num_requested: int = 1
) -> list[int]:
    """Reuse the workload's lease when Platform recreates a lost backend."""

    with self._mutex:
        try:
            return allocate_gpu(self.gpu_to_workload_id, workload_id, num_requested)
        except RuntimeError as exc:
            raise GPUAllocationError(str(exc)) from exc


DockerGPUPool.allocate_gpu = _idempotent_allocate_gpu

_original_job_allocate = JobGPUPool.allocate_gpu


def _idempotent_job_allocate(self: Any, workload_id: str, num_requested: int = 1) -> list[int]:
    if not os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip() and not json.loads(
        os.environ.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]")
    ):
        return _original_job_allocate(self, workload_id, num_requested)
    with self._mutex:
        try:
            return allocate_gpu(self.gpu_to_workload_id, workload_id, num_requested)
        except RuntimeError as exc:
            available = sum(value is None for value in self.gpu_to_workload_id.values())
            raise JobGPUAllocationError(
                str(exc),
                requested=num_requested,
                available=available,
                total=len(self.gpu_to_workload_id),
            ) from exc


JobGPUPool.allocate_gpu = _idempotent_job_allocate


_JOBS_BACKEND_MODULE = "nmp.core.jobs.controllers.backends.docker"
_JOBS_RECONCILER_MODULE = "nmp.core.jobs.controllers.reconciler"


def _patch_jobs_backend(module: Any) -> None:
    backend = getattr(module, "DockerJobBackend", None)
    if backend is None:
        raise RuntimeError("locked Platform Jobs Docker backend is unavailable")
    if list(inspect.signature(backend.init).parameters) != ["self"]:
        raise RuntimeError("locked Platform Jobs Docker backend signature changed")
    if getattr(backend, "_geonemo_hardened", False):
        return

    original_init = backend.init

    def hardened_init(self: Any) -> None:
        volume_name = os.environ.get("GEONEMO_NEMO_JOBS_VOLUME", "").strip()
        if not volume_name or "/" in volume_name or "\\" in volume_name:
            raise RuntimeError("Platform Jobs requires an explicit named storage volume")
        profile_config = getattr(self, "_execution_profile_config", None)
        storage_config = getattr(profile_config, "storage", None)
        networking_config = getattr(profile_config, "networking", None)
        if storage_config is None or not hasattr(storage_config, "volume_name"):
            raise RuntimeError("locked Platform Jobs storage contract changed")
        if networking_config is None or not hasattr(networking_config, "job_container_network"):
            raise RuntimeError("locked Platform Jobs networking contract changed")
        storage_config.volume_name = volume_name
        networking_config.job_container_network = os.environ[
            "NEMO_JOBS_DEFAULT_DOCKER_NETWORK"
        ].strip()
        original_init(self)

    backend.init = hardened_init
    backend._geonemo_hardened = True
    install_backend(backend)

    # DockerClient.containers is a property which returns a new collection for
    # every access. Patch the stable SDK class, but only harden requests marked
    # with Platform Jobs labels or the locked backend's helper-name prefixes.
    if not getattr(ContainerCollection, "_geonemo_jobs_hardened", False):
        original_create = ContainerCollection.create

        def hardened_create(self: Any, *args: Any, **kwargs: Any) -> Any:
            if is_platform_job_container(kwargs):
                if args:
                    raise RuntimeError(
                        "Platform Jobs used an unsupported positional Docker request"
                    )
                kwargs = harden_job_container(kwargs)
                if os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip():
                    from gpu_control import annotate_job_allocation

                    annotate_job_allocation(kwargs)
            return original_create(self, *args, **kwargs)

        ContainerCollection.create = hardened_create
        ContainerCollection._geonemo_jobs_hardened = True


def _patch_jobs_module(module: Any) -> None:
    if module.__name__ == _JOBS_BACKEND_MODULE:
        _patch_jobs_backend(module)
    else:
        install_reconciler(module.JobReconciler)


class _JobsPatchLoader(importlib.abc.Loader):
    def __init__(self, wrapped: importlib.abc.Loader) -> None:
        self.wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        creator = getattr(self.wrapped, "create_module", None)
        return creator(spec) if creator is not None else None

    def exec_module(self, module: Any) -> None:
        self.wrapped.exec_module(module)
        _patch_jobs_module(module)


class _JobsPatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in {_JOBS_BACKEND_MODULE, _JOBS_RECONCILER_MODULE}:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            raise RuntimeError("locked Platform Jobs Docker backend cannot be patched")
        spec.loader = _JobsPatchLoader(spec.loader)
        return spec


for _module_name in (_JOBS_BACKEND_MODULE, _JOBS_RECONCILER_MODULE):
    if _module_name in sys.modules:
        _patch_jobs_module(sys.modules[_module_name])
if any(name not in sys.modules for name in (_JOBS_BACKEND_MODULE, _JOBS_RECONCILER_MODULE)):
    sys.meta_path.insert(0, _JobsPatchFinder())

start_resource_snapshotter()
