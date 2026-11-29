# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve Docker leases across a reservation cutover in locked Platform 0.5."""

from __future__ import annotations

import json
import os
import subprocess
import threading

_initializing = threading.Lock()
_assignments = None
_mutex = threading.Lock()


def _controlled():
    return bool(os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip()) or bool(
        json.loads(os.environ.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]"))
    )


def _release_admissions(workload_id):
    if not os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip():
        return
    from gpu_control import store

    state = store()
    for request in state.active():
        if request["metadata"].get("workload_id") == workload_id:
            state.finish(request["id"], "released")
# Keep recovered owner sets JSON serializable in the locked pools' string map.
# gpu_policy.allocate_gpu recognizes this private encoding for existing owners.
SHARED_PREFIX = "geonemo-shared-gpu:"


def restore_leases(containers, available, uuid_to_id=None, *, scope=None):
    assignments = dict.fromkeys(available)
    if scope is None:
        scope = os.environ["GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE"]
    for container in containers:
        state = container.get("State", {}).get("Status")
        if state not in {"running", "created", "restarting", "paused"}:
            continue
        labels = container["Config"].get("Labels") or {}
        if labels.get("com.docker.compose.project") == "geonemo-services-production" and labels.get(
            "com.docker.compose.service"
        ) in {"nemo-platform", "dcgm-exporter", "clay"}:
            continue
        job = labels.get("nmp.nvidia.com/job_step_id")
        agent = labels.get("nemo.nvidia.com/deployment-workspace") and labels.get(
            "nemo.nvidia.com/deployment-name"
        )
        # Docker GPU visibility is not a Platform lease. External containers
        # and bare CUDA processes may share Clay's device without blocking it.
        if not job and not agent:
            continue
        owner = job or "external:" + container["Id"]
        if labels.get("nemo.nvidia.com/resource-scope") == scope:
            workspace = labels.get("nemo.nvidia.com/deployment-workspace")
            name = labels.get("nemo.nvidia.com/deployment-name")
            if workspace and name:
                owner = workspace + "/" + name
        for request in container.get("HostConfig", {}).get("DeviceRequests") or []:
            if request.get("Count", 0) != 0:
                raise RuntimeError("Platform GPU lease must identify its allocated devices")
            for value in request.get("DeviceIDs") or []:
                if str(value).isdigit():
                    device = int(value)
                elif value in (uuid_to_id or {}):
                    device = uuid_to_id[value]
                else:
                    raise RuntimeError("unsupported GPU lease identity")
                if device not in assignments:
                    runtime_network = os.environ.get("NEMO_JOBS_DEFAULT_DOCKER_NETWORK")
                    own_agent = labels.get("nemo.nvidia.com/resource-scope") == scope
                    own_job = bool(runtime_network) and (
                        container.get("HostConfig", {}).get("NetworkMode") == runtime_network
                        or runtime_network in container.get("NetworkSettings", {}).get(
                            "Networks", {}
                        )
                    )
                    if (
                        os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip()
                        and runtime_network and not own_agent and not own_job
                    ):
                        # A foreign controller's lease outside our launch pool
                        # neither consumes our capacity nor blocks initialization.
                        continue
                    raise RuntimeError("existing workload lease conflicts with GPU reservation")
                existing = assignments[device]
                if existing is None or existing == owner:
                    assignments[device] = owner
                else:
                    owners = (
                        json.loads(existing[len(SHARED_PREFIX):])
                        if existing.startswith(SHARED_PREFIX) else [existing]
                    )
                    assignments[device] = SHARED_PREFIX + json.dumps(
                        sorted(set(owners) | {owner}), separators=(",", ":")
                    )
    return assignments


def discover_leases(available):
    import docker

    client = docker.from_env()
    try:
        rows = [container.attrs for container in client.containers.list(all=True)]
    finally:
        client.close()
    inventory = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    mapping = json.loads(os.environ.get("GEONEMO_NEMO_GPU_DEVICE_MAP", "{}")) or {
        uuid.strip(): int(index.strip())
        for index, uuid in (line.split(",") for line in inventory.splitlines())
    }
    return restore_leases(rows, available, mapping)


def _initializer(original):
    def initialize(self, reserved_gpu_device_ids):
        global _assignments
        original(self, reserved_gpu_device_ids)
        if not _controlled():
            return
        with _initializing:
            if _assignments is None:
                _assignments = discover_leases(reserved_gpu_device_ids)
                if os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip():
                    from gpu_control import reconcile_allocations

                    reconcile_allocations(_assignments)
            if set(_assignments) != set(reserved_gpu_device_ids):
                raise RuntimeError("agent and GPU-job allocator inventories differ")
            self.gpu_to_workload_id = _assignments
            self._mutex = _mutex

    return initialize


def _releaser(original):
    def release(self, workload_id):
        if not _controlled():
            return original(self, workload_id)
        with self._mutex:
            released = []
            for device, owner in self.gpu_to_workload_id.items():
                if owner and owner.startswith(SHARED_PREFIX):
                    owners = json.loads(owner[len(SHARED_PREFIX):])
                    if workload_id not in owners:
                        continue
                    owners.remove(workload_id)
                    self.gpu_to_workload_id[device] = (
                        owners[0]
                        if len(owners) == 1
                        else SHARED_PREFIX + json.dumps(owners, separators=(",", ":"))
                    )
                    released.append(device)
                elif owner == workload_id:
                    self.gpu_to_workload_id[device] = None
                    released.append(device)
            _release_admissions(workload_id)
            return released

    return release


def install(*pool_types):
    """Share one restored map/mutex only when operator reservations are enabled."""
    for pool_type in pool_types:
        pool_type.__init__ = _initializer(pool_type.__init__)
        pool_type.release_gpu = _releaser(pool_type.release_gpu)
        pool_type._geonemo_reserved_pool_guard = True
