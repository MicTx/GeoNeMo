# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private GPU policy transport and host observation inside Docker-owning Platform."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

from gpu_admission import GpuAdmissionStore, GpuPolicyConflict, GpuUnavailable

_gate = threading.Lock()
_store = None
PREFIX = "/geonemo/gpus"


def configured():
    return bool(os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip())


def store():
    global _store
    if not configured():
        raise GpuUnavailable("GPU admission controls are not configured")
    with _gate:
        if _store is None:
            selected = json.loads(os.environ["GEONEMO_GPU_POOL_UUIDS"])
            if not isinstance(selected, list):
                raise ValueError("GPU launch pool must be a JSON UUID list")
            reserved = json.loads(os.environ.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]"))
            if not set(reserved) <= set(selected):
                raise ValueError("reserved Clay GPU must belong to the launch pool")
            path = Path(
                os.environ.get("GEONEMO_GPU_POLICY_PATH", "/var/lib/nemo/geonemo-gpu.sqlite3")
            )
            result = GpuAdmissionStore(path)
            result.initialize(selected)
            _store = result
        return _store


def inventory():
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout
    mapping = json.loads(os.environ.get("GEONEMO_NEMO_GPU_DEVICE_MAP", "{}"))
    rows = []
    for line in output.splitlines():
        index, uuid, model, memory = [value.strip() for value in line.split(",", 3)]
        rows.append(
            {
                "uuid": uuid,
                "index": mapping.get(uuid, int(index)),
                "model": model,
                "memory_total_bytes": int(float(memory) * 1024**2),
            }
        )
    return rows


def uuid_map():
    return {row["index"]: row["uuid"] for row in inventory()}


def process_identity(pid=None):
    pid = pid or os.getpid()
    ticks = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    return f"{pid}:{ticks}"


def reconcile_allocations(assignments):
    """Recover leases without preserving abandoned pre-container admissions forever."""
    owners = set()
    for owner in assignments.values():
        if owner and owner.startswith("geonemo-shared-gpu:"):
            owners.update(json.loads(owner.removeprefix("geonemo-shared-gpu:")))
        elif owner:
            owners.add(owner)
    state = store()
    for request in state.active():
        metadata = request["metadata"]
        if metadata.get("kind") != "allocation" or metadata.get("workload_id") in owners:
            continue
        allocator = metadata.get("allocator_process", "")
        try:
            alive = process_identity(int(allocator.split(":")[0])) == allocator
        except (OSError, ValueError):
            alive = False
        if not alive:
            state.finish(request["id"], "allocator_restarted")


def container_devices(attrs, mapping):
    result = set()
    for request in attrs.get("HostConfig", {}).get("DeviceRequests") or []:
        for value in request.get("DeviceIDs") or []:
            value = str(value)
            uuid = mapping.get(int(value)) if value.isdigit() else value
            if uuid in mapping.values():
                result.add(uuid)
    return sorted(result)


def gpu_processes():
    """NVML process identities supplement grants; visibility alone is not usage."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        result = {}
        for line in output.splitlines():
            uuid, pid = [part.strip() for part in line.split(",", 1)]
            if pid.isdigit():
                result.setdefault(uuid, set()).add(pid)
        return result
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def annotate_job_allocation(arguments):
    """Capture tool identity before startup, including older pinned cold workers."""
    import uuid

    if not configured():
        return
    labels = arguments.get("labels") or {}
    job = labels.get("nmp.nvidia.com/job_id", "")
    if not job.startswith(("geonemo-vsl-s1-", "geonemo-vsl-s2-")):
        return
    resident = labels.get("nmp.nvidia.com/job_step_name") == "initialized-s2"
    metadata = {"job_id": job}
    if not resident:
        metadata.update(
            tool="vessel_detection",
            run_id=str(uuid.UUID(job.split("-")[3])),
            model="s1-circlenet-b5-fold0-v2" if "-s1-" in job else "s2-allenai-nine-band-v1",
        )
    state = store()
    for request in state.active():
        if request["metadata"].get("kind") == "allocation" and request["metadata"].get(
            "workload_id"
        ) == labels.get("nmp.nvidia.com/job_step_id"):
            state.annotate_allocation(request["id"], metadata)


def worker_identity(peer):
    """Resolve worker identity from Docker's actual peer IP, never request claims."""
    import docker
    from nmp.core.jobs.controllers.backends.docker import _resolve_jobs_controller_instance_id

    network = os.environ["NEMO_JOBS_DEFAULT_DOCKER_NETWORK"]
    owner = os.environ.get("NMP_JOBS_DOCKER_OWNER_ID") or _resolve_jobs_controller_instance_id()
    client = docker.from_env()
    try:
        containers = client.containers.list(
            filters={
                "network": network,
                "label": [
                    "nmp.nvidia.com/managed_by=jobs-controller",
                    f"nmp.nvidia.com/jobs_controller_instance_id={owner}",
                ],
            }
        )
        for container in containers[:512]:
            attrs = container.attrs
            addresses = attrs.get("NetworkSettings", {}).get("Networks", {}).get(network, {})
            if peer not in {addresses.get("IPAddress"), addresses.get("GlobalIPv6Address")}:
                continue
            if not attrs.get("State", {}).get("Running"):
                continue
            devices = container_devices(attrs, uuid_map())
            labels = attrs.get("Config", {}).get("Labels") or {}
            if len(devices) != 1:
                continue
            return {
                "uuid": devices[0],
                "worker_id": container.id,
                "job_id": labels.get("nmp.nvidia.com/job_id", ""),
                "workload_id": labels.get("nmp.nvidia.com/job_step_id", ""),
                "kind": "tool",
            }
    finally:
        client.close()
    return None


def service_container(peer):
    """Bind short service admissions to the actual backend container lifetime."""
    import docker

    network = os.environ["GEONEMO_NEMO_MANAGEMENT_NETWORK"]
    client = docker.from_env()
    try:
        for container in client.containers.list(filters={"network": network})[:512]:
            addresses = (
                container.attrs.get("NetworkSettings", {}).get("Networks", {}).get(network, {})
            )
            if peer in {addresses.get("IPAddress"), addresses.get("GlobalIPv6Address")}:
                return container.id
    finally:
        client.close()
    raise GpuUnavailable("GPU request service identity is unavailable")


def snapshot():
    import time

    import docker
    from resource_snapshot import _dcgm_snapshot

    state = store()
    policy = state.policy()
    rows = inventory()
    mapping = {row["index"]: row["uuid"] for row in rows}
    devices = {row["uuid"]: row for row in policy["devices"]}
    reserved = json.loads(os.environ.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]"))
    try:
        dcgm = _dcgm_snapshot(
            os.environ.get("GEONEMO_AGENT_DCGM_ENDPOINT", "http://dcgm-exporter:9400")
        )
    except Exception:
        dcgm = {}
    active = state.active()
    processes = gpu_processes()
    unmatched = {uuid: set(pids) for uuid, pids in processes.items()}
    owners = {uuid: [] for uuid in mapping.values()}
    client = docker.from_env()
    try:
        for container in client.containers.list()[:512]:
            attrs = container.attrs
            labels = attrs.get("Config", {}).get("Labels") or {}
            service = labels.get("com.docker.compose.service")
            if service in {"nemo-platform", "dcgm-exporter"}:
                continue
            uuids = container_devices(attrs, mapping)
            observed_processes = set()
            if attrs.get("HostConfig", {}).get("DeviceRequests"):
                try:
                    top = container.top(ps_args="-eo pid")
                    column = top["Titles"].index("PID")
                    pids = {process[column] for process in top["Processes"]}
                    for uuid, gpu_pids in processes.items():
                        if gpu_pids & pids and uuid in owners:
                            observed_processes.add(uuid)
                            unmatched[uuid] -= pids
                except Exception:
                    pass  # Missing process attribution never manufactures ownership.
                uuids = sorted(set(uuids) | observed_processes)
            # Explicit CUDA visibility is an allocation hint for shared CI runners;
            # an unrestricted Docker visibility grant alone is not GPU ownership.
            if not uuids:
                env = dict(
                    v.split("=", 1) for v in attrs.get("Config", {}).get("Env", []) if "=" in v
                )
                for value in env.get("CUDA_VISIBLE_DEVICES", "").split(","):
                    value = value.strip()
                    uuid = mapping.get(int(value)) if value.isdigit() else value
                    if uuid in owners:
                        uuids.append(uuid)
            management = os.environ.get("GEONEMO_NEMO_MANAGEMENT_NETWORK")
            production = bool(management) and management in attrs.get("NetworkSettings", {}).get(
                "Networks", {}
            )
            job = labels.get("nmp.nvidia.com/job_id")
            if job:
                network = os.environ.get("NEMO_JOBS_DEFAULT_DOCKER_NETWORK")
                production = network in attrs.get("NetworkSettings", {}).get("Networks", {})
                if not production and attrs.get("HostConfig", {}).get("NetworkMode") == "none":
                    owner = os.environ.get("NMP_JOBS_DOCKER_OWNER_ID")
                    if not owner:
                        from nmp.core.jobs.controllers.backends.docker import (
                            _resolve_jobs_controller_instance_id,
                        )

                        owner = _resolve_jobs_controller_instance_id()
                    production = (
                        labels.get("nmp.nvidia.com/managed_by") == "jobs-controller"
                        and labels.get("nmp.nvidia.com/jobs_controller_instance_id") == owner
                    )
            kind = (
                "embedding_model"
                if production and service == "clay"
                else (
                    "tool_worker" if production and job else "agent" if production else "external"
                )
            )
            for uuid in uuids:
                owners[uuid].append(
                    {
                        "id": container.id[:12],
                        "name": container.name,
                        "kind": kind,
                        "job_id": job,
                        "model": "clay-v1.5" if service == "clay" else None,
                        "gpu_process_observed": uuid in observed_processes,
                    }
                )
        # Admissions whose worker disappeared are terminated explicitly, never
        # expired by elapsed time while potentially active GPU work continues.
        running = {container.id for container in client.containers.list()}
        for request in active:
            worker = request["metadata"].get("worker_id")
            if worker and worker not in running:
                state.finish(request["id"], "worker_disappeared")
        active = state.active()
    finally:
        client.close()
    for uuid, pids in unmatched.items():
        if pids and uuid in owners:
            owners[uuid].append(
                {
                    "id": "unknown-" + uuid,
                    "name": "Unattributed GPU process",
                    "kind": "unknown",
                    "gpu_process_observed": True,
                }
            )
    now = time.time()
    observed = set(mapping.values())
    # Keep configured-but-missing devices visible rather than silently shrinking the pool.
    rows.extend(
        {"uuid": uuid, "index": None, "model": "Unavailable", "memory_total_bytes": None}
        for uuid in devices
        if uuid not in observed
    )
    for row in rows:
        uuid = row["uuid"]
        setting = devices.get(uuid, {})
        requests = [
            r
            for r in active
            if r["uuid"] == uuid
            and (
                r["metadata"].get("kind") != "allocation"
                or (
                    r["metadata"].get("tool")
                    and not any(
                        other["metadata"].get("kind") == "tool"
                        and other["metadata"].get("workload_id") == r["metadata"].get("workload_id")
                        for other in active
                    )
                )
            )
        ]
        enabled = bool(setting.get("selected") and setting.get("enabled"))
        sample = dcgm.get(uuid, {})
        row.update(
            selected=bool(setting.get("selected")),
            enabled=enabled,
            present=uuid in observed,
            reserved=uuid in reserved,
            state="enabled"
            if enabled
            else ("draining" if any(r["uuid"] == uuid for r in active) else "disabled"),
            owners=owners.get(uuid, []),
            requests=requests,
            sampled_at=now if sample else None,
            utilization_percent=sample.get("DCGM_FI_DEV_GPU_UTIL"),
            memory_used_bytes=(
                sample["DCGM_FI_DEV_FB_USED"] * 1024**2 if "DCGM_FI_DEV_FB_USED" in sample else None
            ),
            temperature_celsius=sample.get("DCGM_FI_DEV_GPU_TEMP"),
        )
    return {
        "revision": policy["revision"],
        "applied_revision": policy["revision"],
        "observed_at": now,
        "gpus": rows,
        "history": state.history(),
        "audit": state.audit(),
    }


def dispatch(method, path, body, identity=None):
    state = store()
    if identity is not None and path not in {
        PREFIX + "/admissions",
        PREFIX + "/finish",
        PREFIX + "/availability",
    }:
        return 403, {"detail": "GPU worker admission only"}
    if path == PREFIX and method == "GET":
        return 200, snapshot()
    if path == PREFIX + "/policy" and method == "PATCH" and identity is None:
        if type(body.get("enabled")) is not bool or type(body.get("revision")) is not int:
            return 422, {"detail": "GPU enabled flag and revision required"}
        policy = state.set_enabled(body["uuid"], body["enabled"], body["revision"], body["actor"])
        return 200, {"revision": policy["revision"], "applied_revision": policy["revision"]}
    if path == PREFIX + "/admissions" and method == "POST":
        metadata = body.get("metadata", {})
        if identity is not None:
            metadata = {**metadata, **identity}
        uuid = identity["uuid"] if identity else body["uuid"]
        request_id = (identity["worker_id"] + ":" if identity else "") + body["request_id"]
        with state.transaction() as db:
            # A per-run S1 container was admitted at allocation time. It may
            # initialize and finish that single run after disablement. Resident
            # S2 workers never inherit admission for future requests this way.
            allocated = False
            if identity and identity["job_id"].startswith("geonemo-vsl-s1-"):
                allocated = any(
                    row["uuid"] == uuid
                    and json.loads(row["metadata"]).get("kind") == "allocation"
                    and json.loads(row["metadata"]).get("workload_id") == identity["workload_id"]
                    for row in db.execute("SELECT * FROM requests WHERE finished_at IS NULL")
                )
            state.admit_in(db, uuid, request_id, metadata, already_allocated=allocated)
        return 200, {"request_id": request_id, "uuid": uuid}
    if path == PREFIX + "/availability" and method == "POST" and identity:
        with state.transaction() as db:
            state.require_enabled(db, identity["uuid"])
        return 200, {"enabled": True}
    if path == PREFIX + "/finish" and method == "POST":
        request_id = body["request_id"]
        if identity and not request_id.startswith(identity["worker_id"] + ":"):
            return 403, {"detail": "GPU request belongs to another worker"}
        state.finish(request_id, body.get("outcome", "completed"))
        return 200, {"finished": True}
    return 404, {"detail": "GPU operation not found"}


async def handle(scope, receive, send, *, management):
    import asyncio
    from functools import partial

    identity = None
    try:
        if not management:
            identity = await asyncio.to_thread(worker_identity, scope["client"][0])
            if identity is None:
                status, result = 403, {"detail": "Managed GPU worker required"}
                raise PermissionError
        raw = b""
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            raw += message.get("body", b"")
            if len(raw) > 8192:
                raise ValueError("GPU control request too large")
            more = message.get("more_body", False)
        body = json.loads(raw) if raw else {}
        if not isinstance(body, dict):
            raise ValueError("GPU control body must be an object")
        if management and scope["path"] == PREFIX + "/admissions":
            metadata = body.get("metadata", {})
            if metadata.get("kind") == "embedding" and not metadata.get("job_id"):
                metadata["worker_id"] = await asyncio.to_thread(
                    service_container, scope["client"][0]
                )
        status, result = await asyncio.to_thread(
            partial(dispatch, scope["method"], scope["path"], body, identity)
        )
    except PermissionError:
        pass
    except GpuPolicyConflict as exc:
        status, result = 409, {"detail": str(exc)}
    except GpuUnavailable as exc:
        status, result = 503, {"detail": str(exc)}
    except (ValueError, KeyError, TypeError):
        status, result = 422, {"detail": "Invalid GPU control request"}
    except Exception:
        status, result = 503, {"detail": "GPU policy or inventory unavailable"}
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json"), (b"cache-control", b"no-store")],
        }
    )
    await send({"type": "http.response.body", "body": json.dumps(result).encode()})
