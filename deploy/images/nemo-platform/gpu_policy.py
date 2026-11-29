# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, independently testable policy for Platform Docker GPU leases."""

from __future__ import annotations

import json
import os
import subprocess


def physical_gpu_ids() -> list[int] | None:
    """Discover host device IDs, preserving holes in a container's GPU inventory.

    NVIDIA renumbers a restricted controller's devices. Its host-local UUID map
    binds visible devices back to physical Docker IDs; an unrestricted controller
    uses the driver inventory indices as before.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        if os.environ.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]") != "[]":
            raise RuntimeError("reserved GPU inventory is unavailable") from exc
        return None
    values = result.stdout.splitlines()
    if not values:
        if os.environ.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]") != "[]":
            raise RuntimeError("reserved GPU inventory is unavailable")
        return None
    mapping = json.loads(os.environ.get("GEONEMO_NEMO_GPU_DEVICE_MAP", "{}"))
    if not isinstance(mapping, dict) or any(
        not isinstance(uuid, str)
        or not uuid.startswith("GPU-")
        or type(index) is not int
        or index < 0
        for uuid, index in mapping.items()
    ):
        raise RuntimeError("invalid host-local physical device ID mapping")
    reserved = json.loads(os.environ.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]"))
    if (
        not isinstance(reserved, list)
        or any(not isinstance(uuid, str) or not uuid.startswith("GPU-") for uuid in reserved)
        or len(set(reserved)) != len(reserved)
    ):
        raise RuntimeError("invalid reserved GPU UUID list")
    ids, observed, excluded = [], set(), set()
    for value in values:
        fields = [item.strip() for item in value.split(",")]
        if len(fields) != 2 or not fields[0].isdigit() or not fields[1].startswith("GPU-"):
            raise RuntimeError("GPU discovery returned malformed physical device IDs")
        index, uuid = fields
        if mapping and uuid not in mapping:
            raise RuntimeError("GPU UUID differs from the host-local physical device ID mapping")
        observed.add(uuid)
        physical_id = mapping[uuid] if mapping else int(index)
        ids.append(physical_id)
        if uuid in reserved:
            excluded.add(physical_id)
    if mapping and observed != set(mapping):
        raise RuntimeError("reserved physical device ID is not visible to the controller")
    if len(ids) != len(set(ids)):
        raise RuntimeError("GPU discovery repeated a physical device ID")
    if not set(reserved) <= observed:
        raise RuntimeError("reserved GPU UUID is not visible to the controller")
    selected = os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip()
    if selected:
        allowed = json.loads(selected)
        if not isinstance(allowed, list):
            raise RuntimeError("GPU launch pool must be a UUID list")
        allowed_ids = set()
        for value in values:
            index, uuid = (item.strip() for item in value.split(","))
            if uuid in allowed:
                allowed_ids.add(mapping[uuid] if mapping else int(index))
        ids = list(set(ids) & allowed_ids)
    return sorted(set(ids) - excluded)


def _allocate_gpu(
    assignments: dict[int, str | None], workload_id: str, num_requested: int
) -> list[int]:
    """Atomically select or reuse exactly ``num_requested`` GPU assignments."""

    if num_requested <= 0:
        raise RuntimeError(f"Invalid GPU request: {num_requested}. Must be a positive integer.")
    assigned = sorted(
        gpu_id
        for gpu_id, assigned_workload in assignments.items()
        if assigned_workload == workload_id
        or (
            assigned_workload
            and assigned_workload.startswith("geonemo-shared-gpu:")
            and workload_id in json.loads(assigned_workload.removeprefix("geonemo-shared-gpu:"))
        )
    )
    if assigned:
        if len(assigned) != num_requested:
            raise RuntimeError(
                f"Workload {workload_id} already owns {len(assigned)} GPU(s), "
                f"but requested {num_requested}."
            )
        return assigned
    available = sorted(
        gpu_id for gpu_id, assigned_workload in assignments.items() if assigned_workload is None
    )
    if len(available) < num_requested:
        raise RuntimeError(
            f"Not enough GPUs available. Requested {num_requested}, "
            f"available {len(available)} out of {len(assignments)} total."
        )
    selected = available[:num_requested]
    for gpu_id in selected:
        assignments[gpu_id] = workload_id
    return selected


def allocate_gpu(assignments, workload_id, num_requested):
    """Serialize actual allocation with policy edits, including across processes."""
    if not os.environ.get("GEONEMO_GPU_POOL_UUIDS", "").strip():
        return _allocate_gpu(assignments, workload_id, num_requested)
    import uuid

    from gpu_control import process_identity, store, uuid_map

    state, mapping = store(), uuid_map()
    with state.transaction() as db:
        policy = state.policy_in(db)
        enabled = {row["uuid"] for row in policy["devices"] if row["selected"] and row["enabled"]}
        active = [
            dict(row) for row in db.execute("SELECT * FROM requests WHERE finished_at IS NULL")
        ]
        leases = [(row, json.loads(row["metadata"])) for row in active]
        busy = {
            row["uuid"]
            for row, meta in leases
            if meta.get("kind") == "allocation" and meta.get("workload_id") != workload_id
        }
        candidates = {
            index: owner
            for index, owner in assignments.items()
            if mapping.get(index) in enabled and mapping.get(index) not in busy
        }
        selected = _allocate_gpu(candidates, workload_id, num_requested)
        for index in selected:
            device = mapping[index]
            if not any(
                row["uuid"] == device and meta.get("workload_id") == workload_id
                for row, meta in leases
            ):
                state.admit_in(
                    db,
                    device,
                    "allocation:" + uuid.uuid4().hex,
                    {
                        "kind": "allocation",
                        "workload_id": workload_id,
                        "allocator_process": process_identity(),
                    },
                )
        # Publish the in-memory lease only after every durable admission succeeds.
    for index in selected:
        assignments[index] = candidates[index]
    return selected
