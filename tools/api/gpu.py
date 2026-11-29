# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned GPU observation and nondestructive production admission controls."""

from fastapi import APIRouter, HTTPException, Request

from geonemo.client.gpu import GpuPolicyReceipt, GpuPolicyUpdate, GpuStatus
from geonemo.core.api.deps import RuntimeDep

from ..gpu_admission import GpuPolicyConflict, GpuUnavailable

router = APIRouter(prefix="/v1/status/gpus", tags=["status"])


def _client(runtime):
    client = getattr(runtime, "gpu_control", None)
    if client is None:
        raise HTTPException(503, "GPU admission controls are not configured")
    return client


@router.get("", response_model=GpuStatus, operation_id="getGpuStatus", summary="Get GPU status")
def gpu_status(request: Request, runtime: RuntimeDep):
    """Returns each GPU's state, scheduling policy and queued or running requests, with the
    originating run where known, and whether the caller may manage GPUs. Fails with 503 when GPU
    control is unavailable.
    """
    try:
        result = _client(runtime).snapshot()
        origins = {}
        access = getattr(runtime, "access", None)
        if access is not None:
            requests = [*result.get("history", [])]
            requests.extend(r for gpu in result["gpus"] for r in gpu.get("requests", []))
            for activity in requests:
                metadata = activity.get("metadata", {})
                identifier = metadata.get("run_id")
                if not identifier:
                    continue
                if identifier not in origins:
                    origins[identifier] = access.store.get("gpu_run_origin", identifier) or {}
                activity["metadata"] = {**metadata, **origins[identifier]}
        return {**result, "can_manage": "gpu:manage" in request.state.principal.scopes}
    except GpuUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@router.patch(
    "/{uuid}",
    response_model=GpuPolicyReceipt,
    operation_id="setGpuEnabled",
    summary="Enable or disable a GPU",
)
def set_gpu_enabled(uuid: str, body: GpuPolicyUpdate, request: Request, runtime: RuntimeDep):
    """Turns scheduling on one GPU on or off. `revision` guards against concurrent changes (409 when
    stale). Requires `gpu:manage`; workload credentials are refused with 403, and GPU control being
    unavailable gives 503.
    """
    principal = request.state.principal
    principal.require("gpu:manage")
    if principal.deployment_id:
        raise HTTPException(403, "workload credentials cannot control GPU policy")
    try:
        return _client(runtime).set_enabled(uuid, body.enabled, body.revision, principal.user_id)
    except GpuPolicyConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except GpuUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
