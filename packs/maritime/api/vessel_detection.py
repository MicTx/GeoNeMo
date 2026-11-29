# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted-network REST API for one-record vessel detector runs."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Path, Query, Request, Response, status

from geonemo.client import validate_project_id
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.durable_calls import record_call
from geonemo.core.orchestration import workload_for
from geonemo.packs.maritime.client.vessel_detection import (
    VesselDetectionResult,
    VesselDetectionRun,
    VesselDetectionStartRequest,
    VesselDetectionVisualReport,
    VesselSensor,
)
from geonemo.packs.maritime.vessel_detection.store import (
    VesselDetectionConflictError,
    VesselDetectionNotFoundError,
    VesselDetectionResultNotReadyError,
)
from geonemo.packs.maritime.vessel_detection.visual_report import (
    VesselVisualReportConflictError,
    VesselVisualReportError,
    VesselVisualReportNotFoundError,
)

router = APIRouter(prefix="/v1/vessel-detection", tags=["vessel-detection"])
_RUN_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
_ARTIFACT_PATTERN = (
    r"^(?:overview\.png|candidate-sheet-[0-9]{3}\.png|report\.md|report\.html|manifest\.json)$"
)


def _project_id(request: Request) -> str:
    value = getattr(request.state, "project_id", None)
    if value is None:
        value = request.headers.get("X-GeoNemo-Project-ID", "default")
    return validate_project_id(str(value))


def _store(runtime: RuntimeDep):
    if runtime.vessel_detection_store is None:
        raise HTTPException(status_code=503, detail="vessel detection is unavailable")
    return runtime.vessel_detection_store


def _start(
    sensor: VesselSensor,
    body: VesselDetectionStartRequest,
    idempotency_key: str,
    request: Request,
    runtime: RuntimeDep,
) -> VesselDetectionRun:
    if not runtime.settings.vessel_sensor_enabled(sensor.value):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "SENSOR_DISABLED",
                "message": f"{sensor.value} vessel detection is unavailable",
                "retryable": True,
            },
        )
    key = idempotency_key.strip()
    if not key or len(key) > 256 or any(ord(character) < 32 for character in key):
        raise HTTPException(status_code=422, detail="Idempotency-Key is invalid")
    principal = getattr(request.state, "principal", None)
    # The orchestration's admission of a workload's request names its agent instance
    # (decision P214).
    workload = workload_for(principal)
    instance = workload.instance if workload is not None else None
    if instance is not None and instance.durable:
        import hashlib
        import json
        from dataclasses import asdict

        from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD
        from geonemo.knowledge.manifest_media import _validated_manifest
        from geonemo.packs.maritime.vessel_detection.runtime_profiles import S1, S2

        catalog = runtime.catalog_for_collection(body.source.collection)
        records = catalog.get_records([body.source.record_id])
        if len(records) != 1:
            raise HTTPException(404, "exact scoped source is unavailable")
        manifest = _validated_manifest(records[0].payload.get(MEDIA_ASSETS_FIELD))
        profile = asdict(S1 if sensor == VesselSensor.SENTINEL_1 else S2)
        key = (
            "agent-detection:"
            + hashlib.sha256(
                json.dumps(
                    [
                        instance.project_id,
                        body.source.collection,
                        body.source.record_id,
                        manifest.inventory_sha256,
                        manifest.tree_sha256,
                        profile,
                        runtime.settings.vessel_s1_worker_image
                        if sensor == VesselSensor.SENTINEL_1
                        else runtime.settings.vessel_s2_worker_image,
                    ],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
        )
    store = _store(runtime)
    try:
        run = store.create_run(
            project_id=_project_id(request),
            sensor=sensor,
            source=body.source,
            idempotency_key=key,
        )
        if getattr(runtime, "gpu_control", None) is not None:
            access = getattr(runtime, "access", None)
            origin = {"project_id": _project_id(request)}
            if instance is not None and access:
                origin["agent_id"] = instance.id
            if access:
                access.store.put("gpu_run_origin", run.id, origin)
        controller = runtime.vessel_detection_controller
        if controller is not None:
            controller.submit(run.id, project_id=_project_id(request))
        record_call(runtime, getattr(request.state, "principal", None), "detection", run.id)
        return run
    except VesselDetectionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/sentinel-1/runs",
    operation_id="startSentinel1VesselDetection",
    response_model=VesselDetectionRun,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start Sentinel-1 vessel detection",
)
def start_sentinel1(
    body: VesselDetectionStartRequest,
    request: Request,
    runtime: RuntimeDep,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=256)],
) -> VesselDetectionRun:
    """Starts a Sentinel-1 vessel-detection run on one catalog record and returns 202 with the run.
    The `Idempotency-Key` header is required; repeating it returns the same run, and reusing it for
    a different request returns 409. Returns 503 when the sensor is disabled.
    """
    return _start(VesselSensor.SENTINEL_1, body, idempotency_key, request, runtime)


@router.post(
    "/sentinel-2/runs",
    operation_id="startSentinel2VesselDetection",
    response_model=VesselDetectionRun,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start Sentinel-2 vessel detection",
)
def start_sentinel2(
    body: VesselDetectionStartRequest,
    request: Request,
    runtime: RuntimeDep,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=256)],
) -> VesselDetectionRun:
    """Starts a Sentinel-2 vessel-detection run on one catalog record and returns 202 with the run.
    The `Idempotency-Key` header is required; repeating it returns the same run, and reusing it for
    a different request returns 409. Returns 503 when the sensor is disabled.
    """
    return _start(VesselSensor.SENTINEL_2, body, idempotency_key, request, runtime)


@router.get(
    "/runs/{run_id}",
    operation_id="getVesselDetectionStatus",
    response_model=VesselDetectionRun,
    summary="Get vessel detection run",
)
def get_status(
    request: Request,
    runtime: RuntimeDep,
    run_id: str = Path(pattern=_RUN_ID_PATTERN),
) -> VesselDetectionRun:
    """Returns a run's current state. Returns 404 for an unknown run."""
    try:
        return _store(runtime).get_run(run_id, project_id=_project_id(request))
    except VesselDetectionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/runs/{run_id}/result",
    operation_id="getVesselDetectionResult",
    response_model=VesselDetectionResult,
    summary="Get vessel detection result",
)
def get_result(
    request: Request,
    runtime: RuntimeDep,
    run_id: str = Path(pattern=_RUN_ID_PATTERN),
    limit: int = Query(default=200, ge=1, le=1000),
    cursor: str | None = Query(default=None, min_length=1, max_length=512),
) -> VesselDetectionResult:
    """Returns a finished run's detections, paged by `limit` (at most 1000) and `cursor`. Returns
    409 while the result is not ready.
    """
    try:
        return _store(runtime).get_result(
            run_id,
            project_id=_project_id(request),
            limit=limit,
            cursor=cursor,
        )
    except VesselDetectionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VesselDetectionResultNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/runs/{run_id}/cancel",
    operation_id="cancelVesselDetection",
    response_model=VesselDetectionRun,
    summary="Cancel vessel detection run",
)
def cancel(
    request: Request,
    runtime: RuntimeDep,
    run_id: str = Path(pattern=_RUN_ID_PATTERN),
) -> VesselDetectionRun:
    """Requests cancellation of a run and returns it. Returns 404 for an unknown run."""
    try:
        return _store(runtime).cancel_run(run_id, project_id=_project_id(request))
    except VesselDetectionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _visual_reports(runtime: RuntimeDep):
    if runtime.vessel_visual_reports is None:
        raise HTTPException(status_code=503, detail="vessel visual reports are unavailable")
    return runtime.vessel_visual_reports


@router.post(
    "/runs/{run_id}/visual-report",
    operation_id="renderVesselDetectionVisualReport",
    response_model=VesselDetectionVisualReport,
    summary="Render vessel detection report",
)
def render_visual_report(
    request: Request,
    runtime: RuntimeDep,
    run_id: str = Path(pattern=_RUN_ID_PATTERN),
) -> VesselDetectionVisualReport:
    """Renders the visual report for a finished run and returns its list of artifacts. Returns 409
    when the run cannot be reported yet, with a `retryable` flag, and 503 when reports are
    unavailable.
    """
    try:
        report = _visual_reports(runtime).render(run_id, project_id=_project_id(request))
        record_call(
            runtime,
            getattr(request.state, "principal", None),
            "report",
            run_id,
            receipt=report.model_dump(mode="json"),
        )
        return report
    except VesselDetectionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VesselVisualReportConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.message, "retryable": exc.retryable},
        ) from exc
    except VesselVisualReportError as exc:
        raise HTTPException(
            status_code=503 if exc.retryable else 422,
            detail={"code": exc.code, "message": exc.message, "retryable": exc.retryable},
        ) from exc


@router.get(
    "/runs/{run_id}/visual-report/artifacts/{artifact}",
    operation_id="getVesselDetectionVisualReportArtifact",
    response_class=Response,
    summary="Get vessel detection report file",
)
def get_visual_report_artifact(
    request: Request,
    runtime: RuntimeDep,
    run_id: str = Path(pattern=_RUN_ID_PATTERN),
    artifact: str = Path(pattern=_ARTIFACT_PATTERN),
) -> Response:
    """Returns one file of a run's visual report inline. Returns 404 when it does not exist, and 422
    or 503 when the report is invalid or retryably unavailable.
    """
    try:
        payload, media_type = _visual_reports(runtime).read_artifact(
            run_id, artifact, project_id=_project_id(request)
        )
    except VesselVisualReportNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VesselVisualReportError as exc:
        raise HTTPException(
            status_code=503 if exc.retryable else 422,
            detail={"code": exc.code, "message": exc.message, "retryable": exc.retryable},
        ) from exc
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'inline; filename="{artifact}"'},
    )


__all__ = ["router"]
