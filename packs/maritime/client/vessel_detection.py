# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed contracts and client for asynchronous vessel detection runs."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from geonemo.client._base import ServiceAreaClient
from geonemo.client._models import (
    CollectionRecordRef,
    WireModel,
    json_payload,
    path_identifier,
    utc_datetime,
)
from geonemo.packs.sentinel.client.sentinel import VesselSensor

VESSEL_DETECTION_CONTRACT_VERSION = "vessel-detection/v1"


class VesselRunStatus(StrEnum):
    QUEUED = "queued"
    VALIDATING = "validating"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VesselRunPhase(StrEnum):
    QUEUED = "queued"
    SOURCE_VALIDATION = "source_validation"
    PREPROCESSING = "preprocessing"
    INFERENCE = "inference"
    POSTPROCESSING = "postprocessing"
    PERSISTING = "persisting"
    COMPLETE = "complete"


class VesselDetectionStartRequest(WireModel):
    source: CollectionRecordRef


class VesselRunError(WireModel):
    code: str = Field(pattern=r"^[A-Z][A-Z0-9_]{1,63}$")
    message: str = Field(min_length=1, max_length=1024)
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class VesselDetectionRun(WireModel):
    schema_version: Literal["vessel-detection-run/v1"] = "vessel-detection-run/v1"
    id: str
    sensor: VesselSensor
    source: CollectionRecordRef
    status: VesselRunStatus
    phase: VesselRunPhase
    cancel_requested: bool = False
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result_available: bool = False
    error: VesselRunError | None = None

    @field_validator("created_at", "started_at", "completed_at")
    @classmethod
    def _utc_times(cls, value: datetime | None, info) -> datetime | None:
        return utc_datetime(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _consistent_terminal_state(self) -> VesselDetectionRun:
        terminal = self.status in {
            VesselRunStatus.SUCCEEDED,
            VesselRunStatus.FAILED,
            VesselRunStatus.CANCELLED,
        }
        if terminal != (self.completed_at is not None):
            raise ValueError("terminal status must match completed_at")
        if self.result_available != (self.status is VesselRunStatus.SUCCEEDED):
            raise ValueError("result_available must match succeeded status")
        if (self.error is not None) != (self.status is VesselRunStatus.FAILED):
            raise ValueError("error must be present only for failed runs")
        return self


class PointGeometry(WireModel):
    type: Literal["Point"] = "Point"
    coordinates: tuple[float, float]

    @field_validator("coordinates")
    @classmethod
    def _valid_wgs84(cls, value: tuple[float, float]) -> tuple[float, float]:
        longitude, latitude = value
        if not all(math.isfinite(item) for item in value):
            raise ValueError("coordinates must be finite")
        if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
            raise ValueError("coordinates must be valid WGS84 longitude and latitude")
        return value


class VesselCandidate(WireModel):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    classification: Literal["vessel_candidate"] = "vessel_candidate"
    geometry: PointGeometry
    confidence: float = Field(ge=0, le=1)
    score_type: str = Field(min_length=1, max_length=64)
    calibrated: Literal[False] = False
    objectness: float | None = Field(default=None, ge=0, le=1)
    vessel_probability: float | None = Field(default=None, ge=0, le=1)
    fishing_probability: float | None = Field(default=None, ge=0, le=1)
    estimated_length_m: float | None = Field(default=None, gt=0)


class VesselRuntimeProvenance(WireModel):
    service_version: str = Field(min_length=1, max_length=128)
    tool_version: str = Field(min_length=1, max_length=128)
    preprocessing_profile: str = Field(min_length=1, max_length=256)
    model: str = Field(min_length=1, max_length=256)
    model_revision: str = Field(min_length=1, max_length=256)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    worker_image: str = Field(min_length=1, max_length=512)


class VesselSourceProvenance(WireModel):
    collection: str
    record_id: str
    product_type: str = Field(min_length=1, max_length=128)
    canonical_product_name: str = Field(min_length=1, max_length=1024)
    inventory_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tree_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class VesselDetectionResult(WireModel):
    schema_version: Literal["vessel-detection-result/v1"] = "vessel-detection-result/v1"
    run_id: str
    sensor: VesselSensor
    source: VesselSourceProvenance
    detections: tuple[VesselCandidate, ...] = Field(max_length=50_000)
    total: int = Field(ge=0, le=50_000)
    next_cursor: str | None = Field(default=None, min_length=1, max_length=512)
    limitations: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    provenance: VesselRuntimeProvenance
    completed_at: datetime

    @field_validator("completed_at")
    @classmethod
    def _utc_completed_at(cls, value: datetime) -> datetime:
        result = utc_datetime(value, field_name="completed_at")
        assert result is not None
        return result

    @model_validator(mode="after")
    def _consistent_page(self) -> VesselDetectionResult:
        if len(self.detections) > self.total:
            raise ValueError("detection page cannot exceed total")
        return self


class VesselVisualReportResource(WireModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
    kind: str = Field(min_length=1, max_length=64)
    media_type: str = Field(min_length=1, max_length=128)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_size: int = Field(ge=0)
    resource_uri: str = Field(
        pattern=r"^vessel-report://[A-Za-z0-9][A-Za-z0-9._-]{0,127}/[A-Za-z0-9][A-Za-z0-9._-]{0,255}$"
    )


class VesselDetectionVisualReport(WireModel):
    schema_version: Literal["vessel-detection-visual-report-service/v1"] = (
        "vessel-detection-visual-report-service/v1"
    )
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    renderer_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    cached: bool
    manifest: dict[str, Any]
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    resources: tuple[VesselVisualReportResource, ...] = Field(max_length=16)


class VesselDetectionClient(ServiceAreaClient):
    """Start and observe one-record vessel detector runs."""

    def _start(
        self,
        sensor_path: str,
        source: CollectionRecordRef,
        *,
        idempotency_key: str,
    ) -> VesselDetectionRun:
        if not isinstance(idempotency_key, str) or not 1 <= len(idempotency_key) <= 256:
            raise ValueError("idempotency_key must contain 1-256 characters")
        result = self._transport.request_json(
            "POST",
            f"/v1/vessel-detection/{sensor_path}/runs",
            VesselDetectionRun,
            json=json_payload(VesselDetectionStartRequest(source=source)),
            headers={"Idempotency-Key": idempotency_key},
            operation=f"start {sensor_path} vessel detection",
            accepted_statuses=(202,),
        )
        assert isinstance(result, VesselDetectionRun)
        return result

    def start_sentinel1(
        self, source: CollectionRecordRef, *, idempotency_key: str
    ) -> VesselDetectionRun:
        return self._start("sentinel-1", source, idempotency_key=idempotency_key)

    def start_sentinel2(
        self, source: CollectionRecordRef, *, idempotency_key: str
    ) -> VesselDetectionRun:
        return self._start("sentinel-2", source, idempotency_key=idempotency_key)

    def get_status(self, run_id: str) -> VesselDetectionRun:
        result = self._transport.request_json(
            "GET",
            f"/v1/vessel-detection/runs/{_run_id(run_id)}",
            VesselDetectionRun,
            operation="get vessel detection status",
        )
        assert isinstance(result, VesselDetectionRun)
        return result

    def get_result(
        self, run_id: str, *, limit: int = 200, cursor: str | None = None
    ) -> VesselDetectionResult:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if cursor is not None and (not isinstance(cursor, str) or not 1 <= len(cursor) <= 512):
            raise ValueError("cursor must contain 1-512 characters")
        params: dict[str, int | str] = {"limit": limit}
        if cursor is not None:
            params["cursor"] = cursor
        result = self._transport.request_json(
            "GET",
            f"/v1/vessel-detection/runs/{_run_id(run_id)}/result",
            VesselDetectionResult,
            params=params,
            operation="get vessel detection result",
        )
        assert isinstance(result, VesselDetectionResult)
        return result

    def cancel(self, run_id: str) -> VesselDetectionRun:
        result = self._transport.request_json(
            "POST",
            f"/v1/vessel-detection/runs/{_run_id(run_id)}/cancel",
            VesselDetectionRun,
            operation="cancel vessel detection",
        )
        assert isinstance(result, VesselDetectionRun)
        return result

    def render_report(self, run_id: str) -> VesselDetectionVisualReport:
        result = self._transport.request_json(
            "POST",
            f"/v1/vessel-detection/runs/{_run_id(run_id)}/visual-report",
            VesselDetectionVisualReport,
            operation="render vessel detection visual report",
        )
        assert isinstance(result, VesselDetectionVisualReport)
        return result

    def get_report_artifact(self, run_id: str, artifact: str) -> bytes:
        safe_artifact = path_identifier(artifact, field_name="artifact")
        response = self._transport.request(
            "GET",
            f"/v1/vessel-detection/runs/{_run_id(run_id)}/visual-report/artifacts/{safe_artifact}",
            operation="get vessel detection visual report artifact",
        )
        return response.content


def _run_id(value: str) -> str:
    return path_identifier(value, field_name="run_id")


__all__ = [
    "CollectionRecordRef",
    "PointGeometry",
    "VESSEL_DETECTION_CONTRACT_VERSION",
    "VesselCandidate",
    "VesselDetectionClient",
    "VesselDetectionResult",
    "VesselDetectionRun",
    "VesselDetectionStartRequest",
    "VesselDetectionVisualReport",
    "VesselRunError",
    "VesselRunPhase",
    "VesselRunStatus",
    "VesselRuntimeProvenance",
    "VesselSensor",
    "VesselSourceProvenance",
    "VesselVisualReportResource",
]
