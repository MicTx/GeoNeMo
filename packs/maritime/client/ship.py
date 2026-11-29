# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable Ship v4 contracts and integrity checks; no executable Skills imports."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from typing import Any, Literal
from urllib.parse import quote

from pydantic import Field, model_validator

from geonemo.client._base import ServiceAreaClient
from geonemo.client._models import WireModel
from geonemo.client.artifacts import validate_artifact_id
from geonemo.client.errors import ServicesProtocolError

from .vessel_detection import (
    PointGeometry,
    VesselCandidate,
    VesselRuntimeProvenance,
    VesselSourceProvenance,
    VesselVisualReportResource,
)

DETECTION = "geonemo.ship-detection/v4"
OBSERVATION = "geonemo.ship-observation/v4"
SHIP_NAMESPACES = frozenset({DETECTION, OBSERVATION})


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


class ShipPoint(PointGeometry):
    type: Literal["Point"]


class ShipCandidate(VesselCandidate):
    classification: Literal["vessel_candidate"]
    calibrated: Literal[False]
    confidence: float = Field(ge=0, le=1, strict=True)
    geometry: ShipPoint


class ShipDetection(WireModel):
    service_result_schema: Literal["vessel-detection-result/v1"]
    run_id: str = Field(min_length=1, max_length=128)
    sensor: Literal["sentinel-1", "sentinel-2"]
    source: VesselSourceProvenance
    detections: list[ShipCandidate] = Field(max_length=50_000)
    total: int = Field(ge=0, le=50_000, strict=True)
    limitations: list[str] = Field(max_length=128)
    provenance: VesselRuntimeProvenance
    completed_at: str
    analysis_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_digests: list[str] = Field(min_length=1, max_length=50_000)

    @model_validator(mode="before")
    @classmethod
    def _integrity(cls, value: Any) -> Any:
        if isinstance(value, dict):
            validate_integrity(value)
        return value


class ShipObservation(WireModel):
    campaign_id: str = Field(min_length=1, max_length=256)
    work_key: str = Field(min_length=1, max_length=256)
    region_id: str = Field(min_length=1, max_length=256)
    run_id: str = Field(min_length=1, max_length=128)
    sensor: Literal["sentinel-1", "sentinel-2"]
    source: VesselSourceProvenance
    result_status: Literal["succeeded"]
    count: int = Field(ge=0, le=50_000, strict=True)
    count_semantics: Literal["retained_candidates"]
    detections: list[ShipCandidate] = Field(max_length=50_000)
    limitations: list[str] = Field(max_length=128)
    provenance: VesselRuntimeProvenance
    completed_at: str
    analysis_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_digests: list[str] = Field(min_length=1, max_length=50_000)
    acquired_at: str | None = None
    source_geometry: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _integrity(cls, value: Any) -> Any:
        if isinstance(value, dict):
            validate_integrity(value, observation=True)
            if "acquired_at" in value:
                _timestamp(value["acquired_at"])
            if "source_geometry" in value:
                from geonemo.client.artifacts import _validate_geometry

                _validate_geometry(value["source_geometry"])
                if value["source_geometry"]["type"] not in {"Polygon", "MultiPolygon"}:
                    raise ValueError("source_geometry must be an area")
        return value


def _timestamp(value: Any) -> None:
    if not isinstance(value, str):
        raise ValueError("Ship timestamps must be RFC3339 strings")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Ship timestamps require a timezone")


def validate_integrity(value: dict[str, Any], *, observation: bool = False) -> None:
    import re

    total = value.get("count" if observation else "total")
    candidates = value.get("detections")
    if not isinstance(candidates, list) or len(candidates) != total:
        raise ValueError("Ship candidate total mismatch")
    for item in candidates:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("Ship candidates require stable string IDs")
        point = item.get("geometry", {})
        coordinates = point.get("coordinates") if isinstance(point, dict) else None
        if (
            not isinstance(coordinates, list)
            or len(coordinates) != 2
            or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in coordinates)
        ):
            raise ValueError("Ship candidates require WGS84 numeric coordinates")
    ids = [item["id"] for item in candidates]
    if len(ids) != len(candidates) or len(set(ids)) != len(ids):
        raise ValueError("Ship candidate IDs must be unique")
    _timestamp(value.get("completed_at"))
    pages = value.get("page_digests")
    if (
        not isinstance(pages, list)
        or not pages
        or any(not isinstance(p, str) or not re.fullmatch(r"[0-9a-f]{64}", p) for p in pages)
    ):
        raise ValueError("Ship original page digests are required")
    keys = ("run_id", "sensor", "source", "detections", "limitations", "provenance", "completed_at")
    if not all(key in value for key in keys):
        raise ValueError("Ship provenance is incomplete")
    aggregate = {key: value[key] for key in keys}
    aggregate.update(
        schema_version="vessel-detection-result/v1"
        if observation
        else value.get("service_result_schema"),
        total=total,
    )
    if digest(aggregate) != value.get("analysis_digest"):
        raise ValueError("Ship analysis digest mismatch")


def validate_ship_extensions(extensions: dict[str, Any]) -> None:
    for name, model in ((DETECTION, ShipDetection), (OBSERVATION, ShipObservation)):
        if name in extensions:
            model.model_validate(extensions[name])
    if DETECTION in extensions and OBSERVATION in extensions:
        detection, observation = extensions[DETECTION], extensions[OBSERVATION]
        for key in (
            "run_id",
            "sensor",
            "source",
            "detections",
            "limitations",
            "provenance",
            "completed_at",
            "analysis_digest",
            "page_digests",
        ):
            if detection[key] != observation[key]:
                raise ValueError(f"Ship extensions disagree on {key}")
        if detection["total"] != observation["count"]:
            raise ValueError("Ship extensions disagree on count")


# Ship visualizations of saved GKB findings. The maritime part serves these routes under the
# GKB's API prefix (/v1/gkb/artifacts/{artifact_id}/ship-visualization).


class ShipVisualizationError(WireModel):
    code: str
    message: str
    retryable: bool = False


class GkbShipTileSource(WireModel):
    artifact_id: str
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    renderer_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    tile_size: Literal[256] = 256
    max_level: int = Field(ge=0, le=30)
    revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    tile_endpoint: str
    candidate_pixels: dict[str, tuple[float, float] | None]

    @model_validator(mode="after")
    def _bounded_pixels(self):
        if self.max_level != max(0, math.ceil(math.log2(max(self.width, self.height) / 256))):
            raise ValueError("tile levels do not match image dimensions")
        for point in self.candidate_pixels.values():
            if point is not None and (
                not all(math.isfinite(value) for value in point)
                or not (0 <= point[0] < self.width and 0 <= point[1] < self.height)
            ):
                raise ValueError("candidate pixel lies outside image bounds")
        return self


class GkbShipVisualizationResource(VesselVisualReportResource):
    resource_uri: str = Field(
        pattern=r"^/v1/gkb/artifacts/[A-Za-z0-9][A-Za-z0-9._-]{0,127}/ship-visualization/artifacts/[A-Za-z0-9][A-Za-z0-9._-]{0,255}$"
    )


class GkbShipVisualization(WireModel):
    artifact_id: str
    content_hash: str
    renderer_revision: str
    status: Literal["queued", "running", "ready", "failed"]
    visualization_complete: bool = False
    cached: bool = False
    error: ShipVisualizationError | None = None
    resources: tuple[GkbShipVisualizationResource, ...] = ()
    manifest: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _consistent(self):
        if self.status == "ready" and (
            not self.visualization_complete or not self.resources or self.manifest is None
        ):
            raise ValueError("ready visualization requires verified resources and manifest")
        if self.status != "ready" and self.visualization_complete:
            raise ValueError("pending or failed visualization is incomplete")
        return self


class ShipVisualizationCalls:
    """The Ship visualization calls; an area client on the toolkit transport mixes them in."""

    _transport: Any

    def ship_visualization(self, artifact_id: str, *, queue: bool = False) -> GkbShipVisualization:
        artifact_id = validate_artifact_id(artifact_id)
        result = self._transport.request_json(
            "POST" if queue else "GET",
            f"/v1/gkb/artifacts/{quote(artifact_id, safe='')}/ship-visualization",
            GkbShipVisualization,
            operation="GKB Ship visualization",
        )
        assert isinstance(result, GkbShipVisualization)
        return result

    def ship_tile_source(self, artifact_id: str) -> GkbShipTileSource:
        artifact_id = validate_artifact_id(artifact_id)
        result = self._transport.request_json(
            "GET",
            f"/v1/gkb/artifacts/{quote(artifact_id, safe='')}/ship-visualization/tile-source",
            GkbShipTileSource,
            operation="GKB Ship image tile source",
        )
        assert isinstance(result, GkbShipTileSource)
        return result

    def get_ship_visualization_resource(self, artifact_id: str, name: str) -> bytes:
        artifact_id = validate_artifact_id(artifact_id)
        if not name or "/" in name or name in {".", ".."}:
            raise ValueError("invalid visualization resource name")
        response = self._transport.request(
            "GET",
            (
                f"/v1/gkb/artifacts/{quote(artifact_id, safe='')}/ship-visualization/artifacts/"
                f"{quote(name, safe='')}"
            ),
            operation="GKB Ship visualization resource",
        )
        import hashlib

        expected = response.headers.get("x-geonemo-artifact-sha256")
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ServicesProtocolError(
                "visualization resource checksum mismatch",
                operation="GKB Ship visualization resource",
            )
        return response.content


class ShipVisualizationClient(ShipVisualizationCalls, ServiceAreaClient):
    """The maritime area client for Ship visualizations of saved GKB findings."""


# The GKB's client-side metadata check gives these namespaces a larger, validated budget
# (entry point ``geonemo.client.gkb_extensions``).
GKB_EXTENSIONS = ("Ship extensions", SHIP_NAMESPACES, validate_ship_extensions)
