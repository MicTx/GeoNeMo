# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ship visualizations of saved GKB findings (maritime pack).

The maritime part mounts this router under the GKB's API prefix (``part.py``).
"""

from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException, Response

from geonemo.core.access.context import current_principal
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.durable_calls import record_call
from geonemo.knowledge.api.gkb import _require_enabled
from geonemo.packs.maritime.client.ship import GkbShipTileSource, GkbShipVisualization

router = APIRouter(prefix="/v1/gkb", tags=["gkb"])


def _ship_service(runtime):
    _require_enabled(runtime)
    if runtime.ship_visualizations is None:
        raise HTTPException(status_code=503, detail="saved finding visualization is unavailable")
    return runtime.ship_visualizations


def _ship_error(exc):
    from geonemo.packs.maritime.vessel_detection.visual_report import (
        VesselVisualReportNotFoundError,
    )

    if isinstance(exc, VesselVisualReportNotFoundError):
        return HTTPException(status_code=404, detail="artifact or verified resource not found")
    return HTTPException(
        status_code=503 if getattr(exc, "retryable", False) else 422,
        detail={
            "code": getattr(exc, "code", "INVALID_FINDING"),
            "message": "saved finding visualization is incomplete",
            "retryable": getattr(exc, "retryable", False),
        },
    )


@router.post(
    "/artifacts/{artifact_id}/ship-visualization",
    summary="Queue ship visualization",
    operation_id="queueGkbShipVisualization",
    response_model=GkbShipVisualization,
    status_code=202,
)
def queue_ship_visualization(
    artifact_id: str, runtime: RuntimeDep, response: Response
) -> GkbShipVisualization:
    """Requests the saved visualization for a GKB finding artifact. Returns 202 while it is being
    prepared and 200 once it is ready. Returns 422 when the saved finding is incomplete and 503 when
    the visualization is unavailable or the problem is retryable.
    """
    from geonemo.packs.maritime.vessel_detection.visual_report import (
        VesselVisualReportError,
        VesselVisualReportNotFoundError,
    )

    try:
        result = _ship_service(runtime).request(artifact_id)
        record_call(runtime, current_principal.get(), "visualization", artifact_id)
    except (ValueError, VesselVisualReportError, VesselVisualReportNotFoundError) as exc:
        raise _ship_error(exc) from exc
    response.status_code = 200 if result.status == "ready" else 202
    return result


@router.get(
    "/artifacts/{artifact_id}/ship-visualization",
    summary="Get ship visualization",
    operation_id="getGkbShipVisualization",
    response_model=GkbShipVisualization,
)
def get_ship_visualization(artifact_id: str, runtime: RuntimeDep) -> GkbShipVisualization:
    """Returns the status and resources of an artifact's saved visualization."""
    from geonemo.packs.maritime.vessel_detection.visual_report import (
        VesselVisualReportError,
        VesselVisualReportNotFoundError,
    )

    try:
        return _ship_service(runtime).status(artifact_id)
    except (ValueError, VesselVisualReportError, VesselVisualReportNotFoundError) as exc:
        raise _ship_error(exc) from exc


@router.get(
    "/artifacts/{artifact_id}/ship-visualization/tile-source",
    summary="Get ship visualization tile source",
    operation_id="getGkbShipVisualizationTileSource",
    response_model=GkbShipTileSource,
)
def get_ship_tile_source(artifact_id: str, runtime: RuntimeDep) -> GkbShipTileSource:
    """Returns the tile source details a map viewer needs for an artifact's saved visualization."""
    from geonemo.packs.maritime.vessel_detection.visual_report import (
        VesselVisualReportError,
        VesselVisualReportNotFoundError,
    )

    try:
        return _ship_service(runtime).tile_source(artifact_id)
    except (ValueError, VesselVisualReportError, VesselVisualReportNotFoundError) as exc:
        raise _ship_error(exc) from exc


@router.get(
    "/artifacts/{artifact_id}/ship-visualization/tiles/{revision}/{z}/{x}/{y}",
    summary="Get ship visualization tile",
    operation_id="getGkbShipVisualizationTile",
    response_class=Response,
    responses={
        200: {
            "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}},
            "headers": {"X-GeoNemo-Artifact-SHA256": {"schema": {"type": "string"}}},
        }
    },
)
def get_ship_tile(
    artifact_id: str,
    revision: str,
    z: int,
    x: int,
    y: int,
    runtime: RuntimeDep,
    if_none_match: str | None = Header(default=None),
) -> Response:
    """Returns one PNG tile of the saved visualization for a revision. Tiles are immutable and
    cacheable, carry their checksum in `X-GeoNemo-Artifact-SHA256`, and support `If-None-Match`.
    """
    from geonemo.packs.maritime.vessel_detection.visual_report import (
        VesselVisualReportError,
        VesselVisualReportNotFoundError,
    )

    try:
        content, checksum = _ship_service(runtime).read_tile(artifact_id, revision, z, x, y)
    except (ValueError, VesselVisualReportError, VesselVisualReportNotFoundError) as exc:
        raise _ship_error(exc) from exc
    headers = {
        "X-GeoNemo-Artifact-SHA256": checksum,
        "ETag": f'"{checksum}"',
        "Cache-Control": "private, max-age=86400, immutable",
        "Vary": "Cookie, Authorization",
        "X-Content-Type-Options": "nosniff",
    }
    if if_none_match == headers["ETag"]:
        return Response(status_code=304, headers=headers)
    return Response(content, media_type="image/png", headers=headers)


@router.get(
    "/artifacts/{artifact_id}/ship-visualization/artifacts/{name}",
    operation_id="getGkbShipVisualizationResource",
    response_class=Response,
    responses={
        200: {
            "description": "Checksum-verified allowlisted report resource",
            "content": {
                media: {"schema": {"type": "string", "format": "binary"}}
                for media in ("text/html", "text/markdown", "application/json", "image/png")
            },
            "headers": {
                "X-GeoNemo-Artifact-SHA256": {"schema": {"type": "string"}},
                "Content-Security-Policy": {"schema": {"type": "string"}},
            },
        }
    },
    summary="Get ship visualization resource",
)
def get_ship_resource(artifact_id: str, name: str, runtime: RuntimeDep) -> Response:
    """Returns one allowlisted report resource (HTML, Markdown, JSON or PNG) after verifying its
    checksum. Returns 404 when the artifact or resource is not found.
    """
    from geonemo.packs.maritime.vessel_detection.visual_report import (
        VesselVisualReportError,
        VesselVisualReportNotFoundError,
    )

    try:
        content, media_type, checksum = _ship_service(runtime).read_resource(artifact_id, name)
    except (ValueError, VesselVisualReportError, VesselVisualReportNotFoundError) as exc:
        raise _ship_error(exc) from exc
    return Response(
        content,
        media_type=media_type,
        headers={
            "X-GeoNemo-Artifact-SHA256": checksum,
            "ETag": f'"{checksum}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'none'"
            ),
        },
    )
