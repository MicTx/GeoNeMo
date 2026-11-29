# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, read-only media derived from authoritative catalog records."""

from __future__ import annotations

import math

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi import Path as ApiPath
from fastapi.responses import Response

from geonemo.client.media import (
    MEDIA_CONTRACT_VERSION,
    MediaHistogram,
    MediaInspection,
    MediaPixel,
)
from geonemo.core.api.deps import RuntimeDep

from .. import media_service
from ..media_georeferencing import (
    georeferenced_window_geotiff,
)
from ..media_inspection import (
    native_histogram,
    pixel_value,
    render_preview,
    render_tile,
)
from ..media_service import (
    SOURCE_MEDIA_TYPES,
    bounded_response,
    describe_media,
    media_headers,
    requires_windowed,
)

router = APIRouter(prefix="/v1/media/records", tags=["media"])
_COLLECTION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_STRETCH_PATTERN = r"^(percentile|minmax|none)$"
_BINARY_PROVENANCE_HEADERS = {
    "X-GeoNemo-Media-Role": {
        "description": "Relationship between the selected bytes and the catalog record.",
        "schema": {"type": "string", "enum": ["source", "companion", "manifest"]},
    },
    "X-GeoNemo-Media-Asset": {
        "description": "Exact catalog media asset selected for this response.",
        "schema": {"type": "string", "maxLength": 256},
    },
}
_DOWNLOAD_HEADERS = {
    **_BINARY_PROVENANCE_HEADERS,
    "X-GeoNemo-Asset-SHA256": {
        "description": "SHA-256 recorded for the selected immutable product member.",
        "schema": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    },
    # A part adds the next two (PartRegistry.add_media_headers). The operation's contract
    # documented them before parts existed, so they stay until it is versioned (rule R7).
    "X-GeoNemo-SAFE-Inventory-SHA256": {
        "description": "Provider inventory identity for the selected SAFE revision.",
        "schema": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    },
    "X-GeoNemo-SAFE-Relative-Path": {
        "description": "Portable path of the selected member beneath the SAFE root.",
        "schema": {"type": "string", "maxLength": 4096},
    },
    "ETag": {
        "description": "Strong entity tag derived from the selected member SHA-256.",
        "schema": {"type": "string", "maxLength": 66},
    },
    "Content-Disposition": {
        "description": "Safe attachment filename for the selected catalog media asset.",
        "schema": {"type": "string", "maxLength": 512},
    },
    "Content-Range": {
        "description": "Selected byte range and complete asset size for partial responses.",
        "schema": {"type": "string", "maxLength": 128},
    },
}
_GEOREFERENCED_HEADERS = {
    **_BINARY_PROVENANCE_HEADERS,
    "X-GeoNemo-Media-Georeferencing": {
        "description": "Authoritative transformation used to produce the WGS84 GeoTIFF.",
        "schema": {
            "type": "string",
            "enum": ["affine_crs", "embedded_gcps", "safe_annotation_gcps"],
        },
    },
}
_MEDIA_CONTRACT_OPENAPI = {
    "x-geonemo-media-contract-version": MEDIA_CONTRACT_VERSION,
}


def _binary_response(
    *media_types: str,
    headers: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "description": "Bounded catalog-owned media bytes.",
        "headers": headers or _BINARY_PROVENANCE_HEADERS,
        "content": {
            media_type: {"schema": {"type": "string", "format": "binary"}}
            for media_type in media_types
        },
    }


@router.get(
    "/{collection}/{record_id}/inspect",
    summary="Inspect record media",
    operation_id="inspectCatalogMedia",
    response_model=MediaInspection,
    openapi_extra=_MEDIA_CONTRACT_OPENAPI,
)
def inspect_media(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    asset: str | None = Query(default=None, min_length=1, max_length=256),
) -> MediaInspection:
    """Describes a catalog record's image: dimensions, bands and georeferencing support. `asset`
    selects one asset of the record.
    """
    return media_service.inspect_media(runtime, collection, record_id, asset=asset)


@router.get(
    "/{collection}/{record_id}/preview",
    summary="Preview record media",
    operation_id="previewCatalogMedia",
    response_class=Response,
    responses={200: _binary_response("image/jpeg")},
    openapi_extra=_MEDIA_CONTRACT_OPENAPI,
)
def preview_media(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    max_width: int = Query(default=1024, ge=32, le=2048),
    max_height: int = Query(default=1024, ge=32, le=2048),
    bands: str | None = Query(default=None, max_length=32),
    stretch: str = Query(default="percentile", pattern=_STRETCH_PATTERN),
    asset: str | None = Query(default=None, min_length=1, max_length=256),
) -> Response:
    """Renders a JPEG preview of a record's image, scaled within `max_width` and `max_height` (32 to
    2048), with optional `bands` and `stretch`.
    """
    selected, _description_value, _georeferencing = describe_media(
        runtime,
        collection,
        record_id,
        allow_preview_companion=True,
        asset_id=asset,
        operation="preview",
    )
    try:
        body = render_preview(
            selected.path,
            max_width=max_width,
            max_height=max_height,
            bands=bands,
            stretch=stretch,
            require_windowed=requires_windowed(selected),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - untrusted media libraries raise varied errors
        raise HTTPException(status_code=415, detail="cannot render media preview") from exc
    return bounded_response(
        runtime,
        body,
        "image/jpeg",
        headers=media_headers(runtime, selected),
    )


@router.get(
    "/{collection}/{record_id}/tiles/{z}/{x}/{y}",
    summary="Get record media tile",
    operation_id="tileCatalogMedia",
    response_class=Response,
    responses={200: _binary_response("image/png")},
    openapi_extra=_MEDIA_CONTRACT_OPENAPI,
)
def tile_media(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    z: int = ApiPath(ge=0, le=24),
    x: int = ApiPath(ge=0),
    y: int = ApiPath(ge=0),
    bands: str | None = Query(default=None, max_length=32),
    stretch: str = Query(default="percentile", pattern=_STRETCH_PATTERN),
    asset: str | None = Query(default=None, min_length=1, max_length=256),
) -> Response:
    """Renders one PNG map tile at zoom `z`, column `x` and row `y`. Returns 404 when the zoom is
    beyond the image's levels.
    """
    selected, description, _georeferencing = describe_media(
        runtime, collection, record_id, asset_id=asset
    )
    max_level = max(
        0,
        math.ceil(math.log2(max(int(description["width"]), int(description["height"])) / 256)),
    )
    if z > max_level:
        raise HTTPException(status_code=404, detail="media tile is outside image bounds")
    try:
        body = render_tile(
            selected.path,
            level=z,
            tile_x=x,
            tile_y=y,
            bands=bands,
            stretch=stretch,
            require_windowed=requires_windowed(selected),
        )
    except ValueError as exc:
        detail = str(exc)
        status = 404 if "outside" in detail else 422
        raise HTTPException(status_code=status, detail=detail) from exc
    except Exception as exc:  # noqa: BLE001 - untrusted media libraries raise varied errors
        raise HTTPException(status_code=415, detail="cannot render media tile") from exc
    return bounded_response(
        runtime,
        body,
        "image/png",
        headers={
            "Cache-Control": "public, max-age=86400, stale-while-revalidate=604800",
            **media_headers(runtime, selected),
        },
    )


@router.get(
    "/{collection}/{record_id}/pixel",
    operation_id="getCatalogMediaPixel",
    response_model=MediaPixel,
    openapi_extra=_MEDIA_CONTRACT_OPENAPI,
    summary="Get media pixel",
)
def media_pixel(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    x: int = Query(ge=0),
    y: int = Query(ge=0),
    asset: str | None = Query(default=None, min_length=1, max_length=256),
) -> MediaPixel:
    """Returns the pixel value at image coordinates `x` and `y`. Returns 422 when the record needs
    georeferencing that is unsupported.
    """
    selected, _description_value, georeferencing = describe_media(
        runtime, collection, record_id, asset_id=asset
    )
    if selected.georeferencing_required and not georeferencing.supported:
        raise HTTPException(
            status_code=422,
            detail=georeferencing.reason or "media pixel georeferencing is unsupported",
        )
    try:
        result = pixel_value(
            selected.path,
            x,
            y,
            require_windowed=requires_windowed(selected),
            georeferencing=georeferencing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - untrusted media libraries raise varied errors
        raise HTTPException(status_code=415, detail="cannot read media pixel") from exc
    return MediaPixel.model_validate({**result, "value": result["values"]})


@router.get(
    "/{collection}/{record_id}/georeferenced-window",
    operation_id="getCatalogMediaGeoreferencedWindow",
    response_class=Response,
    responses={
        200: _binary_response("image/tiff", headers=_GEOREFERENCED_HEADERS),
    },
    openapi_extra=_MEDIA_CONTRACT_OPENAPI,
    summary="Get georeferenced window",
)
def georeferenced_window(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    x: int = Query(ge=0),
    y: int = Query(ge=0),
    width: int = Query(ge=1, le=4096),
    height: int = Query(ge=1, le=4096),
    output_width: int = Query(ge=1, le=4096),
    output_height: int = Query(ge=1, le=4096),
    bands: str | None = Query(default=None, max_length=32),
    asset: str | None = Query(default=None, min_length=1, max_length=256),
) -> Response:
    """Returns a GeoTIFF of an image window (`x`, `y`, `width`, `height`, each up to 4096) resampled
    to the requested output size. Returns 422 when the media cannot be georeferenced.
    """
    selected, _description_value, georeferencing = describe_media(
        runtime,
        collection,
        record_id,
        asset_id=asset,
    )
    if not georeferencing.supported:
        raise HTTPException(
            status_code=422,
            detail=georeferencing.reason or "media georeferencing is unsupported",
        )
    try:
        selected_bands = (
            tuple(int(value.strip()) for value in bands.split(",") if value.strip())
            if bands
            else None
        )
        body = georeferenced_window_geotiff(
            selected.path,
            georeferencing,
            col_off=x,
            row_off=y,
            width=width,
            height=height,
            output_width=output_width,
            output_height=output_height,
            bands=selected_bands,
            max_source_pixels=min(runtime.settings.max_manifest_media_pixels, 16_000_000),
            max_output_pixels=4_000_000,
            max_output_bytes=min(runtime.settings.max_media_response_bytes, 64 * 1024 * 1024),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - GDAL may raise varied bounded errors
        raise HTTPException(status_code=415, detail="cannot georeference media window") from exc
    return bounded_response(
        runtime,
        body,
        "image/tiff",
        headers={
            **media_headers(runtime, selected),
            "X-GeoNemo-Media-Georeferencing": georeferencing.method,
        },
    )


@router.get(
    "/{collection}/{record_id}/histogram",
    operation_id="getCatalogMediaHistogram",
    response_model=MediaHistogram,
    openapi_extra=_MEDIA_CONTRACT_OPENAPI,
    summary="Get media histogram",
)
def media_histogram(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    bins: int = Query(default=64, ge=2, le=256),
    bands: str | None = Query(default=None, max_length=32),
    asset: str | None = Query(default=None, min_length=1, max_length=256),
) -> MediaHistogram:
    """Returns a histogram of native pixel values with `bins` buckets (2 to 256, default 64) for the
    selected bands.
    """
    selected, description, _georeferencing = describe_media(
        runtime, collection, record_id, asset_id=asset
    )
    try:
        result = native_histogram(
            selected.path,
            bands=bands,
            bins=bins,
            require_windowed=requires_windowed(selected),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - untrusted media libraries raise varied errors
        raise HTTPException(status_code=415, detail="cannot analyze media") from exc
    # Retain the original compact histogram fields while exposing native statistics.
    return MediaHistogram.model_validate(
        {
            **result,
            "bins": bins,
            "channels": [f"Band {band['band']}" for band in result["bands"]],
            "channel_names": [
                description["band_names"][band["band"] - 1] for band in result["bands"]
            ],
            "values": [band["counts"] for band in result["bands"]],
        }
    )


@router.get(
    "/{collection}/{record_id}/download",
    summary="Download record media",
    operation_id="downloadCatalogMedia",
    response_class=Response,
    responses={
        200: _binary_response(
            "application/octet-stream",
            *SOURCE_MEDIA_TYPES.values(),
            headers=_DOWNLOAD_HEADERS,
        ),
        206: _binary_response(
            "application/octet-stream",
            *SOURCE_MEDIA_TYPES.values(),
            headers=_DOWNLOAD_HEADERS,
        ),
    },
    openapi_extra=_MEDIA_CONTRACT_OPENAPI,
)
def download_media(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    range_header: str | None = Header(default=None, alias="Range"),
    asset: str | None = Query(default=None, min_length=1, max_length=256),
) -> Response:
    """Returns a record's source media file. A `Range` header returns partial content (206)."""
    return media_service.download_media(
        runtime, collection, record_id, range_header=range_header, asset=asset
    )
