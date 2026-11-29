# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand orthorectified surface reflectance for Sentinel-2 L1B catalog records.

An L1B record names its granule in ``l1b_granule``. The route asks the private L1B ortho
service (``cugeo-pipeline ortho-service``) to calibrate, orthorectify and correct the
requested window of that granule on its GPU, then encodes the planes here: a
deflate-compressed float32 GeoTIFF on the granule's 10 m UTM grid, or a stretched JPEG
preview. Nothing is written: each response is computed from the original L1B granule
when it is requested. The atmosphere is the service's explicit preset and fixed
visibility; this is not ESA's operational L2A.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi import Path as ApiPath
from fastapi.responses import Response
from pydantic import BaseModel, Field

from geonemo.client.media import MEDIA_CONTRACT_VERSION
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.record_ids import record_path_candidates
from geonemo.knowledge.media_service import bounded_response

router = APIRouter(prefix="/v1/media/records", tags=["media"])
_COLLECTION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_BANDS_PATTERN = r"^B(0[2-8]|8A|1[12])(,B(0[2-8]|8A|1[12])){0,9}$"
GRANULE_FIELD = "l1b_granule"
PRODUCT = "l1b-ortho-surface-reflectance"
CLAY_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
PREVIEW_BANDS = ("B04", "B03", "B02")
# Raw float32 values fetched from the private service per request: 64 MiB.
MAX_RAW_BYTES = 64 * 1024 * 1024
# Values the service corrects on the GPU before ``reduce``: its MAX_DEVICE_VALUES.
MAX_DEVICE_VALUES = 128 * 1024 * 1024
_HEADERS = {
    "X-GeoNemo-Media-Product": {
        "description": "Derived product computed on request; nothing is stored.",
        "schema": {"type": "string", "enum": [PRODUCT]},
    },
    "X-GeoNemo-L1B-Granule": {
        "description": "Original L1B granule the product was computed from.",
        "schema": {"type": "string", "maxLength": 256},
    },
}
_CONTRACT = {"x-geonemo-media-contract-version": MEDIA_CONTRACT_VERSION}


class L1bOrthoGrid(BaseModel):
    """The prepared 10 m grid of one L1B granule; windows are in its pixels."""

    record_id: str
    granule: str
    product: str = PRODUCT
    bands: list[str]
    crs: str
    transform: list[float] = Field(min_length=6, max_length=6)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    scale: int = 10000
    nodata: int = 0


@dataclass(frozen=True)
class _Record:
    record_id: str
    granule: str


def _record(runtime: Any, collection: str, record_id: str) -> _Record:
    settings = runtime.settings
    if not settings.media_gateway_enabled or not getattr(settings, "l1b_ortho_endpoint", None):
        raise HTTPException(status_code=404, detail="L1B ortho capability is disabled")
    try:
        candidates = record_path_candidates(record_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        rows = runtime.catalog_for_collection(collection).get_records(list(candidates))
    except Exception as exc:  # noqa: BLE001
        runtime.error_reporter.capture(exc, component="media-api", operation="record-lookup")
        raise HTTPException(status_code=503, detail="catalog is unavailable") from exc
    if not rows:
        raise HTTPException(status_code=404, detail="catalog record not found")
    if len(rows) > 1:
        raise HTTPException(status_code=409, detail="record ID token is ambiguous")
    granule = dict(rows[0].payload).get(GRANULE_FIELD)
    if not isinstance(granule, str) or not granule:
        raise HTTPException(status_code=404, detail="record is not an L1B granule")
    return _Record(str(rows[0].id), granule)


def _service(runtime: Any, method: str, path: str, **kwargs) -> httpx.Response:
    settings = runtime.settings
    try:
        response = httpx.request(
            method,
            settings.l1b_ortho_endpoint + path,
            timeout=settings.l1b_ortho_timeout_seconds,
            **kwargs,
        )
    except httpx.HTTPError as exc:
        runtime.error_reporter.capture(exc, component="media-api", operation="l1b-ortho")
        raise HTTPException(status_code=503, detail="L1B ortho service is unavailable") from exc
    if response.status_code == 404:
        raise HTTPException(status_code=404, detail="L1B granule is not served")
    if response.status_code == 422:
        detail = response.json().get("detail", "invalid L1B ortho request")
        raise HTTPException(
            status_code=422, detail=detail if isinstance(detail, str) else str(detail)
        )
    if response.status_code == 503:
        raise HTTPException(
            status_code=503, detail="L1B ortho service is busy", headers={"Retry-After": "2"}
        )
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail="L1B ortho service failed")
    return response


def _bands(value: str | None, default: tuple[str, ...]) -> list[str]:
    bands = default if value is None else tuple(value.split(","))
    if len(set(bands)) != len(bands) or not set(bands) <= set(CLAY_BANDS):
        raise HTTPException(status_code=422, detail="bands must be distinct Clay band names")
    return list(bands)


def _window(x, y, width, height) -> dict | None:
    values = (x, y, width, height)
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise HTTPException(status_code=422, detail="x, y, width and height go together")
    return {"x": x, "y": y, "width": width, "height": height}


def _extent(runtime, record: _Record, window: dict | None) -> tuple[int, int]:
    if window is not None:
        return window["width"], window["height"]
    grid = _grid(runtime, record)
    return grid.width, grid.height


def _render(runtime, record: _Record, window: dict | None, bands: list[str], *, reduce=1):
    width, height = _extent(runtime, record, window)
    if width // reduce < 1 or height // reduce < 1:
        raise HTTPException(status_code=422, detail="reduce is larger than the window")
    if (
        len(bands) * width * height > MAX_DEVICE_VALUES
        or len(bands) * (width // reduce) * (height // reduce) * 4 > MAX_RAW_BYTES
    ):
        raise HTTPException(status_code=413, detail="window and bands exceed the media budget")
    response = _service(
        runtime,
        "POST",
        "/v1/render",
        json={"product": record.granule, "window": window, "bands": bands, "reduce": reduce},
    )
    with np.load(io.BytesIO(response.content), allow_pickle=False) as payload:
        values = payload["planes"]
        meta = json.loads(str(payload["grid"]))
    if values.dtype != np.float32 or values.shape != (len(bands), meta["height"], meta["width"]):
        raise HTTPException(status_code=502, detail="L1B ortho service returned unexpected planes")
    return values, meta


def _grid(runtime: Any, record: _Record) -> L1bOrthoGrid:
    response = _service(runtime, "GET", f"/v1/products/{quote(record.granule, safe='')}")
    value = response.json()
    return L1bOrthoGrid(
        record_id=record.record_id,
        granule=record.granule,
        bands=value["bands"],
        **{key: value["grid"][key] for key in ("crs", "transform", "width", "height")},
    )


def geotiff(values: np.ndarray, meta: dict) -> bytes:
    """A deflate-compressed float32 GeoTIFF of reflectance * 10000; zero is nodata."""
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine

    profile = {
        "driver": "GTiff",
        "width": meta["width"],
        "height": meta["height"],
        "count": values.shape[0],
        "dtype": "float32",
        "crs": meta["crs"],
        "transform": Affine.from_gdal(*meta["transform"]),
        "nodata": 0,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
    }
    with MemoryFile() as memory:
        with memory.open(**profile) as dataset:
            dataset.write(values)
            for index, band in enumerate(meta["bands"], start=1):
                dataset.set_band_description(index, band)
            dataset.update_tags(
                product=PRODUCT,
                granule=meta["product"],
                scale=str(meta.get("scale", 10000)),
                recipe=json.dumps(meta.get("recipe", {}), sort_keys=True),
            )
        return memory.read()


def preview(values: np.ndarray, max_width: int, max_height: int) -> bytes:
    """A 2-98 percentile stretched JPEG of up to three bands, with nodata black."""
    from PIL import Image

    valid = np.all(values > 0, axis=0)
    channels = []
    for plane in values[:3]:
        selected = plane[valid]
        low, high = np.percentile(selected, (2, 98)) if selected.size else (0.0, 1.0)
        scaled = np.clip((plane - low) / max(high - low, 1e-6), 0, 1)
        channels.append(np.where(valid, scaled * 255, 0).astype(np.uint8))
    while len(channels) < 3:
        channels.append(channels[0])
    image = Image.fromarray(np.dstack(channels), mode="RGB")
    image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _headers(record: _Record, filename: str) -> dict[str, str]:
    return {
        "X-GeoNemo-Media-Product": PRODUCT,
        "X-GeoNemo-L1B-Granule": record.granule,
        "Content-Disposition": f'inline; filename="{filename}"',
    }


@router.get(
    "/{collection}/{record_id}/l1b-ortho/grid",
    summary="Get L1B ortho grid",
    operation_id="getL1bOrthoGrid",
    response_model=L1bOrthoGrid,
    openapi_extra=_CONTRACT,
)
def l1b_ortho_grid(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
) -> L1bOrthoGrid:
    """Describe the 10 m grid and bands an L1B record's ortho product is computed on."""
    return _grid(runtime, _record(runtime, collection, record_id))


def _binary(media_type: str, description: str) -> dict:
    return {
        200: {
            "description": description,
            "headers": _HEADERS,
            "content": {media_type: {"schema": {"type": "string", "format": "binary"}}},
        }
    }


@router.get(
    "/{collection}/{record_id}/l1b-ortho",
    summary="Get L1B ortho window",
    operation_id="getL1bOrthoWindow",
    response_class=Response,
    responses=_binary("image/tiff", "Surface reflectance computed on request from the granule."),
    openapi_extra=_CONTRACT,
)
def l1b_ortho_window(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    bands: str | None = Query(default=None, max_length=64, pattern=_BANDS_PATTERN),
    x: int | None = Query(default=None, ge=0),
    y: int | None = Query(default=None, ge=0),
    width: int | None = Query(default=None, ge=16, le=4096),
    height: int | None = Query(default=None, ge=16, le=4096),
    reduce: int = Query(default=1, ge=1, le=64),
) -> Response:
    """Orthorectify and correct one window of the granule, as a float32 GeoTIFF.

    Without a window, the whole prepared grid. ``reduce`` averages the valid pixels of
    each ``reduce`` x ``reduce`` block, for a coarser grid. Values are surface reflectance
    * 10000; zero marks pixels without a valid source contributor. Nothing is stored.
    """
    record = _record(runtime, collection, record_id)
    values, meta = _render(
        runtime, record, _window(x, y, width, height), _bands(bands, CLAY_BANDS), reduce=reduce
    )
    return bounded_response(
        runtime, geotiff(values, meta), "image/tiff", headers=_headers(record, "l1b-ortho.tif")
    )


@router.get(
    "/{collection}/{record_id}/l1b-ortho/preview",
    summary="Preview L1B ortho window",
    operation_id="getL1bOrthoPreview",
    response_class=Response,
    responses=_binary("image/jpeg", "A stretched preview computed on request from the granule."),
    openapi_extra=_CONTRACT,
)
def l1b_ortho_preview(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    bands: str | None = Query(default=None, max_length=16, pattern=_BANDS_PATTERN),
    x: int | None = Query(default=None, ge=0),
    y: int | None = Query(default=None, ge=0),
    width: int | None = Query(default=None, ge=16, le=4096),
    height: int | None = Query(default=None, ge=16, le=4096),
    max_width: int = Query(default=1024, ge=16, le=2048),
    max_height: int = Query(default=1024, ge=16, le=2048),
) -> Response:
    """A true-color (B04, B03, B02) or chosen up-to-three-band JPEG of a window."""
    selected = _bands(bands, PREVIEW_BANDS)
    if len(selected) > 3:
        raise HTTPException(status_code=422, detail="a preview takes one to three bands")
    record = _record(runtime, collection, record_id)
    window = _window(x, y, width, height)
    # The service averages blocks on the GPU, so only about the preview's size moves.
    extent_width, extent_height = _extent(runtime, record, window)
    reduce = max(1, min(extent_width // max_width, extent_height // max_height, 64))
    values, _ = _render(runtime, record, window, selected, reduce=reduce)
    return bounded_response(
        runtime,
        preview(values, max_width, max_height),
        "image/jpeg",
        headers=_headers(record, "l1b-ortho.jpg"),
    )
