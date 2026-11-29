# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The media service layer: bounded, read-only media from authoritative catalog records.

The media API's routes call it, and so do in-process callers such as the maritime pack's
Ship report staging, so both get the same checks, bytes and provenance headers. Parts add
their own provenance headers (``PartRegistry.add_media_headers``).
"""

from __future__ import annotations

import math
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from fastapi import HTTPException
from fastapi.responses import Response, StreamingResponse

from geonemo.client.catalog import CatalogMediaManifestDraft
from geonemo.client.media import (
    MEDIA_CONTRACT_VERSION,
    MediaGeoreferencing,
    MediaInspection,
)
from geonemo.core.parts import runtime_parts
from geonemo.core.record_ids import record_path_candidates

from .collection_metadata import MEDIA_ASSETS_FIELD
from .manifest_media import ManifestMediaError, resolve_manifest_asset
from .media_georeferencing import (
    GeoreferencingStatus,
    RasterGeoreferencing,
    raster_bounds_wgs84,
    resolve_raster_georeferencing,
)
from .media_inspection import (
    source_description,
)

SUPPORTED_MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".jp2", ".j2k"}
SOURCE_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".jp2": "image/jp2",
    ".j2k": "image/jp2",
}


@dataclass(frozen=True)
class SelectedMedia:
    path: Path
    payload: dict[str, object]
    record_id: str
    media_role: str
    manifest: CatalogMediaManifestDraft | None = None
    asset_id: str | None = None
    annotation_path: Path | None = None
    georeferencing_required: bool = False
    sha256: str | None = None
    # A manifest asset's product inventory and its path below the product root.
    inventory_sha256: str | None = None
    relative_path: str | None = None
    media_type: str | None = None


def media_capability(runtime: Any) -> dict[str, Any]:
    """The media capability: whether the deployment serves catalog media, and its contract."""
    return {
        "name": "media",
        "available": bool(runtime.settings.media_gateway_enabled),
        "contract_version": MEDIA_CONTRACT_VERSION,
    }


def resolve_manifest_source(
    runtime: Any,
    payload: dict[str, object],
    decoded_record_id: str,
    *,
    asset_id: str | None,
    operation: str,
) -> SelectedMedia | None:
    raw_manifest = payload.get(MEDIA_ASSETS_FIELD)
    if raw_manifest is None:
        return None
    try:
        resolved = resolve_manifest_asset(
            raw_manifest,
            runtime.settings,
            asset_id=asset_id,
            operation=operation,
        )
    except ManifestMediaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return SelectedMedia(
        path=resolved.path,
        payload=payload,
        record_id=decoded_record_id,
        media_role="manifest",
        manifest=resolved.manifest,
        asset_id=resolved.asset.id,
        annotation_path=resolved.annotation_path,
        georeferencing_required=resolved.asset.georeferencing_required,
        sha256=resolved.asset.sha256,
        inventory_sha256=resolved.manifest.inventory_sha256,
        relative_path=resolved.asset.relative_path,
        media_type=resolved.asset.media_type,
    )


def media_source(
    runtime: Any,
    collection: str,
    record_id: str,
    *,
    allow_preview_companion: bool = False,
    asset_id: str | None = None,
    operation: str = "inspection",
) -> SelectedMedia:
    if not runtime.settings.media_gateway_enabled:
        raise HTTPException(status_code=404, detail="media capability is disabled")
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
    decoded_record_id = str(rows[0].id)
    payload = dict(rows[0].payload)
    manifest_source = resolve_manifest_source(
        runtime,
        payload,
        decoded_record_id,
        asset_id=asset_id,
        operation=operation,
    )
    if manifest_source is not None:
        return manifest_source
    if asset_id is not None:
        raise HTTPException(status_code=404, detail="record media asset is unavailable")
    locator = (
        payload.get("source_locator")
        or payload.get("source_uri")
        or payload.get("path")
        or payload.get("raster")
    )
    if not isinstance(locator, str):
        raise HTTPException(status_code=404, detail="record has no local media")
    parsed = urlparse(locator)
    if parsed.scheme not in {"", "file"} or parsed.netloc not in {"", "localhost"}:
        raise HTTPException(status_code=415, detail="record media source is unsupported")
    # Catalog locators may be plain paths or URI-encoded paths without a scheme.
    # Product roots provide an explicit relocation map for immutable datasets whose
    # host directory changed while their catalog IDs remained stable.
    raw = unquote(parsed.path)
    candidates = [(Path(raw).expanduser(), "source")]
    product = payload.get("product")
    if isinstance(product, str) and product in runtime.settings.media_product_roots:
        candidates.append(
            (runtime.settings.media_product_roots[product] / Path(raw).name, "source")
        )
    if (
        allow_preview_companion
        and isinstance(product, str)
        and product in runtime.settings.media_preview_product_roots
    ):
        candidates.append(
            (
                runtime.settings.media_preview_product_roots[product] / Path(raw).name,
                "companion",
            )
        )
    try:
        roots = [root.expanduser().resolve(strict=True) for root in runtime.settings.media_roots]
        safe_candidates: list[tuple[Path, str]] = []
        symlink_seen = False
        outside_seen = False
        for candidate, role in candidates:
            lexical = candidate.expanduser().absolute()
            matched_root = False
            for root in roots:
                if not lexical.is_relative_to(root):
                    continue
                matched_root = True
                current = root
                unsafe = missing = False
                for part in lexical.relative_to(root).parts:
                    current = current / part
                    try:
                        mode = current.lstat().st_mode
                    except (FileNotFoundError, NotADirectoryError):
                        # A moved dataset's original path is gone; try its relocation next.
                        missing = True
                        break
                    if stat.S_ISLNK(mode):
                        symlink_seen = True
                        unsafe = True
                        break
                if not unsafe and not missing:
                    safe_candidates.append((lexical.resolve(strict=True), role))
            if candidate.exists() and not matched_root:
                outside_seen = True
        resolved, media_role = next(
            (candidate, role) for candidate, role in safe_candidates if candidate.is_file()
        )
    except (OSError, StopIteration) as exc:
        if "symlink_seen" in locals() and symlink_seen:
            raise HTTPException(
                status_code=403, detail="record media contains a symbolic link"
            ) from exc
        if "outside_seen" in locals() and outside_seen:
            raise HTTPException(
                status_code=403, detail="record media is outside configured roots"
            ) from exc
        raise HTTPException(status_code=404, detail="record media is unavailable") from exc
    if not any(resolved.is_relative_to(root) for root in roots):
        raise HTTPException(status_code=403, detail="record media is outside configured roots")
    if not resolved.is_file():
        raise HTTPException(status_code=415, detail="record media is not a regular file")
    if resolved.suffix.casefold() not in SUPPORTED_MEDIA_SUFFIXES:
        raise HTTPException(status_code=415, detail="record media format is unsupported")
    if resolved.stat().st_size > runtime.settings.max_media_source_bytes:
        raise HTTPException(status_code=413, detail="media source exceeds configured byte limit")
    return SelectedMedia(resolved, payload, decoded_record_id, media_role)


def requires_windowed(selected: SelectedMedia) -> bool:
    return selected.manifest is not None and selected.path.suffix.casefold() in {
        ".tif",
        ".tiff",
        ".jp2",
        ".j2k",
    }


def media_headers(runtime: Any, selected: SelectedMedia) -> dict[str, str]:
    """The provenance headers of ``selected``'s bytes, then the headers the parts add."""
    headers = {"X-GeoNemo-Media-Role": selected.media_role}
    if selected.asset_id is not None:
        headers["X-GeoNemo-Media-Asset"] = selected.asset_id
    if selected.sha256 is not None:
        headers["X-GeoNemo-Asset-SHA256"] = selected.sha256
        headers["ETag"] = f'"{selected.sha256}"'
    for provide in runtime_parts(runtime).media_headers:
        headers.update(provide(selected))
    return headers


def describe_media(
    runtime: Any,
    collection: str,
    record_id: str,
    *,
    allow_preview_companion: bool = False,
    asset_id: str | None = None,
    operation: str = "inspection",
) -> tuple[SelectedMedia, dict[str, object], RasterGeoreferencing]:
    selected = media_source(
        runtime,
        collection,
        record_id,
        allow_preview_companion=allow_preview_companion,
        asset_id=asset_id,
        operation=operation,
    )
    try:
        description = source_description(
            selected.path,
            selected.payload,
            require_windowed=requires_windowed(selected),
        )
        pixel_count = int(description["width"]) * int(description["height"])
        pixel_limit = (
            runtime.settings.max_manifest_media_pixels
            if requires_windowed(selected)
            else runtime.settings.max_media_pixels
        )
        if pixel_count > pixel_limit:
            raise HTTPException(
                status_code=413,
                detail="media source exceeds configured pixel limit",
            )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - untrusted media libraries raise varied errors
        raise HTTPException(status_code=415, detail="record media format is unsupported") from exc
    try:
        georeferencing = resolve_raster_georeferencing(
            selected.path,
            annotation_path=selected.annotation_path,
        )
    except Exception as exc:  # noqa: BLE001 - GDAL/GCP failures vary by driver
        runtime.error_reporter.capture(
            exc,
            component="media-api",
            operation="georeferencing-resolution",
        )
        georeferencing = RasterGeoreferencing(
            GeoreferencingStatus.UNSUPPORTED,
            reason="raster georeferencing could not be resolved",
        )
    if georeferencing.supported:
        description["crs"] = str(georeferencing.crs)
        try:
            description["geo_bbox"] = list(
                raster_bounds_wgs84(
                    georeferencing,
                    width=int(description["width"]),
                    height=int(description["height"]),
                )
            )
        except (RuntimeError, ValueError):
            # A usable pixel transform can still lack one conventional WGS84
            # bbox (for example, a raster crossing the antimeridian).
            description["geo_bbox"] = None
    else:
        description["crs"] = None
        description["geo_bbox"] = None
    description["georeferencing"] = public_georeferencing(georeferencing)
    return selected, description, georeferencing


def public_georeferencing(
    georeferencing: RasterGeoreferencing,
) -> MediaGeoreferencing:
    return MediaGeoreferencing(
        status="supported" if georeferencing.supported else "unsupported",
        method=georeferencing.method,
        crs=str(georeferencing.crs) if georeferencing.crs is not None else None,
        reason=(georeferencing.reason[:512] if georeferencing.reason else None),
    )


def public_assets(manifest: CatalogMediaManifestDraft) -> list[dict[str, object]]:
    public: list[dict[str, object]] = []
    for asset in manifest.assets:
        roles = tuple(role for role in asset.roles if role in {"preview", "inspection"})
        if not roles:
            continue
        item = asset.model_dump(
            mode="json",
            exclude={
                "relative_path",
                "georeferencing_annotation_path",
                "georeferencing_required",
            },
            exclude_none=True,
        )
        item["roles"] = roles
        public.append(item)
    return public


def bounded_response(
    runtime: Any,
    body: bytes,
    media_type: str,
    *,
    headers: dict[str, str] | None = None,
) -> Response:
    if len(body) > runtime.settings.max_media_response_bytes:
        raise HTTPException(status_code=413, detail="media response exceeds configured limit")
    return Response(body, media_type=media_type, headers=headers)


def inspect_media(
    runtime: Any,
    collection: str,
    record_id: str,
    *,
    asset: str | None = None,
) -> MediaInspection:
    selected, description, _georeferencing = describe_media(
        runtime, collection, record_id, asset_id=asset
    )
    width, height = int(description["width"]), int(description["height"])
    max_level = max(0, math.ceil(math.log2(max(width, height) / 256)))
    return MediaInspection.model_validate(
        {
            "contract_version": MEDIA_CONTRACT_VERSION,
            "collection": collection,
            "record_id": selected.record_id,
            **description,
            "byte_size": selected.path.stat().st_size,
            "tile_size": 256,
            "max_level": max_level,
            "native_values": True,
            "selected_asset_id": selected.asset_id,
            "preview_asset_id": selected.manifest.preview_asset_id if selected.manifest else None,
            "default_inspection_asset_id": (
                selected.manifest.default_inspection_asset_id if selected.manifest else None
            ),
            "assets": public_assets(selected.manifest) if selected.manifest else [],
        }
    )


def download_media(
    runtime: Any,
    collection: str,
    record_id: str,
    *,
    range_header: str | None = None,
    asset: str | None = None,
) -> Response:
    selected = media_source(
        runtime,
        collection,
        record_id,
        asset_id=asset,
        operation="download",
    )
    if selected.manifest is None:
        selected, _description_value, _georeferencing = describe_media(
            runtime, collection, record_id, asset_id=asset
        )
    path = selected.path
    size = path.stat().st_size
    download_limit = (
        runtime.settings.max_manifest_media_download_bytes
        if selected.manifest is not None
        else runtime.settings.max_media_response_bytes
    )
    # A complete product's member may exceed the download limit when read in ranges that
    # each stay within it.
    bounded_product_range = (
        selected.manifest is not None
        and selected.manifest.completeness is not None
        and range_header is not None
    )
    if selected.manifest is not None and not bounded_product_range and size > download_limit:
        raise HTTPException(
            status_code=413,
            detail="media source exceeds configured download limit",
        )
    start, end = 0, size - 1
    status = 200
    headers = {"Accept-Ranges": "bytes", **media_headers(runtime, selected)}
    if range_header:
        if not range_header.startswith("bytes=") or "," in range_header:
            raise HTTPException(status_code=416, detail="invalid media byte range")
        try:
            first, last = range_header[6:].split("-", 1)
            if not first:
                suffix = int(last)
                if suffix <= 0:
                    raise ValueError("suffix length must be positive")
                start = max(0, size - suffix)
                end = size - 1
            else:
                start = int(first)
                end = int(last) if last else size - 1
        except ValueError as exc:
            raise HTTPException(status_code=416, detail="invalid media byte range") from exc
        if start < 0 or end < start or end >= size:
            raise HTTPException(status_code=416, detail="invalid media byte range")
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    length = end - start + 1
    if length > download_limit:
        raise HTTPException(status_code=413, detail="media response exceeds configured limit")

    def body() -> Iterator[bytes]:
        remaining = length
        with path.open("rb") as stream:
            stream.seek(start)
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    media_type = selected.media_type or SOURCE_MEDIA_TYPES.get(
        path.suffix.casefold(), "application/octet-stream"
    )
    safe_name = path.name.replace('"', "")
    headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
    headers["Content-Length"] = str(length)
    return StreamingResponse(body(), status_code=status, media_type=media_type, headers=headers)
