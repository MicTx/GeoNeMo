# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete SAFE products' manifests and provenance headers on catalog media.

The product-manifest route (``api.py``) pages a complete SAFE product's checksum-bound
members, and in-process callers such as the maritime pack's Ship report staging call
``product_manifest_page`` directly. The part adds the SAFE provenance headers to every
catalog media response (``product_headers``, registered with ``add_media_headers``).
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping
from typing import Any

from fastapi import HTTPException

from geonemo.client.catalog import CatalogMediaAssetDraft, CatalogMediaManifestDraft
from geonemo.client.media import PRODUCT_MEDIA_CONTRACT_VERSION, ProductFile, ProductManifestPage
from geonemo.core.record_ids import record_path_candidates
from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD
from geonemo.knowledge.manifest_media import ManifestMediaError, _validated_manifest

INVENTORY_HEADER = "X-GeoNemo-SAFE-Inventory-SHA256"
RELATIVE_PATH_HEADER = "X-GeoNemo-SAFE-Relative-Path"
PRODUCT_HEADERS = (INVENTORY_HEADER, RELATIVE_PATH_HEADER)


def product_headers(selected: Any) -> Mapping[str, str]:
    """The SAFE inventory and member path of a manifest asset (the media service's selection)."""
    headers = {}
    if selected.inventory_sha256 is not None:
        headers[INVENTORY_HEADER] = selected.inventory_sha256
    if selected.relative_path is not None:
        headers[RELATIVE_PATH_HEADER] = selected.relative_path
    return headers


def encode_product_cursor(inventory_sha256: str, offset: int) -> str:
    payload = json.dumps(
        {"inventory_sha256": inventory_sha256, "offset": offset},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_product_cursor(cursor: str, inventory_sha256: str, total: int) -> int:
    try:
        padding = "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(cursor + padding).decode("utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("inventory_sha256") != inventory_sha256
            or not isinstance(payload.get("offset"), int)
            or isinstance(payload.get("offset"), bool)
            or not 0 <= payload["offset"] < total
        ):
            raise ValueError("invalid cursor payload")
        return int(payload["offset"])
    except (ValueError, TypeError, UnicodeError, binascii.Error, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="invalid product manifest cursor") from exc


def product_file(asset: CatalogMediaAssetDraft) -> ProductFile:
    # The manifest has already passed the typed catalog model validation.
    return ProductFile.model_validate(
        {
            "id": asset.id,
            "safe_relative_path": asset.relative_path,
            "role": asset.semantic_role,
            "media_type": asset.media_type,
            "byte_size": asset.byte_size,
            "sha256": asset.sha256,
            "polarization": asset.polarization,
            "spectral_band": asset.spectral_band,
            "resolution_m": asset.resolution_m,
        }
    )


def catalog_product_manifest(
    runtime: Any,
    collection: str,
    record_id: str,
) -> tuple[str, CatalogMediaManifestDraft]:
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
    raw = dict(rows[0].payload).get(MEDIA_ASSETS_FIELD)
    if raw is None:
        raise HTTPException(status_code=409, detail="complete product manifest is unavailable")
    try:
        return str(rows[0].id), _validated_manifest(raw)
    except ManifestMediaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def product_manifest_page(
    runtime: Any,
    collection: str,
    record_id: str,
    *,
    limit: int = 100,
    cursor: str | None = None,
) -> ProductManifestPage:
    """Return one deterministic page of checksum-bound SAFE product members."""

    decoded_record_id, manifest = catalog_product_manifest(runtime, collection, record_id)
    if (
        manifest is None
        or manifest.completeness != "complete-safe"
        or manifest.canonical_safe_name is None
        or manifest.product_type is None
        or manifest.inventory_sha256 is None
        or manifest.tree_sha256 is None
        or manifest.total_byte_size is None
    ):
        raise HTTPException(status_code=409, detail="complete product manifest is unavailable")
    files = tuple(
        sorted(
            (product_file(asset) for asset in manifest.assets if "download" in asset.roles),
            key=lambda item: (item.safe_relative_path.casefold(), item.safe_relative_path, item.id),
        )
    )
    if not files or len(files) != len(manifest.assets):
        raise HTTPException(status_code=409, detail="complete product manifest is invalid")
    offset = (
        decode_product_cursor(cursor, manifest.inventory_sha256, len(files))
        if cursor is not None
        else 0
    )
    page = files[offset : offset + limit]
    next_offset = offset + len(page)
    return ProductManifestPage(
        contract_version=PRODUCT_MEDIA_CONTRACT_VERSION,
        collection=collection,
        record_id=decoded_record_id,
        canonical_safe_name=manifest.canonical_safe_name,
        product_type=manifest.product_type,
        completeness="complete-safe",
        inventory_sha256=manifest.inventory_sha256,
        tree_sha256=manifest.tree_sha256,
        total_byte_size=manifest.total_byte_size,
        total_files=len(files),
        files=page,
        next_cursor=(
            encode_product_cursor(manifest.inventory_sha256, next_offset)
            if next_offset < len(files)
            else None
        ),
    )
