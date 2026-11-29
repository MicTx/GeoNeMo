# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Sentinel pack's route: complete SAFE products' manifests, under the media API's path.

The part mounts it just before the toolkit's media routes, with the path, operation and
models the toolkit served before (design rule R7).
"""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi import Path as ApiPath

from geonemo.client.media import PRODUCT_MEDIA_CONTRACT_VERSION, ProductManifestPage
from geonemo.core.api.deps import RuntimeDep

from .product_manifest import product_manifest_page

router = APIRouter(prefix="/v1/media/records", tags=["media"])
_COLLECTION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"


@router.get(
    "/{collection}/{record_id}/product-manifest",
    operation_id="getCatalogProductManifest",
    response_model=ProductManifestPage,
    openapi_extra={"x-geonemo-media-contract-version": PRODUCT_MEDIA_CONTRACT_VERSION},
    summary="Get product manifest",
)
def product_manifest(
    runtime: RuntimeDep,
    collection: str = ApiPath(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = ApiPath(min_length=1, max_length=5500),
    limit: int = Query(default=100, ge=1, le=500),
    cursor: str | None = Query(default=None, min_length=1, max_length=4096),
) -> ProductManifestPage:
    """Return one deterministic page of checksum-bound SAFE product members."""

    return product_manifest_page(runtime, collection, record_id, limit=limit, cursor=cursor)
