# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Sentinel part serves complete SAFE products' manifests and adds their headers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.middleware.cors import CORSMiddleware

from geonemo.client.media import complete_product_checks
from geonemo.core import parts
from geonemo.core.api.app import create_app
from geonemo.knowledge.media_service import SelectedMedia, media_headers
from geonemo.packs.sentinel.client.sentinel import COMPLETE_SAFE
from geonemo.packs.sentinel.product_manifest import PRODUCT_HEADERS

PART = "geonemo.packs.sentinel.part"
ROUTE = "/v1/media/records/{collection}/{record_id}/product-manifest"


def _exposed(application) -> list[str]:
    (cors,) = [item for item in application.user_middleware if item.cls is CORSMiddleware]
    return list(cors.kwargs["expose_headers"])


def test_the_part_serves_the_product_manifest_route_and_exposes_its_headers(monkeypatch):
    monkeypatch.setenv(parts.PARTS_ENV, "")
    toolkit = create_app()
    monkeypatch.setenv(parts.PARTS_ENV, PART)
    sentinel = create_app()

    assert ROUTE not in toolkit.openapi()["paths"]
    assert sentinel.openapi()["paths"][ROUTE]["get"]["operationId"] == "getCatalogProductManifest"
    assert not set(PRODUCT_HEADERS) & set(_exposed(toolkit))
    assert _exposed(sentinel) == [*_exposed(toolkit), *PRODUCT_HEADERS]


def test_the_part_adds_the_safe_headers_to_manifest_media(tmp_path):
    selected = SelectedMedia(
        path=tmp_path / "vv.tiff",
        payload={},
        record_id="scene",
        media_role="manifest",
        asset_id="vv",
        inventory_sha256="ab" * 32,
        relative_path="measurement/vv.tiff",
    )
    toolkit = media_headers(SimpleNamespace(parts=parts.load_parts(())), selected)
    sentinel = media_headers(SimpleNamespace(parts=parts.load_parts((PART,))), selected)

    assert toolkit == {"X-GeoNemo-Media-Role": "manifest", "X-GeoNemo-Media-Asset": "vv"}
    assert sentinel == {
        **toolkit,
        "X-GeoNemo-SAFE-Inventory-SHA256": "ab" * 32,
        "X-GeoNemo-SAFE-Relative-Path": "measurement/vv.tiff",
    }
    assert parts.load_parts((PART,)).exposed_headers == list(PRODUCT_HEADERS)


def test_the_client_area_checks_complete_safe_products():
    assert complete_product_checks("complete-safe") is COMPLETE_SAFE
    with pytest.raises(ValueError, match="no installed client area checks complete-other"):
        complete_product_checks("complete-other")
