# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from datetime import UTC, datetime
from importlib.metadata import entry_points

import httpx
import pytest
from pydantic import ValidationError

from geonemo.client import (
    CatalogClient,
    CatalogFacetRequest,
    CatalogIngestRequest,
    CatalogMediaAssetDraft,
    CatalogMediaManifestDraft,
    CatalogRecordBatchRequest,
    CatalogRecordDraft,
    CatalogSearchRequest,
)

# The complete-safe checks are the Sentinel client's (#99); without it, these tests skip
# (design section 2.7).
needs_safe_checks = pytest.mark.skipif(
    not entry_points(group="geonemo.client.complete_products", name="complete-safe"),
    reason="needs the Sentinel client's complete-safe checks",
)


def test_catalog_client_uses_domain_routes_and_typed_responses():
    seen: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, payload))
        if request.url.path == "/v1/catalog/collections":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "name": "imagery",
                            "record_count": 2,
                            "status": "ready",
                            "metadata": {"owner": "services"},
                        }
                    ]
                },
                request=request,
            )
        if request.url.path == "/v1/catalog/search":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "scene-1",
                            "collection": "imagery",
                            "score": 0.9,
                            "rank": 1,
                            "source_uri": "s3://imagery/scene-1.tif",
                            "metadata": {"sensor": "Sensor-A"},
                        }
                    ]
                },
                request=request,
            )
        if request.url.path == "/v1/catalog/records/batch":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "scene-1",
                            "collection": "imagery",
                            "metadata": {"sensor": "Sensor-A"},
                        }
                    ],
                    "missing_ids": ["missing"],
                },
                request=request,
            )
        if request.url.path == "/v1/catalog/facets":
            return httpx.Response(
                200,
                json={
                    "matched": 2,
                    "facets": {"sensor": [{"value": "Sensor-A", "count": 2}]},
                    "coverage": {"sensor": 1.0},
                },
                request=request,
            )
        raise AssertionError(request.url.path)

    client = CatalogClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.list_collections()[0].record_count == 2
    search = client.search(
        CatalogSearchRequest(
            collection="imagery",
            text="coast",
            filters={"sensor": "Sensor-A"},
            when_from=datetime(2026, 1, 1, tzinfo=UTC),
            limit=10,
        )
    )
    records = client.get_records(
        CatalogRecordBatchRequest(collection="imagery", ids=("scene-1", "missing"))
    )
    facets = client.facets(CatalogFacetRequest(collection="imagery", fields=("sensor",)))

    assert search.items[0].id == "scene-1"
    assert records.missing_ids == ("missing",)
    assert facets.facets["sensor"][0].count == 2
    assert seen == [
        ("GET", "/v1/catalog/collections", {}),
        (
            "POST",
            "/v1/catalog/search",
            {
                "collection": "imagery",
                "text": "coast",
                "filters": {"sensor": "Sensor-A"},
                "when_from": "2026-01-01T00:00:00Z",
                "limit": 10,
            },
        ),
        (
            "POST",
            "/v1/catalog/records/batch",
            {"collection": "imagery", "ids": ["scene-1", "missing"]},
        ),
        (
            "POST",
            "/v1/catalog/facets",
            {"collection": "imagery", "fields": ["sensor"], "filters": {}, "limit": 50},
        ),
    ]


def test_catalog_ingest_derives_stable_replay_key_from_request():
    keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["Idempotency-Key"])
        return httpx.Response(
            200,
            json={
                "accepted": 1,
                "persisted": 1,
                "record_ids": ["scene-1"],
            },
            request=request,
        )

    client = CatalogClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    request = CatalogIngestRequest(
        collection="imagery",
        records=(
            CatalogRecordDraft(
                id="scene-1",
                source_uri="s3://imagery/scene-1.tif",
                metadata={"sensor": "Sensor-A"},
            ),
        ),
    )
    client.ingest(request)
    client.ingest(request)

    assert keys[0].startswith("catalog-ingest:")
    assert keys == [keys[0], keys[0]]


def test_catalog_record_reads_encode_absolute_path_ids():
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(
            200,
            json={"id": "/storage/example/scene.tif", "collection": "imagery"},
            request=request,
        )

    client = CatalogClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert (
        client.get_record("imagery", "/storage/example/scene.tif").id
        == "/storage/example/scene.tif"
    )
    assert seen == [
        "/v1/catalog/collections/imagery/records/b64.L3N0b3JhZ2UvZXhhbXBsZS9zY2VuZS50aWY"
    ]


def test_catalog_ingest_preserves_explicit_replay_key():
    seen_key = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_key
        seen_key = request.headers["Idempotency-Key"]
        return httpx.Response(
            200,
            json={"accepted": 1, "persisted": 1, "record_ids": ["scene-1"]},
            request=request,
        )

    client = CatalogClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    request = CatalogIngestRequest(
        collection="imagery",
        records=(CatalogRecordDraft(id="scene-1"),),
    )
    client.ingest(request, idempotency_key="import:2026-08-15:1")
    assert seen_key == "import:2026-08-15:1"


def test_catalog_models_reject_unsafe_or_ambiguous_requests():
    with pytest.raises(ValidationError, match="safe identifier"):
        CatalogSearchRequest(collection="../escape")
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CatalogRecordDraft(id="one", vector=(1.0,))
    with pytest.raises(ValidationError, match="must not precede"):
        CatalogSearchRequest(
            collection="imagery",
            when_from=datetime(2026, 2, 1, tzinfo=UTC),
            when_to=datetime(2026, 1, 1, tzinfo=UTC),
        )
    with pytest.raises(ValidationError, match="must not contain NUL"):
        CatalogRecordDraft(id="scene-1", metadata={"platform": "bad\0value"})
    with pytest.raises(ValidationError, match="numbers must be finite"):
        CatalogRecordDraft(id="scene-1", metadata={"cloud_cover": float("nan")})


def test_catalog_ingest_enforces_aggregate_encoded_budget():
    with pytest.raises(ValidationError, match="encoded size limit"):
        CatalogIngestRequest(
            collection="imagery",
            records=tuple(
                CatalogRecordDraft(id=f"large-{index}", text="x" * 950_000) for index in range(7)
            ),
        )


def test_catalog_media_manifest_and_ingest_are_strict():
    manifest = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/product.SAFE",
        assets=(
            CatalogMediaAssetDraft(
                id="quicklook",
                label="Quicklook",
                roles=("preview",),
                relative_path="preview/quick-look.png",
                media_type="image/png",
                byte_size=123,
            ),
            CatalogMediaAssetDraft(
                id="vv",
                label="VV",
                roles=("inspection",),
                relative_path="measurement/scene-vv.tiff",
                media_type="image/tiff",
                byte_size=456,
                polarization="VV",
            ),
        ),
        preview_asset_id="quicklook",
        default_inspection_asset_id="vv",
    )
    request = CatalogIngestRequest(
        collection="sentinel",
        records=(CatalogRecordDraft(id="scene", media=manifest),),
    )
    assert request.records[0].media == manifest
    compatible = CatalogMediaManifestDraft.model_validate(
        {
            **manifest.model_dump(mode="json"),
            "contract_version": "2.4",
            "future_manifest_field": True,
            "assets": [
                {**asset.model_dump(mode="json"), "future_asset_field": True}
                for asset in manifest.assets
            ],
        }
    )
    assert compatible.contract_version == "2.4"
    legacy_manifest = CatalogMediaManifestDraft.model_validate(
        manifest.model_dump(mode="json", exclude={"contract_version"})
    )
    assert legacy_manifest.contract_version == "2.0"
    with pytest.raises(ValidationError, match="compatible 2.x"):
        CatalogMediaManifestDraft.model_validate(
            {**manifest.model_dump(mode="json"), "contract_version": "3.0"}
        )
    preview_only = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/product.SAFE",
        assets=(manifest.assets[0],),
        preview_asset_id="quicklook",
    )
    assert preview_only.default_inspection_asset_id is None
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CatalogIngestRequest(
            collection="sentinel",
            records=(CatalogRecordDraft(id="scene", media=manifest),),
            vector_policy="not_requested",
        )
    with pytest.raises(ValidationError, match="default_inspection"):
        CatalogMediaManifestDraft(
            contract_version="2.0",
            product_root="sentinel/product.SAFE",
            assets=manifest.assets,
            default_inspection_asset_id="missing",
        )
    with pytest.raises(ValidationError, match="safe relative"):
        CatalogMediaAssetDraft(
            id="unsafe",
            label="Unsafe",
            roles=("inspection",),
            relative_path="../outside.tif",
            media_type="image/tiff",
            byte_size=1,
        )
    with pytest.raises(ValidationError, match="safe relative"):
        CatalogMediaAssetDraft(
            id="unsafe",
            label="Unsafe",
            roles=("inspection",),
            relative_path="measurement\\outside.tif",
            media_type="image/tiff",
            byte_size=1,
        )
    with pytest.raises(ValidationError):
        CatalogMediaAssetDraft(
            id="empty",
            label="Empty",
            roles=("inspection",),
            relative_path="measurement/empty.tif",
            media_type="image/tiff",
            byte_size=0,
        )

    with pytest.raises(ValidationError, match="must match the presence"):
        CatalogMediaAssetDraft(
            id="missing-georeferencing",
            label="Missing georeferencing annotation",
            roles=("inspection",),
            relative_path="measurement/scene.tiff",
            media_type="image/tiff",
            byte_size=1,
            georeferencing_required=True,
        )
    with pytest.raises(ValidationError, match="safe relative"):
        CatalogMediaAssetDraft(
            id="unsafe",
            label="Unsafe",
            roles=("inspection",),
            relative_path="measurement/bad\nname.tif",
            media_type="image/tiff",
            byte_size=1,
        )


@needs_safe_checks
def test_a_complete_safe_manifest_needs_a_supported_product_type():
    complete_assets = (
        CatalogMediaAssetDraft(
            id="manifest",
            label="manifest.safe",
            roles=("download",),
            relative_path="manifest.safe",
            media_type="application/xml",
            byte_size=1,
            sha256="a" * 64,
            semantic_role="manifest",
        ),
        CatalogMediaAssetDraft(
            id="inspectable",
            label="Inspectable",
            roles=("inspection", "download"),
            relative_path="measurement/example.tiff",
            media_type="image/tiff",
            byte_size=1,
            sha256="b" * 64,
            semantic_role="measurement",
        ),
    )
    with pytest.raises(ValidationError, match="supported Sentinel product type"):
        CatalogMediaManifestDraft(
            contract_version="2.1",
            product_root="sentinel/product.SAFE",
            assets=complete_assets,
            default_inspection_asset_id="inspectable",
            canonical_safe_name="product.SAFE",
            product_type="TEST",
            completeness="complete-safe",
            inventory_sha256="c" * 64,
            tree_sha256="d" * 64,
            total_byte_size=2,
        )


def _complete_s2_assets(level: str) -> tuple[CatalogMediaAssetDraft, ...]:
    resolutions = {
        **{band: 10.0 for band in ("B02", "B03", "B04", "B08")},
        **{band: 20.0 for band in ("B05", "B06", "B07", "B11", "B12")},
    }
    assets = [
        CatalogMediaAssetDraft(
            id="manifest",
            label="manifest.safe",
            roles=("download",),
            relative_path="manifest.safe",
            media_type="application/xml",
            byte_size=1,
            sha256="a" * 64,
            semantic_role="manifest",
        ),
        CatalogMediaAssetDraft(
            id="product-metadata",
            label=f"MTD_MSI{level}.xml",
            roles=("download",),
            relative_path=f"MTD_MSI{level}.xml",
            media_type="application/xml",
            byte_size=1,
            sha256="b" * 64,
            semantic_role="metadata",
        ),
        CatalogMediaAssetDraft(
            id="tile-metadata",
            label="MTD_TL.xml",
            roles=("download",),
            relative_path="GRANULE/G1/MTD_TL.xml",
            media_type="application/xml",
            byte_size=1,
            sha256="c" * 64,
            semantic_role="metadata",
        ),
    ]
    assets.extend(
        CatalogMediaAssetDraft(
            id=band.casefold(),
            label=band,
            roles=("inspection", "download"),
            relative_path=f"GRANULE/G1/IMG_DATA/G1_{band}.jp2",
            media_type="image/jp2",
            byte_size=1,
            sha256=f"{index + 4:02x}" * 32,
            semantic_role="measurement",
            spectral_band=band,
            resolution_m=resolution,
        )
        for index, (band, resolution) in enumerate(resolutions.items())
    )
    if level == "L2A":
        assets.append(
            CatalogMediaAssetDraft(
                id="scl",
                label="SCL",
                roles=("download",),
                relative_path="GRANULE/G1/IMG_DATA/R20m/G1_SCL_20m.jp2",
                media_type="image/jp2",
                byte_size=1,
                sha256="f" * 64,
                semantic_role="classification",
                spectral_band="SCL",
                resolution_m=20,
            )
        )
    return tuple(assets)


@needs_safe_checks
@pytest.mark.parametrize("product_type", ["S2MSI1C", "S2MSIL1C"])
def test_complete_s2_l1c_manifest_requires_nine_bands_and_l1c_metadata(
    product_type: str,
) -> None:
    assets = _complete_s2_assets("L1C")
    manifest = CatalogMediaManifestDraft(
        contract_version="2.1",
        product_root="sentinel/S2A_TEST.SAFE",
        assets=assets,
        default_inspection_asset_id="b02",
        canonical_safe_name="S2A_MSIL1C_TEST_N0511.SAFE",
        product_type=product_type,
        completeness="complete-safe",
        inventory_sha256="1" * 64,
        tree_sha256="2" * 64,
        total_byte_size=len(assets),
    )

    assert manifest.product_type == product_type
    assert not any(asset.spectral_band == "SCL" for asset in manifest.assets)

    wrong_role = tuple(
        asset.model_copy(update={"semantic_role": "support"})
        if asset.relative_path == "MTD_MSIL1C.xml"
        else asset
        for asset in assets
    )
    with pytest.raises(ValidationError, match="L1C SAFE requires model input closure"):
        CatalogMediaManifestDraft(
            **manifest.model_dump(exclude={"assets"}),
            assets=wrong_role,
        )
    without_tile_metadata = tuple(
        asset for asset in assets if asset.relative_path != "GRANULE/G1/MTD_TL.xml"
    )
    with pytest.raises(ValidationError, match="L1C SAFE requires model input closure"):
        CatalogMediaManifestDraft(
            **manifest.model_dump(exclude={"assets", "total_byte_size"}),
            assets=without_tile_metadata,
            total_byte_size=len(without_tile_metadata),
        )
    wrong_resolution = tuple(
        asset.model_copy(update={"resolution_m": 10.0}) if asset.spectral_band == "B05" else asset
        for asset in assets
    )
    with pytest.raises(ValidationError, match="L1C SAFE requires model input closure"):
        CatalogMediaManifestDraft(
            **manifest.model_dump(exclude={"assets"}),
            assets=wrong_resolution,
        )


@needs_safe_checks
def test_complete_s2_l2a_manifest_still_requires_scl() -> None:
    assets = _complete_s2_assets("L2A")
    without_scl = tuple(asset for asset in assets if asset.spectral_band != "SCL")
    with pytest.raises(ValidationError, match="L2A SAFE requires model input closure"):
        CatalogMediaManifestDraft(
            contract_version="2.1",
            product_root="sentinel/S2A_TEST.SAFE",
            assets=without_scl,
            default_inspection_asset_id="b02",
            canonical_safe_name="S2A_MSIL2A_TEST_N0511.SAFE",
            product_type="S2MSI2A",
            completeness="complete-safe",
            inventory_sha256="1" * 64,
            tree_sha256="2" * 64,
            total_byte_size=len(without_scl),
        )


@pytest.mark.parametrize(
    "text,filters,expected",
    [
        ("ships near a coast", {}, None),
        ("scene.SAFE", {}, "scene.SAFE"),
        (None, {"filename": "scene.tif"}, "scene.tif"),
        (None, {"scene_id": "scene"}, None),
    ],
)
def test_exact_filename_resolution_preserves_existing_wire_inputs(text, filters, expected):
    request = CatalogSearchRequest(collection="imagery", text=text, filters=filters)
    assert request.exact_filename == expected
    wire = request.model_dump(mode="json")
    assert wire["text"] == text and wire["filters"] == filters
    assert "exact_filename" not in wire
    assert CatalogSearchRequest.model_validate(wire).exact_filename == expected
