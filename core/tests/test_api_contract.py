# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline end-to-end tests for the public v1 service/client contract."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from importlib.metadata import entry_points
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import anyio
import httpx
import pytest
from PIL import Image

import geonemo.core.api.app as app_module
import geonemo.knowledge.media_service as media_service_module
from geonemo.client import (
    ArtifactDraft,
    ArtifactQuery,
    CatalogIngestRequest,
    CatalogMediaAssetDraft,
    CatalogMediaManifestDraft,
    CatalogRecordBatchRequest,
    CatalogRecordDraft,
    CatalogSearchRequest,
    GeoNeMoClient,
    KnowledgeArtifact,
    ServicesConflictError,
    Source,
)
from geonemo.client.catalog_scan import CatalogScanRequest
from geonemo.core.api.app import create_app
from geonemo.core.config import AppConfig, Settings
from geonemo.core.error_reporting import ErrorReporter
from geonemo.core.idempotency import FilesystemIdempotencyStore
from geonemo.core.record_ids import encode_record_path_id
from geonemo.core.runtime import ServiceRuntime
from geonemo.knowledge.api.catalog import list_collections
from geonemo.knowledge.gkb.artifacts import KnowledgeArtifact as GkbArtifact
from geonemo.knowledge.gkb.extensions import ExtensionSchemaRegistry
from geonemo.knowledge.gkb.query import CanonicalKnowledgeReader
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository
from geonemo.knowledge.gkb.sink import RepositoryKnowledgeSink
from geonemo.knowledge.spatial_catalog.base import SpatialRecord
from geonemo.knowledge.spatial_catalog.memory import MemorySpatialCatalog

# The complete-safe checks are the Sentinel client's (#99); without it, a test of a complete
# SAFE product skips (design section 2.7).
needs_safe_checks = pytest.mark.skipif(
    not entry_points(group="geonemo.client.complete_products", name="complete-safe"),
    reason="needs the Sentinel client's complete-safe checks",
)


class _ASGISyncClient:
    """Synchronous test facade over HTTPX's in-process ASGI transport."""

    def __init__(self, application) -> None:
        self.app = application

    def request(self, method: str, url: object, **kwargs: Any):
        kwargs.pop("timeout", None)
        kwargs.pop("follow_redirects", None)

        async def send():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.request(method, str(url), **kwargs)

        return anyio.run(send)

    def get(self, url: object, **kwargs: Any):
        return self.request("GET", url, **kwargs)

    def post(self, url: object, **kwargs: Any):
        return self.request("POST", url, **kwargs)


@pytest.fixture
def service_clients(tmp_path, monkeypatch):
    media_root = tmp_path / "media"
    media_root.mkdir()
    settings = Settings(
        cors_origins=["http://testserver"],
        gkb_root=tmp_path / "gkb",
        state_root=tmp_path / "state",
        media_roots=[media_root],
        extension_registry_root=tmp_path / "extensions",
        gkb_projection_enabled=False,
        embedding_model="test/embed-v1",
        embedding_dimension=2,
        otlp_endpoint="http://otlp.invalid:4317",
    )
    repository = FilesystemKnowledgeRepository(settings.gkb_root)
    extensions = ExtensionSchemaRegistry()
    reporter = ErrorReporter()
    sink = RepositoryKnowledgeSink(
        repository,
        error_reporter=reporter,
        extension_validators=extensions,
    )
    reader = CanonicalKnowledgeReader(repository, error_reporter=reporter)
    catalog = MemorySpatialCatalog(collection="imagery")
    runtime = ServiceRuntime(
        settings=settings,
        config=AppConfig(),
        repository=repository,
        knowledge_sink=sink,
        knowledge_reader=reader,
        extension_registry=extensions,
        error_reporter=reporter,
        spatial_catalog=catalog,
        artifact_parser=GkbArtifact.parse,
        catalog_idempotency=FilesystemIdempotencyStore(tmp_path / "catalog-idempotency"),
    )
    runtime.remember_catalog("imagery", catalog)

    monkeypatch.setattr(app_module, "configure_tracing", lambda **_kwargs: False)
    application = create_app(settings=settings, runtime=runtime)
    application.state.runtime = runtime
    http_client = _ASGISyncClient(application)
    sdk = GeoNeMoClient(
        "http://testserver",
        project_id="contract-project",
        client=http_client,  # type: ignore[arg-type]
    )
    try:
        yield http_client, sdk, None
    finally:
        sdk.close()


def _artifact(*, artifact_id: str, title: str = "Coastal change") -> KnowledgeArtifact:
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id=artifact_id,
            kind="observation",
            title=title,
            summary="A bounded contract-test observation.",
            source=Source("contract-test", "1"),
            confidence=0.9,
            finding="The coast changed between observations.",
            limitations=["Synthetic fixture."],
            project_id="contract-project",
            created_at=datetime(2026, 8, 15, 1, 0, tzinfo=UTC),
            geometry={"type": "Point", "coordinates": [12.0, 34.0]},
            tags=["coast"],
        )
    )


def test_authoritative_scan_traverses_more_than_500_and_keeps_unknown_footprints(service_clients):
    http, sdk, _ = service_clients
    for start in range(0, 701, 100):
        sdk.catalog.ingest(
            CatalogIngestRequest(
                collection="imagery",
                records=tuple(
                    CatalogRecordDraft(
                        id=f"scene-{index:04d}", text="Scene", metadata={"sensor": "sentinel-2"}
                    )
                    for index in range(start, min(start + 100, 701))
                ),
            ),
            idempotency_key=f"scan-fixtures-{start}",
        )
    cursor, seen = None, []
    while True:
        page = sdk.catalog.scan(CatalogScanRequest(collection="imagery", cursor=cursor))
        seen.extend(record.id for record in page.items)
        assert all(record.geometry is None for record in page.items)
        cursor = page.next_cursor
        if cursor is None:
            break
    assert seen == [f"scene-{index:04d}" for index in range(701)]


def _sentinel_manifest() -> CatalogMediaManifestDraft:
    return CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/product.SAFE",
        assets=(
            CatalogMediaAssetDraft(
                id="vv",
                label="VV polarization",
                roles=("inspection",),
                relative_path="measurement/scene-vv.tiff",
                media_type="image/tiff",
                byte_size=123,
            ),
        ),
        default_inspection_asset_id="vv",
    )


def test_discovery_is_typed_capability_based_and_non_secret(service_clients) -> None:
    http_client, sdk, _ = service_clients

    document = sdk.discover()

    assert document.service == "geonemo-services"
    assert document.api_version == "v1"
    assert document.trusted_network is True
    assert document.endpoints.api == "/v1"
    assert {capability.name for capability in document.capabilities} >= {
        "gkb",
        "catalog",
        "retrieval",
        "embedding",
        "status",
    }
    assert (
        next(
            capability for capability in document.capabilities if capability.name == "catalog"
        ).available
        is True
    )
    media_routes = next(
        capability.routes for capability in document.capabilities if capability.name == "media"
    )
    assert {
        "/v1/media/records/{collection}/{record_id}/inspect",
        "/v1/media/records/{collection}/{record_id}/preview",
        "/v1/media/records/{collection}/{record_id}/tiles/{z}/{x}/{y}",
        "/v1/media/records/{collection}/{record_id}/pixel",
        "/v1/media/records/{collection}/{record_id}/histogram",
        "/v1/media/records/{collection}/{record_id}/download",
        "/v1/media/records/{collection}/{record_id}/georeferenced-window",
    }.issubset(media_routes)

    raw = http_client.get("/v1/discovery")
    assert raw.status_code == 200
    serialized = raw.text.casefold()
    assert "postgresql://" not in serialized
    assert "milvus://" not in serialized
    assert "/var/lib/geonemo" not in serialized
    assert sdk.project_id == "contract-project"
    assert raw.headers["X-GeoNemo-Project-ID"] == "default"
    console_document = sdk.discover_console()
    assert console_document.environment == "isolated-development"
    assert console_document.environment_label == "Isolated development"
    assert console_document.server_identity == "geonemo-services-local"
    assert "server_identity" not in raw.json()
    assert "console" not in raw.json()["endpoints"]
    invalid_project = http_client.get(
        "/v1/discovery",
        headers={"X-GeoNemo-Project-ID": "bad/project"},
    )
    assert invalid_project.status_code == 400


def test_directory_ingest_streams_progress_and_skips_existing(service_clients) -> None:
    http_client, _sdk, _ = service_clients
    media_root = http_client.app.state.runtime.settings.media_roots[0]
    source = media_root / "incoming" / "scene.png"
    source.parent.mkdir()
    Image.new("RGB", (4, 3), "green").save(source)

    first = http_client.post(
        "/v1/catalog/ingest-directory",
        json={"path": "incoming", "batch_size": 1, "replace_existing": False},
    )
    assert first.status_code == 200
    assert '"type": "progress"' in first.text
    assert '"upserted": 1' in first.text
    assert str(media_root) not in first.text

    second = http_client.post(
        "/v1/catalog/ingest-directory",
        json={"path": "incoming", "batch_size": 1, "replace_existing": False},
    )
    assert second.status_code == 200
    assert '"skipped_existing": 1' in second.text


def test_gkb_search_created_sort_and_bidirectional_cursor_contract(service_clients) -> None:
    http_client, sdk, _ = service_clients
    for index in (1, 2, 3):
        artifact = KnowledgeArtifact.from_draft(
            ArtifactDraft(
                artifact_id=f"gkb_contract_page_{index}",
                kind="observation",
                title=f"Page {index}",
                summary="Cursor fixture.",
                source=Source("contract-test", "1"),
                confidence=0.9,
                finding="A bounded page fixture.",
                project_id="contract-project",
                created_at=datetime(2026, 8, index, tzinfo=UTC),
                valid_time={"from": "2026-07-01T00:00:00Z", "to": "2026-07-31T00:00:00Z"},
            )
        )
        sdk.gkb.contribute_artifact(artifact, idempotency_key=f"gkb-page-{index}")

    body = {
        "project_id": "contract-project",
        "created_from": "2026-08-02T00:00:00Z",
        "when_from": "2026-07-15T00:00:00Z",
        "when_to": "2026-07-16T00:00:00Z",
        "sort": "created_asc",
        "limit": 1,
    }
    first = http_client.post("/v1/gkb/search-page", json=body)
    assert first.status_code == 200
    first_payload = first.json()
    assert first_payload["hits"][0]["artifact_id"] == "gkb_contract_page_2"
    assert first_payload["previous_cursor"] is None
    assert first_payload["next_cursor"]
    assert first_payload["complete"] is True

    second = http_client.post(
        "/v1/gkb/search-page",
        json={**body, "cursor": first_payload["next_cursor"]},
    )
    assert second.status_code == 200
    second_payload = second.json()
    assert second_payload["hits"][0]["artifact_id"] == "gkb_contract_page_3"
    assert second_payload["previous_cursor"] is not None


def _media_record(record_id: str, source: str) -> SpatialRecord:
    return SpatialRecord(
        source_id=record_id,
        collection="imagery",
        payload={"source_locator": source, "source_id": record_id},
        source_locator=source,
    )


def test_media_gateway_is_disabled_by_default(service_clients) -> None:
    http_client, _sdk, _ = service_clients
    response = http_client.get("/v1/media/records/imagery/missing/inspect")
    assert response.status_code == 404
    assert response.json()["detail"] == "media capability is disabled"


def test_media_inspection_reports_resolver_failure_as_unsupported(
    service_clients,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    media_root = runtime.settings.media_roots[0]
    image_path = media_root / "resolver-failure.png"
    Image.new("L", (8, 8), 1).save(image_path)
    runtime.settings.media_gateway_enabled = True
    runtime.spatial_catalog.upsert_many([_media_record("resolver-failure", str(image_path))])
    monkeypatch.setattr(
        media_service_module,
        "resolve_raster_georeferencing",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("broken GCPs")),
    )

    response = http_client.get("/v1/media/records/imagery/resolver-failure/inspect")

    assert response.status_code == 200
    assert response.json()["georeferencing"] == {
        "status": "unsupported",
        "method": "unsupported",
        "crs": None,
        "reason": "raster georeferencing could not be resolved",
    }


def test_media_gateway_bounds_authoritative_local_records(service_clients, tmp_path) -> None:
    image_module = pytest.importorskip("PIL.Image")
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    media_root = runtime.settings.media_roots[0]
    image_path = media_root / "fixture.png"
    image_module.new("RGB", (32, 24), (12, 80, 20)).save(image_path)
    wide_path = media_root / "wide.png"
    image_module.new("RGB", (1024, 256), (20, 40, 120)).save(wide_path)
    product_root = media_root / "replacement-products"
    product_root.mkdir()
    relocated_path = product_root / "relocated.png"
    image_module.new("RGB", (16, 12), (60, 100, 140)).save(relocated_path)
    companion_path = product_root / "companion.png"
    image_module.new("RGB", (20, 14), (30, 90, 150)).save(companion_path)
    outside = tmp_path / "outside.png"
    image_module.new("RGB", (8, 8), (90, 20, 20)).save(outside)
    link = media_root / "outside-link.png"
    link.symlink_to(outside)
    vrt_path = media_root / "external.vrt"
    vrt_path.write_text("<VRTDataset rasterXSize='1' rasterYSize='1'/>", encoding="utf-8")
    runtime.settings.media_gateway_enabled = True
    runtime.settings.media_roots = [media_root]
    runtime.settings.media_product_roots = {"SOURCE_RGB": product_root}
    runtime.settings.media_preview_product_roots = {"COMPANION_RGB": product_root}
    runtime.settings.max_media_response_bytes = 100_000
    runtime.spatial_catalog.upsert_many(
        [
            _media_record("valid", str(image_path)),
            _media_record("quoted", quote(str(image_path), safe="")),
            _media_record("/storage/source/with/slashes.tif", str(image_path)),
            _media_record("wide", str(wide_path)),
            SpatialRecord(
                source_id="relocated",
                collection="imagery",
                payload={
                    "source_locator": "/storage/missing/source/relocated.png",
                    "source_id": "relocated",
                    "product": "SOURCE_RGB",
                },
                source_locator="/storage/missing/source/relocated.png",
            ),
            SpatialRecord(
                source_id="companion",
                collection="imagery",
                payload={
                    "source_locator": "/storage/missing/source/companion.png",
                    "source_id": "companion",
                    "product": "COMPANION_RGB",
                },
                source_locator="/storage/missing/source/companion.png",
            ),
            _media_record("outside", str(outside)),
            _media_record("symlink-outside", str(link)),
            _media_record("remote", "https://example.invalid/image.png"),
            _media_record("vrt", str(vrt_path)),
        ]
    )

    inspect = http_client.get("/v1/media/records/imagery/valid/inspect")
    assert inspect.status_code == 200
    assert inspect.json()["width"] == 32
    assert http_client.get("/v1/media/records/imagery/quoted/inspect").status_code == 200
    assert http_client.get("/v1/media/records/imagery/relocated/inspect").status_code == 200
    companion_preview = http_client.get("/v1/media/records/imagery/companion/preview")
    assert companion_preview.status_code == 200
    assert companion_preview.headers["x-geonemo-media-role"] == "companion"
    assert http_client.get("/v1/media/records/imagery/companion/inspect").status_code == 404
    assert http_client.get("/v1/media/records/imagery/companion/pixel?x=0&y=0").status_code == 404
    assert http_client.get("/v1/media/records/imagery/companion/download").status_code == 404
    encoded_id = encode_record_path_id("/storage/source/with/slashes.tif")
    encoded = http_client.get(f"/v1/media/records/imagery/{encoded_id}/inspect")
    assert encoded.status_code == 200
    assert encoded.json()["record_id"] == "/storage/source/with/slashes.tif"
    assert http_client.get("/v1/media/records/imagery/b64.!/inspect").status_code == 422
    valid_preview = http_client.get("/v1/media/records/imagery/valid/preview")
    assert valid_preview.headers["content-type"].startswith("image/jpeg")
    assert valid_preview.headers["x-geonemo-media-role"] == "source"
    assert http_client.get("/v1/media/records/imagery/valid/pixel", params={"x": 0, "y": 0}).json()[
        "value"
    ] == [12, 80, 20]
    assert (
        http_client.get(
            "/v1/media/records/imagery/valid/pixel", params={"x": 99, "y": 0}
        ).status_code
        == 422
    )
    assert (
        http_client.get(
            "/v1/media/records/imagery/valid/histogram", params={"bins": 300}
        ).status_code
        == 422
    )
    histogram = http_client.get(
        "/v1/media/records/imagery/valid/histogram", params={"bins": 16}
    ).json()
    assert histogram["value_kind"] == "native"
    assert histogram["channels"] == ["Band 1", "Band 2", "Band 3"]
    assert histogram["channel_names"] == ["Band 1", "Band 2", "Band 3"]
    assert histogram["bands"][0]["min"] == 12
    assert histogram["bands"][1]["min"] == 80
    wide_tile = http_client.get("/v1/media/records/imagery/wide/tiles/2/3/0")
    assert wide_tile.status_code == 200
    with image_module.open(BytesIO(wide_tile.content)) as tile:
        assert tile.size == (256, 256)
    assert http_client.get("/v1/media/records/imagery/wide/tiles/2/0/1").status_code == 404
    download = http_client.get(
        "/v1/media/records/imagery/valid/download", headers={"Range": "bytes=0-9"}
    )
    assert download.status_code == 206
    assert download.headers["content-disposition"] == 'attachment; filename="fixture.png"'
    assert (
        http_client.get(
            "/v1/media/records/imagery/valid/download", headers={"Range": "items=0-9"}
        ).status_code
        == 416
    )
    assert http_client.get("/v1/media/records/imagery/outside/inspect").status_code == 403
    assert http_client.get("/v1/media/records/imagery/symlink-outside/inspect").status_code == 403
    assert http_client.get("/v1/media/records/imagery/remote/inspect").status_code == 415
    assert http_client.get("/v1/media/records/imagery/vrt/inspect").status_code == 415
    runtime.settings.max_media_pixels = 100
    assert http_client.get("/v1/media/records/imagery/valid/preview").status_code == 413
    runtime.settings.max_media_pixels = 100_000_000
    runtime.settings.max_media_source_bytes = 1
    assert http_client.get("/v1/media/records/imagery/valid/inspect").status_code == 413
    runtime.settings.max_media_source_bytes = 100_000_000
    runtime.settings.max_media_response_bytes = 1
    assert http_client.get("/v1/media/records/imagery/valid/download").status_code == 413


def test_media_gateway_selects_zero_copy_manifest_assets(service_clients) -> None:
    image_module = pytest.importorskip("PIL.Image")
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    media_root = runtime.settings.media_roots[0]
    product = media_root / "sentinel" / "product.SAFE"
    (product / "preview").mkdir(parents=True)
    (product / "measurement").mkdir()
    quicklook = product / "preview" / "quick-look.png"
    vv = product / "measurement" / "scene-vv.tiff"
    vh = product / "measurement" / "scene-vh.tiff"
    linked = product / "measurement" / "linked-vh.tiff"
    changed = product / "measurement" / "changed-vh.tiff"
    image_module.new("RGB", (20, 10), (1, 2, 3)).save(quicklook)
    image_module.new("L", (32, 24), 12).save(vv)
    image_module.new("L", (16, 12), 24).save(vh)
    image_module.new("L", (8, 8), 30).save(changed)
    linked.symlink_to(vh)
    manifest = {
        "product_root": "sentinel/product.SAFE",
        "assets": [
            {
                "id": "quicklook",
                "label": "Quicklook",
                "roles": ["preview"],
                "relative_path": "preview/quick-look.png",
                "media_type": "image/png",
                "byte_size": quicklook.stat().st_size,
            },
            {
                "id": "vv",
                "label": "VV polarization",
                "roles": ["inspection"],
                "relative_path": "measurement/scene-vv.tiff",
                "media_type": "image/tiff",
                "byte_size": vv.stat().st_size,
                "polarization": "VV",
            },
            {
                "id": "vh",
                "label": "VH polarization",
                "roles": ["inspection"],
                "relative_path": "measurement/scene-vh.tiff",
                "media_type": "image/tiff",
                "byte_size": vh.stat().st_size,
                "polarization": "VH",
            },
            {
                "id": "linked",
                "label": "Unsafe linked asset",
                "roles": ["inspection"],
                "relative_path": "measurement/linked-vh.tiff",
                "media_type": "image/tiff",
                "byte_size": vh.stat().st_size,
            },
            {
                "id": "changed",
                "label": "Changed asset",
                "roles": ["inspection"],
                "relative_path": "measurement/changed-vh.tiff",
                "media_type": "image/tiff",
                "byte_size": changed.stat().st_size + 1,
            },
        ],
        "preview_asset_id": "quicklook",
        "default_inspection_asset_id": "vv",
    }
    runtime.settings.media_gateway_enabled = True
    runtime.spatial_catalog.upsert_many(
        [
            SpatialRecord(
                source_id="sentinel-product",
                collection="imagery",
                payload={
                    "source_id": "sentinel-product",
                    "source_locator": "sentinel://cdse/sentinel-product",
                    "_media_assets": manifest,
                },
                source_locator="sentinel://cdse/sentinel-product",
            ),
            SpatialRecord(
                source_id="sentinel-preview-only",
                collection="imagery",
                payload={
                    "source_id": "sentinel-preview-only",
                    "source_locator": "sentinel://cdse/sentinel-preview-only",
                    "_media_assets": {
                        "product_root": manifest["product_root"],
                        "assets": [manifest["assets"][0]],
                        "preview_asset_id": "quicklook",
                        "default_inspection_asset_id": None,
                    },
                },
                source_locator="sentinel://cdse/sentinel-preview-only",
            ),
        ]
    )
    original_files = sorted(
        (path.relative_to(media_root).as_posix(), path.lstat().st_size)
        for path in media_root.rglob("*")
    )
    original_service_state = sorted(
        (path.relative_to(runtime.settings.state_root).as_posix(), path.lstat().st_size)
        for path in runtime.settings.state_root.rglob("*")
    )

    preview = http_client.get("/v1/media/records/imagery/sentinel-product/preview")
    assert preview.status_code == 200
    assert preview.headers["x-geonemo-media-role"] == "manifest"
    assert preview.headers["x-geonemo-media-asset"] == "quicklook"
    assert (
        http_client.get("/v1/media/records/imagery/sentinel-preview-only/preview").status_code
        == 200
    )
    assert (
        http_client.get("/v1/media/records/imagery/sentinel-preview-only/inspect").status_code
        == 404
    )
    inspected = http_client.get("/v1/media/records/imagery/sentinel-product/inspect")
    assert inspected.status_code == 200
    body = inspected.json()
    assert body["contract_version"] == "2.0"
    assert body["georeferencing"]["status"] == "unsupported"
    assert body["selected_asset_id"] == "vv"
    assert body["preview_asset_id"] == "quicklook"
    assert body["width"] == 32
    assert [asset["id"] for asset in body["assets"]] == [
        "quicklook",
        "vv",
        "vh",
        "linked",
        "changed",
    ]
    assert all(
        "relative_path" not in asset and "georeferencing_annotation_path" not in asset
        for asset in body["assets"]
    )
    alternate = http_client.get(
        "/v1/media/records/imagery/sentinel-product/inspect", params={"asset": "vh"}
    )
    assert alternate.status_code == 200
    assert alternate.json()["width"] == 16
    assert http_client.get(
        "/v1/media/records/imagery/sentinel-product/pixel",
        params={"asset": "vh", "x": 0, "y": 0},
    ).json()["value"] == [24]
    assert (
        http_client.get(
            "/v1/media/records/imagery/sentinel-product/tiles/0/0/0",
            params={"asset": "vh"},
        ).status_code
        == 200
    )
    assert (
        http_client.get(
            "/v1/media/records/imagery/sentinel-product/histogram",
            params={"asset": "vh", "bins": 8},
        ).status_code
        == 200
    )
    assert (
        http_client.get(
            "/v1/media/records/imagery/sentinel-product/inspect", params={"asset": "missing"}
        ).status_code
        == 404
    )
    assert (
        http_client.get(
            "/v1/media/records/imagery/sentinel-product/inspect", params={"asset": "quicklook"}
        ).status_code
        == 404
    )
    assert (
        http_client.get(
            "/v1/media/records/imagery/sentinel-product/inspect", params={"asset": "linked"}
        ).status_code
        == 403
    )
    assert (
        http_client.get(
            "/v1/media/records/imagery/sentinel-product/inspect", params={"asset": "changed"}
        ).status_code
        == 409
    )
    runtime.settings.media_roots = [media_root, media_root]
    assert http_client.get("/v1/media/records/imagery/sentinel-product/inspect").status_code == 409
    runtime.settings.media_roots = [media_root]
    runtime.settings.max_media_source_bytes = 1
    assert inspected.status_code == 200
    runtime.settings.max_manifest_media_source_bytes = 1
    assert http_client.get("/v1/media/records/imagery/sentinel-product/inspect").status_code == 413
    raw_range = http_client.get(
        "/v1/media/records/imagery/sentinel-product/download",
        params={"asset": "vh"},
        headers={"Range": "bytes=0-9"},
    )
    assert raw_range.status_code == 206
    runtime.settings.max_manifest_media_download_bytes = 5
    assert (
        http_client.get(
            "/v1/media/records/imagery/sentinel-product/download",
            params={"asset": "vh"},
            headers={"Range": "bytes=0-1"},
        ).status_code
        == 413
    )
    runtime.settings.max_manifest_media_download_bytes = 2 * 1024**3
    runtime.settings.max_manifest_media_source_bytes = 2 * 1024**3
    runtime.settings.max_manifest_media_pixels = 1
    runtime.settings.max_manifest_media_pixels = 1_000_000_000
    runtime.settings.max_media_source_bytes = 100_000_000
    runtime.settings.max_media_pixels = 1
    assert http_client.get("/v1/media/records/imagery/sentinel-product/preview").status_code == 413
    runtime.settings.max_media_pixels = 100_000_000
    runtime.settings.max_media_response_bytes = 1
    download = http_client.get(
        "/v1/media/records/imagery/sentinel-product/download",
        params={"asset": "vh"},
        headers={"Range": "bytes=0-9"},
    )
    assert download.status_code == 206
    assert download.content == vh.read_bytes()[:10]
    assert download.headers["x-geonemo-media-asset"] == "vh"
    assert (
        sorted(
            (path.relative_to(media_root).as_posix(), path.lstat().st_size)
            for path in media_root.rglob("*")
        )
        == original_files
    )
    assert (
        sorted(
            (path.relative_to(runtime.settings.state_root).as_posix(), path.lstat().st_size)
            for path in runtime.settings.state_root.rglob("*")
        )
        == original_service_state
    )


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def complete_safe_product(runtime, inventory: str) -> dict[str, Any]:
    """Catalog a complete Sentinel-1 SAFE product whose manifest lists download-only files.

    Returns the product's files by asset ID. The toolkit serves the files; the Sentinel
    pack's tests (packs/sentinel/tests/test_sentinel_media_api.py) use the same product for
    its manifest pages and SAFE headers.
    """
    product = runtime.settings.media_roots[0] / "sentinel" / "complete.SAFE"
    (product / "annotation" / "calibration").mkdir(parents=True)
    (product / "measurement").mkdir()
    (product / "support").mkdir()
    paths = {
        "annotation-vv": product / "annotation" / "scene-vv.xml",
        "annotation-vh": product / "annotation" / "scene-vh.xml",
        "calibration-vv": product / "annotation" / "calibration" / "calibration-vv.xml",
        "calibration-vh": product / "annotation" / "calibration" / "calibration-vh.xml",
        "noise-vv": product / "annotation" / "calibration" / "noise-vv.xml",
        "noise-vh": product / "annotation" / "calibration" / "noise-vh.xml",
        "manifest": product / "manifest.safe",
        "measurement-vv": product / "measurement" / "scene-vv.tiff",
        "measurement-vh": product / "measurement" / "scene-vh.tiff",
        "empty": product / "support" / "empty.txt",
    }
    for key, path in paths.items():
        if key.startswith(("annotation-", "calibration-", "noise-")):
            path.write_bytes(f"<{key}/>".encode())
    paths["manifest"].write_bytes(b"<manifest/>")
    Image.new("I;16", (8, 8), 42).save(paths["measurement-vv"], format="TIFF")
    Image.new("I;16", (8, 8), 24).save(paths["measurement-vh"], format="TIFF")
    paths["empty"].write_bytes(b"")

    def support_asset(asset_id, relative_path, role, polarization):
        path = paths[asset_id]
        return {
            "id": asset_id,
            "label": path.name,
            "roles": ["download"],
            "relative_path": relative_path,
            "semantic_role": role,
            "media_type": "application/xml",
            "byte_size": path.stat().st_size,
            "sha256": _sha256(path),
            "polarization": polarization,
        }

    assets = [
        support_asset("annotation-vv", "annotation/scene-vv.xml", "annotation", "VV"),
        support_asset("annotation-vh", "annotation/scene-vh.xml", "annotation", "VH"),
        support_asset(
            "calibration-vv", "annotation/calibration/calibration-vv.xml", "calibration", "VV"
        ),
        support_asset(
            "calibration-vh", "annotation/calibration/calibration-vh.xml", "calibration", "VH"
        ),
        support_asset("noise-vv", "annotation/calibration/noise-vv.xml", "noise", "VV"),
        support_asset("noise-vh", "annotation/calibration/noise-vh.xml", "noise", "VH"),
        {
            "id": "empty-support",
            "label": "empty.txt",
            "roles": ["download"],
            "relative_path": "support/empty.txt",
            "semantic_role": "support",
            "media_type": "text/plain",
            "byte_size": 0,
            "sha256": _sha256(paths["empty"]),
        },
        {
            "id": "manifest",
            "label": "manifest.safe",
            "roles": ["download"],
            "relative_path": "manifest.safe",
            "semantic_role": "manifest",
            "media_type": "application/xml",
            "byte_size": paths["manifest"].stat().st_size,
            "sha256": _sha256(paths["manifest"]),
        },
        {
            "id": "measurement-vv",
            "label": "VV polarization",
            "roles": ["inspection", "download"],
            "relative_path": "measurement/scene-vv.tiff",
            "semantic_role": "measurement",
            "media_type": "image/tiff",
            "byte_size": paths["measurement-vv"].stat().st_size,
            "sha256": _sha256(paths["measurement-vv"]),
            "polarization": "VV",
        },
        {
            "id": "measurement-vh",
            "label": "VH polarization",
            "roles": ["inspection", "download"],
            "relative_path": "measurement/scene-vh.tiff",
            "semantic_role": "measurement",
            "media_type": "image/tiff",
            "byte_size": paths["measurement-vh"].stat().st_size,
            "sha256": _sha256(paths["measurement-vh"]),
            "polarization": "VH",
        },
    ]
    total = sum(asset["byte_size"] for asset in assets)
    manifest = {
        "contract_version": "2.1",
        "product_root": "sentinel/complete.SAFE",
        "assets": assets,
        "default_inspection_asset_id": "measurement-vv",
        "canonical_safe_name": "complete.SAFE",
        "product_type": "Sentinel-1 GRD",
        "completeness": "complete-safe",
        "inventory_sha256": inventory,
        "tree_sha256": "cd" * 32,
        "total_byte_size": total,
    }
    runtime.spatial_catalog.upsert_many(
        [
            SpatialRecord(
                source_id="complete-product",
                collection="imagery",
                payload={"source_id": "complete-product", "_media_assets": manifest},
            )
        ]
    )

    return paths


@needs_safe_checks
def test_manifest_assets_download_only_with_their_digests(service_clients) -> None:
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    runtime.settings.media_gateway_enabled = True
    paths = complete_safe_product(runtime, "ab" * 32)

    assert (
        http_client.get(
            "/v1/media/records/imagery/complete-product/inspect",
            params={"asset": "annotation-vv"},
        ).status_code
        == 404
    )
    runtime.settings.max_manifest_media_download_bytes = 5
    download = http_client.get(
        "/v1/media/records/imagery/complete-product/download",
        params={"asset": "annotation-vv"},
        headers={"Range": "bytes=0-4"},
    )
    assert download.status_code == 206
    assert download.content == b"<anno"
    assert download.headers["content-type"].startswith("application/xml")
    assert download.headers["x-geonemo-asset-sha256"] == _sha256(paths["annotation-vv"])
    assert download.headers["etag"] == f'"{_sha256(paths["annotation-vv"])}"'
    empty = http_client.get(
        "/v1/media/records/imagery/complete-product/download",
        params={"asset": "empty-support"},
    )
    assert empty.status_code == 200
    assert empty.content == b""
    assert (
        http_client.get(
            "/v1/media/records/imagery/complete-product/download",
            params={"asset": "annotation-vv"},
        ).status_code
        == 413
    )
    paths["annotation-vv"].write_bytes(b"X" * paths["annotation-vv"].stat().st_size)
    assert (
        http_client.get(
            "/v1/media/records/imagery/complete-product/download",
            params={"asset": "annotation-vv"},
            headers={"Range": "bytes=0-1"},
        ).status_code
        == 409
    )


def test_catalog_ingest_keeps_media_private_without_model_execution(service_clients) -> None:
    http_client, sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    manifest = _sentinel_manifest()

    def forbidden(*_args, **_kwargs):
        pytest.fail("catalog registration must not invoke a model")

    runtime.embedding_service = SimpleNamespace(resolve=forbidden, snapshot=forbidden)

    request = CatalogIngestRequest(
        collection="imagery",
        records=(CatalogRecordDraft(id="sentinel-private", media=manifest),),
    )
    receipt = sdk.catalog.ingest(
        request,
        idempotency_key="sentinel-private-media",
    )
    unchanged = sdk.catalog.ingest(
        request,
        idempotency_key="sentinel-private-media-unchanged",
    )

    assert receipt.persisted == 1
    assert unchanged.persisted == 1
    assert receipt.warnings == ()
    stored = runtime.spatial_catalog.get_records(["sentinel-private"])[0]
    assert stored.payload["_media_assets"]["default_inspection_asset_id"] == "vv"
    assert "vector_status" not in stored.payload
    public = sdk.catalog.get_records(
        CatalogRecordBatchRequest(collection="imagery", ids=("sentinel-private",))
    ).items[0]
    assert "_media_assets" not in public.metadata


def test_s2_jp2_asset_routes_are_windowed_and_zero_write(service_clients) -> None:
    numpy = pytest.importorskip("numpy")
    rasterio = pytest.importorskip("rasterio")
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    media_root = runtime.settings.media_roots[0]
    product = media_root / "sentinel" / "s2-product.SAFE"
    product.mkdir(parents=True)
    quicklook = product / "s2-product-ql.jpg"
    Image.new("RGB", (32, 16), (10, 30, 50)).save(quicklook)
    jp2 = product / "GRANULE" / "G1" / "IMG_DATA" / "R20m" / "G1_TCI_20m.jp2"
    jp2.parent.mkdir(parents=True)
    try:
        with rasterio.open(
            jp2,
            "w",
            driver="JP2OpenJPEG",
            width=128,
            height=128,
            count=3,
            dtype="uint16",
        ) as dataset:
            values = numpy.arange(128 * 128, dtype=numpy.uint16).reshape((128, 128))
            dataset.write(numpy.stack((values, values + 1, values + 2)))
    except Exception as exc:  # pragma: no cover - depends on the GDAL build
        pytest.skip(f"JP2OpenJPEG writer is unavailable: {exc}")
    manifest = {
        "product_root": "sentinel/s2-product.SAFE",
        "assets": [
            {
                "id": "quicklook",
                "label": "Quicklook",
                "roles": ["preview"],
                "relative_path": "s2-product-ql.jpg",
                "media_type": "image/jpeg",
                "byte_size": quicklook.stat().st_size,
            },
            {
                "id": "tci-20m",
                "label": "True color 20 m",
                "roles": ["inspection"],
                "relative_path": "GRANULE/G1/IMG_DATA/R20m/G1_TCI_20m.jp2",
                "media_type": "image/jp2",
                "byte_size": jp2.stat().st_size,
                "resolution_m": 20,
            },
        ],
        "preview_asset_id": "quicklook",
        "default_inspection_asset_id": "tci-20m",
    }
    runtime.settings.media_gateway_enabled = True
    runtime.spatial_catalog.upsert_many(
        [
            SpatialRecord(
                source_id="s2-product",
                collection="imagery",
                payload={"source_id": "s2-product", "_media_assets": manifest},
            )
        ]
    )
    before = sorted(
        (path.relative_to(media_root).as_posix(), path.lstat().st_size)
        for path in media_root.rglob("*")
    )

    assert http_client.get("/v1/media/records/imagery/s2-product/preview").status_code == 200
    inspection = http_client.get(
        "/v1/media/records/imagery/s2-product/inspect", params={"asset": "tci-20m"}
    )
    assert inspection.status_code == 200
    assert inspection.json()["format"] == "JP2OpenJPEG"
    assert (
        http_client.get(
            "/v1/media/records/imagery/s2-product/tiles/0/0/0",
            params={"asset": "tci-20m"},
        ).status_code
        == 200
    )
    assert (
        http_client.get(
            "/v1/media/records/imagery/s2-product/pixel",
            params={"asset": "tci-20m", "x": 2, "y": 3},
        ).status_code
        == 200
    )
    assert (
        http_client.get(
            "/v1/media/records/imagery/s2-product/histogram",
            params={"asset": "tci-20m", "bins": 8},
        ).status_code
        == 200
    )
    jp2_download = http_client.get(
        "/v1/media/records/imagery/s2-product/download",
        params={"asset": "tci-20m"},
        headers={"Range": "bytes=0-9"},
    )
    assert jp2_download.status_code == 206
    assert jp2_download.headers["content-type"] == "image/jp2"
    assert jp2_download.headers["x-geonemo-media-role"] == "manifest"
    assert jp2_download.headers["x-geonemo-media-asset"] == "tci-20m"
    assert (
        sorted(
            (path.relative_to(media_root).as_posix(), path.lstat().st_size)
            for path in media_root.rglob("*")
        )
        == before
    )


def test_gkb_validate_commit_get_query_and_idempotency(service_clients) -> None:
    http_client, sdk, _ = service_clients
    artifact = _artifact(artifact_id="gkb_contract_001")

    validation = sdk.gkb.validate(artifact)
    assert validation.valid is True
    assert validation.errors == ()
    assert validation.artifact_id == artifact.artifact_id
    assert validation.content_hash == artifact.content_hash
    invalid = sdk.gkb.validate("not canonical Markdown")
    assert invalid.valid is False
    assert invalid.errors

    invalid_key = http_client.post(
        "/v1/gkb/artifacts",
        headers={"Idempotency-Key": "gkb contract key"},
        json={"markdown": artifact.markdown},
    )
    assert invalid_key.status_code == 400
    invalid_bbox = http_client.post(
        "/v1/gkb/query",
        json={"bbox": [181.0, -10.0, 182.0, 10.0]},
    )
    assert invalid_bbox.status_code == 422
    reversed_time = http_client.post(
        "/v1/gkb/query",
        json={
            "when_from": "2026-08-16T00:00:00Z",
            "when_to": "2026-08-15T00:00:00Z",
        },
    )
    assert reversed_time.status_code == 422

    first = sdk.gkb.contribute_artifact(artifact, idempotency_key="gkb-contract-001")
    replay = sdk.gkb.contribute_artifact(artifact, idempotency_key="gkb-contract-001")
    assert first.artifact_id == artifact.artifact_id
    assert first.artifact_uri == f"gkb://artifact/{artifact.artifact_id}"
    assert first.content_hash == artifact.content_hash
    assert first.duplicate is False
    assert replay.artifact_id == first.artifact_id
    assert replay.content_hash == first.content_hash
    assert replay.duplicate is True

    fetched = sdk.gkb.get(artifact.artifact_id)
    assert fetched == artifact
    assert sdk.gkb.get("gkb_missing_001") is None

    result = sdk.gkb.query(
        ArtifactQuery(text="coast changed", project_id="contract-project", limit=5)
    )
    assert result.access_path == "filesystem_fallback"
    assert [hit.artifact_id for hit in result.hits] == [artifact.artifact_id]
    assert result.hits[0].artifact_uri == f"gkb://artifact/{artifact.artifact_id}"
    assert result.hits[0].markdown == artifact.markdown

    for response in (
        http_client.get(f"/v1/gkb/artifacts/{artifact.artifact_id}"),
        http_client.post(
            "/v1/gkb/query",
            json={"project_id": "contract-project", "limit": 5},
        ),
    ):
        assert response.status_code == 200
        serialized = response.text
        assert "physical_locator" not in serialized
        assert "file://" not in serialized
        assert str(http_client.app.state.runtime.settings.gkb_root) not in serialized

    conflicting = _artifact(artifact_id="gkb_contract_002", title="Other finding")
    with pytest.raises(ServicesConflictError):
        sdk.gkb.contribute_artifact(conflicting, idempotency_key="gkb-contract-001")


def test_public_requests_are_bounded_and_backend_errors_are_sanitized(
    service_clients,
) -> None:
    http_client, _, _ = service_clients
    runtime = http_client.app.state.runtime
    captured: list[BaseException] = []
    runtime.error_reporter.capture = lambda error, **_kwargs: captured.append(error)

    class _HostileReader:
        def search(self, _query):
            raise ValueError("database failed at /srv/private/gkb/secret.md")

    original_reader = runtime.knowledge_reader
    runtime.knowledge_reader = _HostileReader()
    hostile = http_client.post("/v1/gkb/query", json={"text": "coast"})
    runtime.knowledge_reader = original_reader

    assert hostile.status_code == 422
    assert hostile.json() == {"detail": "invalid GKB query"}
    assert "/srv/private" not in hostile.text
    assert captured and "/srv/private" in str(captured[-1])

    assert (
        http_client.post(
            "/v1/gkb/query",
            json={"text": "x" * 16_385},
        ).status_code
        == 422
    )
    assert (
        http_client.post(
            "/v1/catalog/ingest",
            headers={"Idempotency-Key": "bounded-metadata"},
            json={
                "collection": "imagery",
                "records": [{"id": "oversized", "metadata": {str(i): i for i in range(4_097)}}],
            },
        ).status_code
        == 422
    )


def test_disabled_gkb_is_not_advertised_or_exposed(service_clients) -> None:
    http_client, _, _ = service_clients
    runtime = http_client.app.state.runtime
    runtime.settings.gkb_enabled = False
    discovery = http_client.get("/v1/discovery").json()
    capabilities = {item["name"]: item for item in discovery["capabilities"]}
    assert capabilities["gkb"]["available"] is False
    assert http_client.post("/v1/gkb/query", json={}).status_code == 503
    assert http_client.get("/v1/gkb/extension-schemas").status_code == 503


def test_catalog_only_collection_is_discovered_after_runtime_restart(service_clients) -> None:
    http_client, _, _ = service_clients
    runtime = http_client.app.state.runtime
    default_catalog = runtime.spatial_catalog
    catalog_lookups: list[str] = []

    def authoritative_counts(*, limit: int = 64, after: str = "") -> dict[str, int]:
        # One more than the page, so the listing knows whether more follow.
        assert (limit, after) == (65, "")
        return {"catalog-only-collection": 592}

    def tracked_catalog(collection: str):
        catalog_lookups.append(collection)
        return default_catalog

    runtime._catalogs = {"imagery": default_catalog}
    runtime.spatial_catalog.collection_counts = authoritative_counts
    runtime.catalog_for_collection = tracked_catalog

    response = list_collections(runtime)

    collections = {item.name: item.model_dump(mode="json") for item in response.items}
    assert "catalog-only-collection" not in catalog_lookups
    assert collections["catalog-only-collection"] == {
        "name": "catalog-only-collection",
        "record_count": 592,
        "status": "ready",
        "metadata": {},
    }


def test_layer_collections_are_listed_without_entering_the_catalog_cache(
    service_clients,
) -> None:
    from types import SimpleNamespace

    from geonemo.core.access.context import current_principal
    from geonemo.core.access.security import Principal

    http_client, _, _ = service_clients
    runtime = http_client.app.state.runtime
    default_catalog = runtime.spatial_catalog
    catalog_lookups: list[str] = []

    def tracked_catalog(collection: str):
        catalog_lookups.append(collection)
        return default_catalog

    def layer_collections(principal, *, after, limit):
        return [SimpleNamespace(id="layer-notes"), SimpleNamespace(id="imagery")], None

    runtime._catalogs = {"imagery": default_catalog}
    runtime.spatial_catalog.collection_counts = lambda **kw: {}
    runtime.catalog_for_collection = tracked_catalog
    runtime.layer_service = SimpleNamespace(storage=SimpleNamespace(collections=layer_collections))
    token = current_principal.set(Principal("alice", frozenset({"services:read"})))
    try:
        items = {item.name: item for item in list_collections(runtime).items}
        assert items["layer-notes"].status == "ready"
        assert "layer-notes" not in catalog_lookups
        assert runtime.catalog_collections() == {"imagery"}

        def unavailable(principal, *, after, limit):
            raise RuntimeError("layer registry is unavailable")

        runtime.layer_service.storage.collections = unavailable
        assert "imagery" in {item.name for item in list_collections(runtime).items}
    finally:
        current_principal.reset(token)
        runtime.layer_service = None


def test_workload_layer_collections_follow_registry_continuations(service_clients) -> None:
    from types import SimpleNamespace

    from geonemo.client.layers import CollectionCreate
    from geonemo.core.access.context import current_principal
    from geonemo.core.access.security import Principal
    from geonemo.knowledge.collection_layers.storage import LayerStorage
    from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry

    http_client, _, _ = service_clients
    runtime = http_client.app.state.runtime
    owner = Principal("alice", frozenset({"services:read", "tools:execute"}))
    storage = LayerStorage(MemoryRegistry())
    # More unauthorized rows than one registry page precede the granted collection.
    for index in range(150):
        storage.create_collection(owner, CollectionCreate(id=f"a-{index:03}", name="Other"))
    storage.create_collection(owner, CollectionCreate(id="z-granted", name="Granted"))
    pages = []
    collections = storage.collections

    def tracked(principal, *, after, limit):
        pages.append(after)
        return collections(principal, after=after, limit=limit)

    runtime.layer_service = SimpleNamespace(storage=SimpleNamespace(collections=tracked))
    workload = Principal(
        "agent",
        frozenset({"services:read"}),
        deployment_id="deployment",
        grant={"collections": ["z-granted"]},
    )
    token = current_principal.set(workload)
    try:
        names = {item.name for item in list_collections(runtime).items}
    finally:
        current_principal.reset(token)
        runtime.layer_service = None
    assert "z-granted" in names
    assert not any(name.startswith("a-") for name in names)
    assert len(pages) == 2 and pages[0] == ""


def test_cors_exposes_layer_record_revision_header(service_clients) -> None:
    http_client, _, _ = service_clients
    response = http_client.get("/v1/discovery", headers={"Origin": "http://testserver"})
    exposed = {
        value.strip().lower()
        for value in response.headers["access-control-expose-headers"].split(",")
    }
    assert "x-geonemo-record-revision" in exposed


def test_catalog_responses_do_not_disclose_host_filesystem_paths(service_clients) -> None:
    _, sdk, _ = service_clients
    sdk.catalog.ingest(
        CatalogIngestRequest(
            collection="imagery",
            records=(
                CatalogRecordDraft(
                    id="local-scene",
                    source_uri="file:///storage/private/customer/local-scene.tif",
                    metadata={
                        "platform": "synthetic",
                        "path": "/storage/private/customer/local-scene.tif",
                        "raster": "/storage/private/customer/local-scene.tif",
                        "source_path": "/storage/private/customer/local-scene.tif",
                        "nested": {
                            "evidence": "/storage/private/customer/evidence.json",
                            "safe": "retained",
                        },
                    },
                ),
                CatalogRecordDraft(
                    id="signed-remote-scene",
                    source_uri="https://media.example.test/scene.tif?token=secret",
                ),
            ),
        )
    )

    records = sdk.catalog.get_records(
        CatalogRecordBatchRequest(
            collection="imagery",
            ids=("local-scene", "signed-remote-scene"),
        )
    )
    by_id = {record.id: record for record in records.items}
    assert by_id["local-scene"].source_uri == "catalog://imagery/local-scene"
    assert by_id["signed-remote-scene"].source_uri == ("catalog://imagery/signed-remote-scene")
    assert by_id["local-scene"].metadata["platform"] == "synthetic"
    assert not {"path", "raster", "source_path"} & by_id["local-scene"].metadata.keys()
    assert by_id["local-scene"].metadata["nested"] == {"safe": "retained"}
    assert "/storage/" not in records.model_dump_json()
    assert "token=secret" not in records.model_dump_json()


def test_catalog_ingest_rejects_nul_before_any_storage_write(service_clients) -> None:
    http_client, _, _ = service_clients
    runtime = http_client.app.state.runtime

    response = http_client.post(
        "/v1/catalog/ingest",
        headers={"Idempotency-Key": "invalid-nul"},
        json={
            "collection": "imagery",
            "records": [
                {
                    "id": "invalid-nul",
                    "metadata": {"platform": "bad\0value"},
                }
            ],
        },
    )

    assert response.status_code == 422
    assert runtime.spatial_catalog.count() == 0


def test_openapi_exposes_no_destructive_or_administration_routes(service_clients) -> None:
    http_client, _, _ = service_clients
    response = http_client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]

    forbidden_segments = {
        "admin",
        "backup",
        "compact",
        "delete",
        "migrate",
        "reconcile",
        "reset",
        "restore",
    }
    for path, operations in paths.items():
        assert not forbidden_segments.intersection(path.casefold().replace("-", "/").split("/"))
        # Owner metadata removal never deletes catalog, vectors, reports, or credentials.
        assert "delete" not in operations or path in {
            "/v1/auth/tokens/{token_id}",
            "/v1/embedding-setups/{setup_id}",
        }

    assert "/v1/gkb/artifacts" in paths
    assert "/v1/catalog/ingest" in paths
    assert "/v1/retrieval/search" in paths
    assert "/v1/discovery" in paths


_REQUESTED_SAFE = "S2A_MSIL2A_20260807T065321_N0512_R020_T39RZH_20260807T120617.SAFE"


@pytest.mark.parametrize(
    "query",
    [
        {"text": _REQUESTED_SAFE},
        {"text": "  " + _REQUESTED_SAFE + "  "},
        {"filters": {"filename": _REQUESTED_SAFE}},
        {"text": _REQUESTED_SAFE, "filters": {"filename": _REQUESTED_SAFE}},
    ],
)
def test_catalog_filename_lookup_uses_factual_records_without_embeddings(service_clients, query):
    http, sdk, _ = service_clients
    runtime = http.app.state.runtime
    for record_id, filename in [
        ("exact-source", _REQUESTED_SAFE),
        ("neighbor", "S2C_MSIL2A_20260814T071621_N0512_R006_T39RVM_20260814T105818.SAFE"),
    ]:
        runtime.spatial_catalog.replace_many(
            [
                SpatialRecord(
                    collection="imagery",
                    source_id=record_id,
                    payload={"filename": filename},
                )
            ]
        )
    runtime.embedding_service = SimpleNamespace(
        resolve=lambda *_args, **_kwargs: pytest.fail("filename lookup invoked a model"),
        snapshot=lambda *_args, **_kwargs: pytest.fail("filename lookup invoked a model"),
    )
    page = sdk.catalog.search_page(CatalogSearchRequest(collection="imagery", **query))
    assert page.total == 1
    assert [item.id for item in page.items] == ["exact-source"]
    assert page.items[0].score is None
    assert page.next_cursor is None
    exact = sdk.catalog.get_record("imagery", page.items[0].id)
    assert exact.metadata["filename"] == _REQUESTED_SAFE


def test_catalog_exact_filename_preserves_filters_time_geometry_and_ambiguous_ids(service_clients):
    http, sdk, _ = service_clients
    runtime = http.app.state.runtime
    acquired = datetime(2026, 8, 7, 6, 53, 21, 24000, tzinfo=UTC)
    geometry = {"type": "Polygon", "coordinates": [[[55, 25], [56, 25], [56, 26], [55, 25]]]}
    for i, platform, footprint in [
        (0, "sentinel-2a", geometry),
        (1, "sentinel-2a", geometry),
        (2, "sentinel-2c", geometry),
        (3, "sentinel-2a", None),
    ]:
        runtime.spatial_catalog.replace_many(
            [
                SpatialRecord(
                    collection="imagery",
                    source_id=f"source-{i}",
                    payload={"filename": _REQUESTED_SAFE},
                    platform=platform,
                    acquired_start=acquired,
                    acquired_end=acquired,
                    footprint=footprint,
                )
            ]
        )
    runtime.embedding_service = SimpleNamespace(
        resolve=lambda *_args, **_kwargs: pytest.fail("filename lookup invoked a model"),
        snapshot=lambda *_args, **_kwargs: pytest.fail("filename lookup invoked a model"),
    )
    query = dict(
        collection="imagery",
        filters={"filename": _REQUESTED_SAFE, "platform": "sentinel-2a"},
        when_from="2026-08-07T00:00:00Z",
        when_to="2026-08-08T00:00:00Z",
        bbox=[55, 25, 56, 26],
        limit=1,
    )
    first = sdk.catalog.search_page(CatalogSearchRequest(**query))
    second = sdk.catalog.search_page(CatalogSearchRequest(**query, cursor=first.next_cursor))
    assert first.total == second.total == 2
    assert first.next_cursor is not None and second.next_cursor is None
    assert {item.id for item in first.items + second.items} == {"source-0", "source-1"}
    query["when_from"] = "2026-08-08T00:00:00Z"
    assert sdk.catalog.search_page(CatalogSearchRequest(**query)).total == 0


@pytest.mark.parametrize(
    "query",
    [
        {"text": "missing.SAFE"},
        {"filters": {"filename": "missing.SAFE"}},
        {"filters": {"filename": "SCENE.SAFE"}},
        {"filters": {"filename": "scene_%.SAFE"}},
    ],
)
def test_catalog_filename_miss_never_returns_semantic_neighbors(service_clients, query):
    http, sdk, _ = service_clients
    http.app.state.runtime.spatial_catalog.replace_many(
        [
            SpatialRecord(
                collection="imagery",
                source_id="neighbor",
                payload={"filename": "scene.SAFE"},
            )
        ]
    )
    http.app.state.runtime.embedding_service = SimpleNamespace(
        resolve=lambda *_args, **_kwargs: pytest.fail("filename miss invoked a model"),
        snapshot=lambda *_args, **_kwargs: pytest.fail("filename miss invoked a model"),
    )
    result = sdk.catalog.search_page(CatalogSearchRequest(collection="imagery", **query))
    assert result.total == 0 and result.items == () and result.next_cursor is None


@pytest.mark.parametrize(
    "filters,text",
    [
        ({"filename": {"contains": "scene"}}, None),
        ({"filename": ["scene.SAFE"]}, None),
        ({"filename": ""}, None),
        ({"filename": "/private/scene.SAFE"}, None),
        ({"filename": "scene.SAFE"}, "another.SAFE"),
        ({"filename": "scene.SAFE"}, "ships at sea"),
    ],
)
def test_catalog_invalid_filename_queries_are_errors_not_absence(service_clients, filters, text):
    http, _, _ = service_clients
    response = http.post(
        "/v1/catalog/search-page",
        json={
            "collection": "imagery",
            "filters": filters,
            "text": text,
        },
    )
    assert response.status_code == 422


def test_catalog_filename_lookup_failure_leaves_existence_unverified(service_clients, monkeypatch):
    http, _, _ = service_clients

    def unavailable(_query):
        raise ConnectionError("catalog connection unavailable")

    monkeypatch.setattr(http.app.state.runtime.spatial_catalog, "query_records", unavailable)
    response = http.post(
        "/v1/catalog/search-page",
        json={
            "collection": "imagery",
            "filters": {"filename": _REQUESTED_SAFE},
        },
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "catalog is unavailable"


def test_viewer_read_routes_and_sdk_share_compact_models(service_clients):
    from unittest.mock import Mock

    from geonemo.client.gkb import (
        GkbBrowseFreshness,
        GkbBrowsePage,
        GkbMapRequest,
        GkbTimelineOverview,
        GkbTimelineRequest,
    )

    http_client, sdk, _ = service_clients
    freshness = GkbBrowseFreshness(snapshot="offline", complete=True)
    browser = Mock()
    browser.map_page.return_value = GkbBrowsePage(
        access_path="postgres_projection",
        freshness=freshness,
    )
    browser.timeline_overview.return_value = GkbTimelineOverview(
        matching_count=163,
        freshness=freshness,
    )
    http_client.app.state.runtime.gkb_browser = browser
    assert sdk.gkb.map_page(GkbMapRequest(viewport_boxes=((0, 0, 1, 1),))).rows == ()
    assert sdk.gkb.timeline_overview(GkbTimelineRequest()).matching_count == 163
    assert browser.map_page.call_args.args[0].viewport_boxes == ((0, 0, 1, 1),)
    assert http_client.post("/v1/gkb/map-page", json={"viewport_boxes": []}).status_code == 422
    assert (
        http_client.post(
            "/v1/gkb/map-page",
            json={
                "viewport_boxes": [[0, 0, 1, 1]] * 3,
            },
        ).status_code
        == 422
    )
    assert (
        http_client.post("/v1/gkb/timeline-overview", json={"bucket_count": 201}).status_code == 422
    )
    assert (
        http_client.post(
            "/v1/gkb/timeline-overview",
            json={
                "range_from": "2026-10-02T00:00:00Z",
                "range_before": "2026-10-01T00:00:00Z",
            },
        ).status_code
        == 422
    )


def test_viewer_projection_unavailability_is_explicit(service_clients):
    http_client, _, _ = service_clients
    for route, body in [
        ("map-page", {"viewport_boxes": [[0, 0, 1, 1]]}),
        ("timeline-overview", {}),
    ]:
        response = http_client.post("/v1/gkb/" + route, json=body)
        assert response.status_code == 503
        assert "projection unavailable" in response.json()["detail"]


def test_media_relocation_applies_when_the_original_path_inside_a_root_is_gone(
    service_clients,
) -> None:
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    media_root = runtime.settings.media_roots[0]
    product_root = media_root / "moved-products"
    product_root.mkdir()
    Image.new("RGB", (16, 12), (60, 100, 140)).save(product_root / "moved.png")
    original = media_root / "retired-directory" / "moved.png"
    runtime.settings.media_gateway_enabled = True
    runtime.settings.media_roots = [media_root]
    runtime.settings.media_product_roots = {"MOVED_RGB": product_root}
    runtime.spatial_catalog.upsert_many(
        [
            SpatialRecord(
                source_id="moved",
                collection="imagery",
                payload={
                    "source_locator": str(original),
                    "source_id": "moved",
                    "product": "MOVED_RGB",
                },
                source_locator=str(original),
            ),
            _media_record("gone", str(media_root / "retired-directory" / "gone.png")),
        ]
    )

    moved = http_client.get("/v1/media/records/imagery/moved/inspect")
    assert moved.status_code == 200, moved.text
    assert (moved.json()["width"], moved.json()["height"]) == (16, 12)
    gone = http_client.get("/v1/media/records/imagery/gone/inspect")
    assert gone.status_code == 404
