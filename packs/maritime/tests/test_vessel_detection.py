# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx

from geonemo.client import CatalogMediaAssetDraft, CatalogMediaManifestDraft, CollectionRecordRef
from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD
from geonemo.packs.maritime.client.vessel_detection import (
    VesselDetectionClient,
    VesselRunStatus,
    VesselSensor,
)
from geonemo.packs.maritime.vessel_detection.controller import VesselDetectionController
from geonemo.packs.maritime.vessel_detection.memory import MemoryVesselDetectionStore
from geonemo.packs.maritime.vessel_detection.postgres_store import PostgresVesselDetectionStore
from geonemo.packs.maritime.vessel_detection.store import VesselDetectionConflictError
from geonemo.packs.maritime.vessel_detection.worker import DeterministicVesselWorker
from geonemo.packs.sentinel.resolver import ManifestCollectionResolver, StaticCollectionResolver


def _wait(store, run_id: str):
    for _ in range(200):
        run = store.get_run(run_id, project_id="test-project")
        if run.status in {
            VesselRunStatus.SUCCEEDED,
            VesselRunStatus.FAILED,
            VesselRunStatus.CANCELLED,
        }:
            return run
        time.sleep(0.005)
    raise AssertionError("run did not become terminal")


def test_memory_store_idempotency_and_sensor_specific_fake_controller() -> None:
    store = MemoryVesselDetectionStore()
    controller = VesselDetectionController(
        store, StaticCollectionResolver(), DeterministicVesselWorker(), asynchronous=True
    )
    source = CollectionRecordRef(collection="imagery", record_id="dev-s1-product")
    run = store.create_run(
        project_id="test-project",
        sensor=VesselSensor.SENTINEL_1,
        source=source,
        idempotency_key="same",
    )
    assert store.create_run(
        project_id="test-project",
        sensor=VesselSensor.SENTINEL_1,
        source=source,
        idempotency_key="same",
    ).id == run.id
    try:
        store.create_run(
            project_id="test-project",
            sensor=VesselSensor.SENTINEL_2,
            source=source,
            idempotency_key="same",
        )
    except VesselDetectionConflictError:
        pass
    else:
        raise AssertionError("idempotency conflict was not rejected")
    controller.submit(run.id, project_id="test-project")
    finished = _wait(store, run.id)
    assert finished.status is VesselRunStatus.SUCCEEDED
    result = store.get_result(run.id, project_id="test-project")
    assert result.sensor is VesselSensor.SENTINEL_1
    assert result.detections[0].score_type == "objectness"
    assert "DEVELOPMENT_FAKE_INFERENCE" in result.limitations
    controller.close()


def test_fake_resolver_fails_mismatch_and_incomplete_before_worker() -> None:
    store = MemoryVesselDetectionStore()
    controller = VesselDetectionController(
        store, StaticCollectionResolver(), DeterministicVesselWorker(), asynchronous=True
    )
    mismatch = store.create_run(
        project_id="test-project",
        sensor=VesselSensor.SENTINEL_1,
        source=CollectionRecordRef(collection="imagery", record_id="dev-s2-product"),
        idempotency_key="mismatch",
    )
    controller.submit(mismatch.id, project_id="test-project")
    assert _wait(store, mismatch.id).error.code == "SENSOR_MISMATCH"
    incomplete = store.create_run(
        project_id="test-project",
        sensor=VesselSensor.SENTINEL_2,
        source=CollectionRecordRef(collection="imagery", record_id="dev-s2-incomplete"),
        idempotency_key="incomplete",
    )
    controller.submit(incomplete.id, project_id="test-project")
    assert _wait(store, incomplete.id).error.code == "INCOMPLETE_PRODUCT"
    controller.close()


def test_typed_client_uses_sensor_specific_submission_route() -> None:
    store = MemoryVesselDetectionStore()
    queued = store.create_run(
        project_id="test-project",
        sensor=VesselSensor.SENTINEL_2,
        source=CollectionRecordRef(collection="imagery", record_id="dev-s2-product"),
        idempotency_key="rest-flow",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/vessel-detection/sentinel-2/runs"
        assert request.headers["Idempotency-Key"] == "rest-flow"
        assert request.headers["X-GeoNemo-Project-ID"] == "test-project"
        return httpx.Response(202, json=queued.model_dump(mode="json"))

    client = VesselDetectionClient(
        "http://testserver",
        project_id="test-project",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    started = client.start_sentinel2(
        CollectionRecordRef(collection="imagery", record_id="dev-s2-product"),
        idempotency_key="rest-flow",
    )
    assert started.status is VesselRunStatus.QUEUED
    client.close()


def test_typed_client_visual_report_uses_run_only_route_and_artifact_route() -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        assert request.headers["X-GeoNemo-Project-ID"] == "test-project"
        if request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "schema_version": "vessel-detection-visual-report-service/v1",
                    "run_id": "run-1",
                    "renderer_revision": "a" * 64,
                    "cached": False,
                    "manifest": {
                        "schema_version": "vessel-detection-visual-report/v1",
                        "run_id": "run-1",
                    },
                    "manifest_sha256": "b" * 64,
                    "resources": [
                        {
                            "name": "overview.png",
                            "kind": "overview",
                            "media_type": "image/png",
                            "sha256": "c" * 64,
                            "byte_size": 3,
                            "resource_uri": "vessel-report://run-1/overview.png",
                        }
                    ],
                },
            )
        return httpx.Response(200, content=b"png", headers={"content-type": "image/png"})

    client = VesselDetectionClient(
        "http://testserver",
        project_id="test-project",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    report = client.render_report("run-1")
    artifact = client.get_report_artifact("run-1", "overview.png")
    client.close()

    assert report.manifest["schema_version"] == "vessel-detection-visual-report/v1"
    assert artifact == b"png"
    assert requests == [
        ("POST", "/v1/vessel-detection/runs/run-1/visual-report"),
        ("GET", "/v1/vessel-detection/runs/run-1/visual-report/artifacts/overview.png"),
    ]


def test_successful_empty_result_is_zero_candidates_not_failure() -> None:
    store = MemoryVesselDetectionStore()
    source = CollectionRecordRef(collection="imagery", record_id="dev-s2-empty")
    run = store.create_run(
        project_id="test-project",
        sensor=VesselSensor.SENTINEL_2,
        source=source,
        idempotency_key="empty",
    )
    manifest = StaticCollectionResolver().resolve(VesselSensor.SENTINEL_2, source)
    result = DeterministicVesselWorker().infer(run.id, manifest).model_copy(
        update={"detections": (), "total": 0}
    )
    store.set_phase(run.id, phase="source_validation", project_id="test-project")
    finished = store.complete_run(run.id, result, project_id="test-project")
    page = store.get_result(run.id, project_id="test-project")
    assert finished.status is VesselRunStatus.SUCCEEDED
    assert page.total == 0
    assert page.detections == ()
    assert page.next_cursor is None


def test_postgres_retry_diagnostic_is_not_exposed_as_nonterminal_error() -> None:
    now = datetime.now(UTC)
    run = PostgresVesselDetectionStore._run(
        {
            "id": "12345678-1234-1234-1234-123456789abc",
            "sensor": "sentinel-2",
            "collection": "imagery",
            "record_id": "S2_TEST",
            "status": "queued",
            "phase": "queued",
            "cancel_requested": False,
            "created_at": now,
            "started_at": now,
            "completed_at": None,
            "result": None,
            "error": {
                "code": "MODEL_RUNTIME_FAILED",
                "message": "private retry diagnostic",
                "retryable": True,
                "details": {},
            },
        }
    )

    assert run.status is VesselRunStatus.QUEUED
    assert run.error is None


def test_result_pagination_uses_bounded_run_specific_cursor() -> None:
    store = MemoryVesselDetectionStore()
    source = CollectionRecordRef(collection="imagery", record_id="dev-s1-page")
    run = store.create_run(
        project_id="test-project",
        sensor=VesselSensor.SENTINEL_1,
        source=source,
        idempotency_key="page",
    )
    manifest = StaticCollectionResolver().resolve(VesselSensor.SENTINEL_1, source)
    base = DeterministicVesselWorker().infer(run.id, manifest)
    detections = tuple(
        base.detections[0].model_copy(update={"id": f"candidate-{index:06d}"})
        for index in range(5)
    )
    result = base.model_copy(update={"detections": detections, "total": len(detections)})
    store.set_phase(run.id, phase="source_validation", project_id="test-project")
    store.complete_run(run.id, result, project_id="test-project")
    first = store.get_result(run.id, project_id="test-project", limit=2)
    second = store.get_result(
        run.id, project_id="test-project", limit=2, cursor=first.next_cursor
    )
    assert first.total == second.total == 5
    assert len(first.detections) == len(second.detections) == 2
    assert first.next_cursor != second.next_cursor


def test_manifest_resolver_reads_checksum_bound_collection_data(tmp_path) -> None:
    product = tmp_path / "S1_TEST.SAFE"
    members = {
        "manifest.safe": ("manifest", None),
        "measurement/vv.tiff": ("measurement", "VV"),
        "annotation/vv.xml": ("annotation", "VV"),
        "annotation/calibration/cal-vv.xml": ("calibration", "VV"),
        "annotation/calibration/noise-vv.xml": ("noise", "VV"),
        "measurement/vh.tiff": ("measurement", "VH"),
        "annotation/vh.xml": ("annotation", "VH"),
        "annotation/calibration/cal-vh.xml": ("calibration", "VH"),
        "annotation/calibration/noise-vh.xml": ("noise", "VH"),
    }
    assets = []
    for index, (relative, (role, polarization)) in enumerate(members.items()):
        path = product / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        content = f"fixture-{relative}".encode()
        path.write_bytes(content)
        measurement = role == "measurement"
        assets.append(
            CatalogMediaAssetDraft(
                id=f"asset-{index}",
                label=relative,
                roles=("inspection", "download") if measurement else ("download",),
                relative_path=relative,
                media_type="image/tiff" if measurement else "application/xml",
                byte_size=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
                semantic_role=role,
                polarization=polarization,
            )
        )
    manifest = CatalogMediaManifestDraft(
        contract_version="2.1",
        product_root=product.name,
        assets=tuple(assets),
        default_inspection_asset_id="asset-1",
        canonical_safe_name=product.name,
        product_type="Sentinel-1 IW GRDH",
        completeness="complete-safe",
        inventory_sha256="1" * 64,
        tree_sha256="2" * 64,
        total_byte_size=sum(item.byte_size for item in assets),
    )

    class Catalog:
        def get_records(self, _ids):
            return [
                SimpleNamespace(
                    id="S1_TEST", payload={MEDIA_ASSETS_FIELD: manifest.model_dump()}
                )
            ]

    settings = SimpleNamespace(
        media_gateway_enabled=True,
        media_roots=[tmp_path],
        max_manifest_media_download_bytes=2 * 1024**3,
        max_manifest_media_source_bytes=2 * 1024**3,
        max_media_source_bytes=100 * 1024**2,
    )
    runtime = SimpleNamespace(
        settings=settings,
        catalog_for_collection=lambda _collection: Catalog(),
    )
    resolved = ManifestCollectionResolver(runtime).resolve(
        VesselSensor.SENTINEL_1,
        CollectionRecordRef(collection="imagery", record_id="S1_TEST"),
    )
    assert len(resolved.assets) == len(members)
    assert all(asset.path.is_relative_to(tmp_path) for asset in resolved.assets)
    assert resolved.inventory_sha256 == "1" * 64
