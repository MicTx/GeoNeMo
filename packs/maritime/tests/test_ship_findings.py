# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from geonemo.client._models import bounded_gkb_json, bounded_json
from geonemo.client.artifacts import ArtifactDraft, KnowledgeArtifact, Source
from geonemo.client.gkb import ArtifactValidation, GkbArtifactResponse, KnowledgeHit
from geonemo.knowledge.gkb.extensions import ExtensionSchemaRegistry, assemble
from geonemo.packs.maritime.client.ship import (
    DETECTION,
    OBSERVATION,
    digest,
    validate_ship_extensions,
)
from geonemo.packs.maritime.gkb.ship_visualization import ShipVisualizationService
from geonemo.packs.maritime.vessel_detection.part import SCHEMAS
from geonemo.packs.maritime.vessel_detection.visual_report import (
    VesselVisualReportError,
    VesselVisualReportNotFoundError,
    VesselVisualReportService,
)
from test_vessel_visual_report import _fixture


def bundled_extensions(tmp_path: Path) -> Path:
    """The extension registry as the server image assembles it in /app/extensions."""
    repository = Path(__file__).resolve().parents[3]
    root = tmp_path / "bundled-extensions"
    shutil.copytree(repository / "knowledge/gkb/extensions", root)
    shutil.copy(repository / "contracts/schemas/gkb/gkb.review-v1.schema.json", root)
    assemble(root, [SCHEMAS])
    return root


def extension(count=478, *, sensor="sentinel-2"):
    value = {
        "service_result_schema": "vessel-detection-result/v1",
        "run_id": "run-saved",
        "sensor": "sentinel-2",
        "source": {
            "collection": "sentinel",
            "record_id": "sentinel:scene/encoded",
            "product_type": "S2MSI2A",
            "canonical_product_name": "S2_TEST.SAFE",
            "inventory_sha256": "1" * 64,
            "tree_sha256": "2" * 64,
        },
        "detections": [
            {
                "id": f"candidate-{i}",
                "classification": "vessel_candidate",
                "geometry": {"type": "Point", "coordinates": [4.1, 51.1]},
                "confidence": 0.8,
                "calibrated": False,
                "score_type": "detector_score",
            }
            for i in range(count)
        ],
        "total": count,
        "limitations": [],
        "provenance": {
            "service_version": "1",
            "tool_version": "1",
            "preprocessing_profile": "test",
            "model": "test",
            "model_revision": "1",
            "checkpoint_sha256": "3" * 64,
            "worker_image": "test",
        },
        "completed_at": "2026-10-01T20:00:00Z",
        "page_digests": ["4" * 64],
    }
    if sensor == "sentinel-1":
        value["sensor"] = sensor
        value["source"]["product_type"] = "GRD"
        value["source"]["canonical_product_name"] = "S1_TEST.SAFE"
    rehash(value)
    return value


def rehash(value):
    aggregate = {
        k: v
        for k, v in value.items()
        if k not in {"service_result_schema", "page_digests", "analysis_digest"}
    }
    aggregate["schema_version"] = value["service_result_schema"]
    value["analysis_digest"] = digest(aggregate)


def finding(count=478, *, sensor="sentinel-2"):
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            kind="observation",
            title="Saved candidates",
            summary="Scores are uncalibrated",
            source=Source("test"),
            confidence=1,
            finding="Complete saved result; source footprint is not observable coverage.",
            project_id="project-1",
            artifact_id="gkb_saved",
            created_at=datetime(2026, 10, 1, tzinfo=UTC),
            valid_time={"from": "2026-08-13T07:13:21.024Z", "to": "2026-08-13T07:13:21.024Z"},
            extensions={
                DETECTION: extension(count, sensor=sensor),
                "example.opaque/v1": {"value": "preserved"},
            },
        )
    )


def test_full_finding_roundtrips_all_public_gkb_boundaries(tmp_path):
    artifact = finding()
    metadata = artifact.metadata
    with pytest.raises(ValueError, match="too many values"):
        bounded_json(metadata)
    assert bounded_gkb_json(metadata) == metadata
    assert KnowledgeArtifact.parse(artifact.markdown) == artifact
    response = {
        "artifact_id": artifact.artifact_id,
        "artifact_uri": "gkb://artifact/gkb_saved",
        "markdown": artifact.markdown,
        "metadata": metadata,
    }
    assert len(KnowledgeHit(**response).metadata["extensions"][DETECTION]["detections"]) == 478
    GkbArtifactResponse(**response, content_hash=artifact.content_hash, schema_version="1.0")
    ArtifactValidation(
        valid=True,
        artifact_id=artifact.artifact_id,
        content_hash=artifact.content_hash,
        metadata=metadata,
    )
    extensions = bundled_extensions(tmp_path)
    registry = ExtensionSchemaRegistry.from_directory(extensions)
    registry.validate(metadata["extensions"])
    assert (
        next(
            item
            for item in registry.inspect(metadata["extensions"])
            if item.namespace == "example.opaque/v1"
        ).status
        == "unverified"
    )
    assert metadata["valid_time"]["from"] != metadata["extensions"][DETECTION]["completed_at"]


@pytest.mark.parametrize("mutation", ["total", "digest", "duplicate", "score", "hash"])
def test_ship_integrity_rejects_mismatches(mutation):
    value = extension(2)
    if mutation == "total":
        value["total"] = 3
    if mutation == "digest":
        value["analysis_digest"] = "f" * 64
    if mutation == "duplicate":
        value["detections"][1]["id"] = value["detections"][0]["id"]
        rehash(value)
    if mutation == "score":
        value["detections"][0]["confidence"] = float("nan")
    if mutation == "hash":
        value["source"]["tree_sha256"] = "invalid"
        rehash(value)
    with pytest.raises(ValueError):
        bounded_gkb_json({"extensions": {DETECTION: value}})


def test_campaign_extension_and_cross_extension_agreement():
    value = extension(2)
    observation = {k: v for k, v in value.items() if k not in {"service_result_schema", "total"}}
    observation.update(
        campaign_id="campaign",
        work_key="work",
        region_id="region",
        result_status="succeeded",
        count=2,
        count_semantics="retained_candidates",
    )
    validate_ship_extensions({DETECTION: value, OBSERVATION: observation})
    observation = copy.deepcopy(observation)
    observation["detections"][0]["confidence"] = 0.9
    with pytest.raises(ValueError):
        validate_ship_extensions({DETECTION: value, OBSERVATION: observation})


def test_gkb_ship_budget_does_not_expand_ordinary_metadata():
    with pytest.raises(ValueError, match="too many"):
        bounded_gkb_json({"extensions": {"unknown.ship/v4": {"values": list(range(5000))}}})
    with pytest.raises(ValueError, match="too many"):
        bounded_gkb_json({"ordinary": list(range(5000)), "extensions": {DETECTION: extension()}})
    with pytest.raises(ValueError, match="too many"):
        bounded_gkb_json({"extensions": {DETECTION: extension(4000)}})
    with pytest.raises(ValueError, match="nested too deeply"):
        value = []
        nested = value
        for _ in range(14):
            child = []
            nested.append(child)
            nested = child
        bounded_gkb_json({"extensions": {DETECTION: extension()}, "deep": value})


def test_band_selection_requires_unique_ten_metre_measurements():
    assets = [
        SimpleNamespace(id=band, spectral_band=band, resolution_m=10, semantic_role="measurement")
        for band in ("B04", "B03", "B02")
    ]
    assert len(VesselVisualReportService._select_bands(tuple(assets))) == 3
    for resolution, role in ((20, "measurement"), (5, "measurement"), (10, "support")):
        changed = copy.deepcopy(assets)
        changed[0].resolution_m = resolution
        changed[0].semantic_role = role
        with pytest.raises(VesselVisualReportError):
            VesselVisualReportService._select_bands(tuple(changed))
    with pytest.raises(VesselVisualReportError):
        VesselVisualReportService._select_bands(tuple(assets + [assets[0]]))


def job_fixture(tmp_path, monkeypatch, *, count=478, sensor="sentinel-2"):
    # Report behavior must not depend on the CI runner's current free space.
    monkeypatch.setattr(
        "geonemo.packs.maritime.gkb.ship_assets.shutil.disk_usage",
        lambda path: SimpleNamespace(total=100 * 1024**3, used=0, free=100 * 1024**3),
    )
    old, _store, _run, renderer, _calls = _fixture(tmp_path, monkeypatch)
    script = renderer.read_text().replace(
        'payload["result_pages"][0]',
        'payload["artifact"]["metadata"]["extensions"]["geonemo.ship-detection/v4"]',
    )
    script = script.replace(
        '"renderer": "fixture/1",',
        '"renderer": "fixture/1", "artifact": {"content_hash": '
        'payload["artifact"]["content_hash"]},',
    )
    script = script.replace(
        '"counts": {"detector_total":',
        '"counts": {"table_candidates": payload["artifact"]["metadata"]["extensions"]'
        '["geonemo.ship-detection/v4"]["total"], "detector_total":',
    )
    import io

    from PIL import Image

    image = Image.new("RGB", (513, 257), (14, 25, 36))
    image.putpixel((512, 256), (255, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    script = script.replace('b"deterministic-png"', repr(buffer.getvalue()))
    script = script.replace(
        "artifacts = []",
        """detector = payload['artifact']['metadata']['extensions']['geonemo.ship-detection/v4']
data = {
        'artifact': {k: payload['artifact'][k] for k in ('artifact_id', 'content_hash')},
        'total': detector['total'],
        'display': {'source_width': 513, 'source_height': 257},
        'detections': [dict(row, source_pixel=[512,256]) for row in detector['detections']],
    }
html = (
    '<script id="report-data" type="application/json">' + json.dumps(data) + '</script>'
).encode()
artifacts = []""",
    )
    script = script.replace('b"<h1>report</h1>\\n"', "html")
    renderer.write_text(script)
    artifact = finding(count, sensor=sensor)
    runtime = old.runtime
    runtime.settings.gkb_root = tmp_path / "gkb"
    runtime.settings.vessel_s1_report_renderer_path = renderer
    runtime.knowledge_reader = SimpleNamespace(
        get=lambda identity: artifact if identity == artifact.artifact_id else None
    )
    runtime.validate_artifact = KnowledgeArtifact.parse
    runtime.error_reporter = SimpleNamespace(capture=lambda *args, **kwargs: None)
    runtime.vessel_detection_store = None
    calls = []

    def stage(*args, **kwargs):
        calls.append(1)
        return [], {}

    monkeypatch.setattr("geonemo.packs.maritime.gkb.ship_media.stage_media", stage)
    return ShipVisualizationService(runtime), artifact, renderer, calls


def wait_ready(service):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = service.status("gkb_saved")
        if state.status not in {"queued", "running"}:
            return state
        time.sleep(0.01)
    pytest.fail("job did not complete")


def test_saved_render_without_run_cache_upgrade_and_resources(tmp_path, monkeypatch):
    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    try:
        service.request(artifact.artifact_id)
        service.request(artifact.artifact_id)
        ready = wait_ready(service)
        assert ready.status == "ready", ready.error
        assert ready.visualization_complete and len(calls) == 1
        assert service.request(artifact.artifact_id).cached
        content, media, checksum = service.read_resource(artifact.artifact_id, "report.html")
        assert media == "text/html" and content
        with pytest.raises(VesselVisualReportNotFoundError):
            service.read_resource(artifact.artifact_id, ".service.json")
        renderer.write_text(renderer.read_text() + "\n# upgraded\n")
        service.request(artifact.artifact_id)
        upgraded = wait_ready(service)
        assert (
            upgraded.status == "ready"
            and upgraded.renderer_revision != ready.renderer_revision
            and len(calls) == 2
        )
    finally:
        service.close()


def test_failed_jobs_remain_incomplete_and_restart_recovers_running_state(tmp_path, monkeypatch):
    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    renderer.write_text("raise RuntimeError('failed renderer')")
    _, revision, cache = service._context(artifact.artifact_id)
    service._write(cache, {"status": "running"})
    try:
        service.status(artifact.artifact_id)
        failed = wait_ready(service)
        assert (
            failed.status == "failed"
            and not failed.visualization_complete
            and failed.error.code == "RENDER_FAILED"
        )
        assert artifact.metadata["extensions"][DETECTION]["total"] == 478
    finally:
        service.close()


def test_saved_render_timeout_is_structured_and_retry_can_recover(tmp_path, monkeypatch):
    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    working = renderer.read_text()
    renderer.write_text("import time; time.sleep(2)")
    service.runtime.settings.vessel_report_timeout_seconds = 0.05
    try:
        service.request(artifact.artifact_id)
        state = wait_ready(service)
        assert state.status == "failed" and state.error.code == "RENDER_TIMEOUT"
        assert state.error.retryable and not state.visualization_complete
        renderer.write_text(working)
        service.runtime.settings.vessel_report_timeout_seconds = 10
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
    finally:
        service.close()


def test_tampered_derived_resource_fails_closed_and_can_be_rebuilt(tmp_path, monkeypatch):
    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        _, revision, cache = service._context(artifact.artifact_id)
        import os

        path = cache / "report.html"
        stamp = path.stat()
        data = path.read_bytes()
        path.write_bytes(b">" + data[1:])
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        # Same size and restored mtime must still invalidate the verified stamp.
        with pytest.raises(VesselVisualReportNotFoundError):
            service.read_resource(artifact.artifact_id, "report.html")
        state = service.status(artifact.artifact_id)
        assert state.status == "failed" and state.error.code == "CACHE_INVALID"
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
    finally:
        service.close()


def test_tiles_preserve_native_pixels_edges_bounds_and_all_candidate_navigation(
    tmp_path, monkeypatch
):
    import io

    from PIL import Image

    service, artifact, _, calls = job_fixture(tmp_path, monkeypatch)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        source = service.tile_source(artifact.artifact_id)
        assert source is not None and len(source.candidate_pixels) == 478
        assert source.candidate_pixels["candidate-477"] == (512, 256)
        assert (source.width, source.height, source.max_level) == (513, 257, 2)
        image, _ = service.read_tile(artifact.artifact_id, source.revision, 2, 0, 0)
        with Image.open(io.BytesIO(image)) as tile:
            assert tile.size == (256, 256)
            assert tile.getpixel((0, 0)) == (14, 25, 36)
        edge, _ = service.read_tile(artifact.artifact_id, source.revision, 2, 2, 1)
        with Image.open(io.BytesIO(edge)) as tile:
            assert tile.size == (1, 1)
            assert tile.getpixel((0, 0)) == (255, 0, 0)
        small, _ = service.read_tile(artifact.artifact_id, source.revision, 0, 0, 0)
        with Image.open(io.BytesIO(small)) as tile:
            assert tile.size == (129, 65)
        for revision, z, x, y in [
            ("f" * 64, 2, 0, 0),
            (source.revision, -1, 0, 0),
            (source.revision, 3, 0, 0),
            (source.revision, 2, 3, 0),
            (source.revision, 2, -1, 0),
            (source.revision, 2, 0, 2),
        ]:
            with pytest.raises(VesselVisualReportNotFoundError):
                service.read_tile(artifact.artifact_id, revision, z, x, y)
        assert len(calls) == 1 and artifact == finding(478)
    finally:
        service.close()


def test_existing_verified_report_is_upgraded_without_rerender_and_tiles_reverify(
    tmp_path, monkeypatch
):
    import shutil

    service, artifact, _, calls = job_fixture(tmp_path, monkeypatch)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        _, _, cache = service._context(artifact.artifact_id)
        report = service._report(cache)
        shutil.rmtree(service.tiles.directory(cache, report))
        service.request(artifact.artifact_id)
        upgraded = wait_ready(service)
        assert upgraded.status == "ready" and len(calls) == 1
        # Warm requests must not hash the 233 MB original for every viewport tile.
        service.status(artifact.artifact_id)
        monkeypatch.setattr(service.renderer, "_load_cache", lambda *a, **k: pytest.fail("rehash"))
        service.read_tile(
            artifact.artifact_id, service.tile_source(artifact.artifact_id).revision, 2, 0, 0
        )
        revision = service.tile_source(artifact.artifact_id).revision
        tile_image = service.tiles.directory(cache, report) / "image.tif"
        with tile_image.open("r+b") as output:
            output.seek(-1, 2)
            output.write(b"X")
        with pytest.raises(VesselVisualReportNotFoundError):
            service.read_tile(artifact.artifact_id, revision, 2, 0, 0)
    finally:
        service.close()


def test_report_candidate_identity_mismatch_rejects_tile_preparation(tmp_path, monkeypatch):
    service, artifact, renderer, _ = job_fixture(tmp_path, monkeypatch)
    renderer.write_text(
        renderer.read_text().replace(
            "dict(row, source_pixel=[512,256])", "dict(row, confidence=0.1, source_pixel=[512,256])"
        )
    )
    try:
        service.request(artifact.artifact_id)
        result = wait_ready(service)
        assert result.status == "failed" and result.error.code == "TILE_PREPARATION_FAILED"
        assert not result.visualization_complete
    finally:
        service.close()


def test_tile_http_contract_cache_validation_and_unavailable_gkb(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from geonemo.packs.maritime.api.ship_visualization import router

    service, artifact, _, _ = job_fixture(tmp_path, monkeypatch)
    service.runtime.settings.gkb_enabled = True
    service.runtime.ship_visualizations = service
    app = FastAPI()
    app.state.runtime = service.runtime
    app.include_router(router)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        with TestClient(app) as client:
            response = client.get("/v1/gkb/artifacts/gkb_saved/ship-visualization")
            assert "tile_source" not in response.json()
            source = service.tile_source(artifact.artifact_id)
            assert client.get(
                "/v1/gkb/artifacts/gkb_saved/ship-visualization/tile-source"
            ).json() == source.model_dump(mode="json")
            path = source.tile_endpoint + "/2/0/0"
            tile = client.get(path)
            assert tile.status_code == 200 and tile.content.startswith(b"\x89PNG")
            assert tile.headers["content-type"] == "image/png"
            assert "immutable" in tile.headers["cache-control"]
            assert (
                client.get(path, headers={"If-None-Match": tile.headers["etag"]}).status_code == 304
            )
            assert client.get(path.replace("/2/0/0", "/2/1000/0")).status_code == 404
            assert (
                client.get(
                    path.replace(service.tile_source(artifact.artifact_id).revision, "f" * 64)
                ).status_code
                == 404
            )
            service.runtime.settings.gkb_enabled = False
            assert client.get(path).status_code == 503
    finally:
        service.close()


def test_retained_report_survives_cache_source_and_renderer_eviction(tmp_path, monkeypatch):
    import shutil

    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        assert service.retain(artifact.artifact_id).visualization_complete
        retained = service.retained.find(artifact.content_hash)
        assert retained is not None
        shutil.rmtree(service.renderer.root)
        renderer.unlink()
        monkeypatch.setattr(
            "geonemo.packs.maritime.gkb.ship_media.stage_media",
            lambda *args: pytest.fail("retained reports must not read source imagery"),
        )
        assert service.status(artifact.artifact_id).visualization_complete
        assert service.read_resource(artifact.artifact_id, "report.html")[0]
        source = service.tile_source(artifact.artifact_id)
        assert service.read_tile(artifact.artifact_id, source.revision, 0, 0, 0)[0]
        assert len(calls) == 1
    finally:
        service.close()


def test_retained_report_corruption_and_quota_preserve_completed_assets(tmp_path, monkeypatch):
    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        service.runtime.settings.vessel_report_retained_max_bytes = 1
        with pytest.raises(VesselVisualReportError, match="storage is full"):
            service.retain(artifact.artifact_id)
        assert service.status(artifact.artifact_id).status == "ready"
        assert service.retained.find(artifact.content_hash) is None
        service.runtime.settings.vessel_report_retained_max_bytes = 50 * 1024**3
        service.retain(artifact.artifact_id)
        retained = service.retained.find(artifact.content_hash)[1]
        (retained / "report.html").write_bytes(b"corrupt")
        with pytest.raises(VesselVisualReportError, match="failed verification"):
            service.status(artifact.artifact_id)
        assert retained.exists()
    finally:
        service.close()


def test_retained_report_low_disk_preserves_cache_and_can_retry(tmp_path, monkeypatch):
    service, artifact, _, _ = job_fixture(tmp_path, monkeypatch)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        with monkeypatch.context() as patch:
            patch.setattr(
                "geonemo.packs.maritime.gkb.ship_assets.shutil.disk_usage",
                lambda path: SimpleNamespace(total=1024**3, used=1024**3, free=0),
            )
            with pytest.raises(VesselVisualReportError, match="storage is full") as error:
                service.retain(artifact.artifact_id)
            assert error.value.code == "REPORT_STORAGE_FULL"
            assert service.retained.find(artifact.content_hash) is None
            assert service.status(artifact.artifact_id).status == "ready"
        assert service.retain(artifact.artifact_id).visualization_complete
    finally:
        service.close()


def test_retained_promotion_crash_is_invisible_and_retryable(tmp_path, monkeypatch):
    import os

    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        replace = os.replace

        def interrupted(source, destination):
            if str(source).endswith("/report"):
                raise OSError("interrupted promotion")
            return replace(source, destination)

        with monkeypatch.context() as patch:
            patch.setattr("geonemo.packs.maritime.gkb.ship_assets.os.replace", interrupted)
            with pytest.raises(OSError, match="interrupted"):
                service.retain(artifact.artifact_id)
        assert service.retained.find(artifact.content_hash) is None
        assert service.retain(artifact.artifact_id).visualization_complete
        assert len(calls) == 1
    finally:
        service.close()


def test_retained_assets_backup_restore_without_cache_or_sources(tmp_path, monkeypatch):
    from datetime import date

    from geonemo.knowledge.gkb.backup import S3KnowledgeBackup
    from geonemo.knowledge.gkb.compaction import compact_day
    from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository
    from test_gkb_core import _FakeS3

    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    try:
        repository = FilesystemKnowledgeRepository(service.runtime.settings.gkb_root)
        service.runtime.repository = repository
        committed = datetime(2026, 10, 1, 18, tzinfo=UTC)
        repository.commit(artifact, committed_at=committed)
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        service.retain(artifact.artifact_id)
        compact_day(
            repository,
            project_id="project-1",
            day=date(2026, 10, 1),
            sequences={artifact.artifact_id: 1},
            closure_sequence=1,
            now=datetime(2026, 10, 2, tzinfo=UTC),
        )
        client = _FakeS3()
        backup = S3KnowledgeBackup(bucket="test", prefix="retained", client=client)
        backup.backup_closed_day(
            repository, project_id="project-1", day=date(2026, 10, 1), latest_sequence=1
        )
        assert all(".promotion-" not in key for key in client.objects)
        restored = backup.restore(tmp_path / "restored")
        service.runtime.settings.gkb_root = restored.root
        service.runtime.knowledge_reader = restored
        from geonemo.packs.maritime.gkb.ship_assets import RetainedShipAssets

        service.retained = RetainedShipAssets(service.runtime)
        renderer.unlink()
        assert service.status(artifact.artifact_id).visualization_complete
        assert service.read_resource(artifact.artifact_id, "report.html")[0]
    finally:
        service.close()


@pytest.mark.parametrize("sensor", ["sentinel-1", "sentinel-2"])
def test_zero_candidate_saved_reports_remain_complete_and_retained(tmp_path, monkeypatch, sensor):
    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch, count=0, sensor=sensor)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).visualization_complete
        assert service.retain(artifact.artifact_id).visualization_complete
        assert service.tile_source(artifact.artifact_id).candidate_pixels == {}
        assert service.read_resource(artifact.artifact_id, "report.html")[0]
    finally:
        service.close()


def test_retained_render_failure_requires_explicit_request_to_retry(tmp_path, monkeypatch):
    service, artifact, renderer, calls = job_fixture(tmp_path, monkeypatch)
    try:
        renderer.write_text("import sys\nsys.exit(1)\n")
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "failed"
        submissions = []
        original = service._submit

        def submit(*args):
            submissions.append(1)
            return original(*args)

        monkeypatch.setattr(service, "_submit", submit)
        assert service.retain(artifact.artifact_id).status == "failed"
        assert service.retain(artifact.artifact_id).status == "failed"
        assert not submissions
        service.request(artifact.artifact_id)
        assert submissions
    finally:
        service.close()


def test_render_finishing_during_retain_still_promotes_before_ready(tmp_path, monkeypatch):
    service, artifact, _, _ = job_fixture(tmp_path, monkeypatch, count=0)
    try:
        service.request(artifact.artifact_id)
        assert wait_ready(service).status == "ready"
        original = service._report
        first_read = [True]

        def render_finishes_after_initial_read(cache):
            if first_read[0]:
                first_read[0] = False
                return None
            return original(cache)

        monkeypatch.setattr(service, "_report", render_finishes_after_initial_read)
        assert service.retain(artifact.artifact_id).visualization_complete
        assert service.retained.find(artifact.content_hash) is not None
    finally:
        service.close()


def test_saved_context_reuses_validation_and_rechecks_registry_revision(tmp_path, monkeypatch):
    from unittest.mock import Mock

    service, artifact, _, _ = job_fixture(tmp_path, monkeypatch)
    registry = SimpleNamespace(describe=Mock(return_value=[{"revision": "first"}]), validate=Mock())
    service.runtime.extension_registry = registry
    service.runtime.validate_artifact = Mock(side_effect=AssertionError("duplicate parse"))
    try:
        first = service._context(artifact.artifact_id)
        assert service._context(artifact.artifact_id) == first
        registry.validate.assert_called_once_with(artifact.metadata["extensions"])
        registry.describe.return_value = [{"revision": "second"}]
        service._context(artifact.artifact_id)
        assert registry.validate.call_count == 2
        registry.describe.return_value = [{"revision": "third"}]
        registry.validate.side_effect = ValueError("new recognized schema rejects this artifact")
        with pytest.raises(ValueError, match="schema rejects"):
            service._context(artifact.artifact_id)
        service.runtime.validate_artifact.assert_not_called()
    finally:
        service.executor.shutdown(wait=True)


def test_safe_loader_selection_preserves_complete_canonical_bytes_and_hash(monkeypatch):
    # Moved from the toolkit's GKB browse tests: a full Ship finding through both loaders.
    original = finding()
    optimized = KnowledgeArtifact.parse(original.markdown)
    monkeypatch.delattr(yaml, "CSafeLoader", raising=False)
    fallback = KnowledgeArtifact.parse(original.markdown)
    assert fallback == optimized == original
    assert fallback.content_hash == optimized.content_hash
