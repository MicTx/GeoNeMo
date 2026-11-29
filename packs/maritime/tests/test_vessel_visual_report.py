# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geonemo.core.config import Settings
from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionResult,
    VesselRunPhase,
    VesselRunStatus,
    VesselRuntimeProvenance,
    VesselSensor,
    VesselSourceProvenance,
)
from geonemo.packs.maritime.vessel_detection.memory import MemoryVesselDetectionStore
from geonemo.packs.maritime.vessel_detection.models import WorkerAsset, WorkerManifest
from geonemo.packs.maritime.vessel_detection.visual_report import (
    VesselVisualReportConflictError,
    VesselVisualReportError,
    VesselVisualReportNotFoundError,
    VesselVisualReportService,
)

_FAKE_RENDERER = r"""from __future__ import annotations
import argparse
import hashlib
import json
import pathlib
import sys

parser = argparse.ArgumentParser()
parser.add_argument("command")
parser.add_argument("--staging-dir")
parser.add_argument("--output-dir")
args = parser.parse_args()
payload = json.load(sys.stdin)
sensor = payload["result_pages"][0]["sensor"]
root = pathlib.Path(args.staging_dir) / args.output_dir
artifacts = []
for name, kind, content in (
    ("overview.png", "overview", b"deterministic-png"),
    ("report.md", "markdown_report", b"# report\n"),
    ("report.html", "html_report", b"<h1>report</h1>\n"),
):
    (root / name).write_bytes(content)
    artifacts.append({
        "kind": kind,
        "file": "output/" + name,
        "sha256": hashlib.sha256(content).hexdigest(),
    })
manifest = {
    "schema_version": "vessel-detection-visual-report/v1",
    "renderer": "fixture/1",
    "sensor": sensor,
    "display": {
        "viewer": {"pan": True},
        "overview_grid": "native_vv" if sensor == "sentinel-1" else "native_b04",
    },
    "run_id": payload["result_pages"][0]["run_id"],
    "source": payload["result_pages"][0]["source"],
    "bands": payload["bands"],
    "artifacts": artifacts,
    "counts": {"detector_total": payload["result_pages"][0]["total"]},
}
if sensor == "sentinel-2":
    manifest.pop("sensor")  # Preserve the canonical legacy S2 renderer contract.
(root / "manifest.json").write_text(
    json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps({"ok": True, "data": {"manifest": manifest}}))
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_tiff(path: Path, value: int) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=1,
        dtype="uint16",
        crs="EPSG:32631",
        transform=from_origin(500_000, 1_000, 10, 10),
    ) as dataset:
        dataset.write(np.full((8, 8), value, dtype=np.uint16), 1)


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    renderer = tmp_path / "renderer.py"
    renderer.write_text(_FAKE_RENDERER, encoding="utf-8")
    source = CollectionRecordRef(collection="sentinel", record_id="S2_TEST")
    store = MemoryVesselDetectionStore()
    run = store.create_run(
        project_id="project-1",
        sensor=VesselSensor.SENTINEL_2,
        source=source,
        idempotency_key="visual",
    )
    assets = []
    for band, value in zip(("B04", "B03", "B02"), (400, 300, 200), strict=True):
        path = tmp_path / f"{band}.tif"
        _write_tiff(path, value)
        assets.append(
            WorkerAsset(
                id=f"asset-{band}",
                path=path,
                relative_path=path.name,
                semantic_role="measurement",
                media_type="image/tiff",
                byte_size=path.stat().st_size,
                sha256=_sha256(path),
                spectral_band=band,
                resolution_m=10,
            )
        )
    manifest = WorkerManifest(
        sensor=VesselSensor.SENTINEL_2,
        source=source,
        canonical_product_name="S2_TEST.SAFE",
        product_type="S2MSI2A",
        inventory_sha256="1" * 64,
        tree_sha256="2" * 64,
        assets=tuple(assets),
    )
    result = VesselDetectionResult(
        run_id=run.id,
        sensor=VesselSensor.SENTINEL_2,
        source=VesselSourceProvenance(
            collection=source.collection,
            record_id=source.record_id,
            product_type=manifest.product_type,
            canonical_product_name=manifest.canonical_product_name,
            inventory_sha256=manifest.inventory_sha256,
            tree_sha256=manifest.tree_sha256,
        ),
        detections=(),
        total=0,
        limitations=(),
        provenance=VesselRuntimeProvenance(
            service_version="test",
            tool_version="test",
            preprocessing_profile="test",
            model="test",
            model_revision="test",
            checkpoint_sha256="3" * 64,
            worker_image="test@sha256:" + "4" * 64,
        ),
        completed_at=datetime.now(UTC),
    )
    store.set_phase(run.id, phase=VesselRunPhase.SOURCE_VALIDATION, project_id="project-1")
    store.complete_run(run.id, result, project_id="project-1")
    settings = SimpleNamespace(
        vessel_report_renderer_path=renderer,
        vessel_s1_report_renderer_path=renderer,
        vessel_s1_report_max_source_pixels=600_000_000,
        state_root=tmp_path / "state",
        vessel_report_max_candidates=50_000,
        vessel_report_max_source_bytes=10 * 1024 * 1024,
        vessel_report_max_source_pixels=200_000_000,
        vessel_report_timeout_seconds=10,
        vessel_report_max_artifact_bytes=1024 * 1024,
        vessel_report_max_total_bytes=4 * 1024 * 1024,
        vessel_report_retention_days=7,
    )
    runtime = SimpleNamespace(settings=settings, vessel_detection_store=store)
    calls = []

    def resolve(_resolver, sensor, resolved_source):
        calls.append((sensor, resolved_source))
        return manifest

    monkeypatch.setattr(
        "geonemo.packs.maritime.vessel_detection.visual_report.ManifestCollectionResolver.resolve",
        resolve,
    )
    return VesselVisualReportService(runtime), store, run, renderer, calls


def test_native_sentinel_tile_resources_fit_defaults_and_explicit_limits_still_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _store, run, _renderer, _calls = _fixture(tmp_path, monkeypatch)
    report = service.render(run.id, project_id="project-1")
    cache = service._cache_dir("project-1", run.id, report.renderer_revision)
    output = tmp_path / "native-output"
    output.mkdir()
    for resource in report.resources:
        shutil.copyfile(cache / resource.name, output / resource.name)
    # A high-entropy 10 m Sentinel-2 RGB tile can approach its uncompressed size.
    # Sparse bytes exercise the actual resource/hash boundary without storing a
    # scene or requiring network access, raster decoding, or inference.
    native_bytes = 10_980 * 10_980 * 3
    with (output / "overview.png").open("wb") as image:
        image.truncate(native_bytes)
    manifest = report.manifest
    for resource in manifest["artifacts"]:
        if resource["kind"] == "overview":
            resource["sha256"] = _sha256(output / "overview.png")
    (output / "manifest.json").write_text(json.dumps(manifest))
    defaults = Settings(_env_file=None)
    service.runtime.settings.vessel_report_max_artifact_bytes = (
        defaults.vessel_report_max_artifact_bytes
    )
    service.runtime.settings.vessel_report_max_total_bytes = defaults.vessel_report_max_total_bytes
    resources = service._validate_outputs(output, manifest, run.id, sensor=run.sensor)
    assert next(item for item in resources if item.name == "overview.png").byte_size == native_bytes
    service.runtime.settings.vessel_report_max_artifact_bytes = 64 * 1024 * 1024
    with pytest.raises(VesselVisualReportError, match="artifact is too large"):
        service._validate_outputs(output, manifest, run.id, sensor=run.sensor)
    service.runtime.settings.vessel_report_max_artifact_bytes = (
        defaults.vessel_report_max_artifact_bytes
    )
    service.runtime.settings.vessel_report_max_total_bytes = 256 * 1024 * 1024
    with pytest.raises(VesselVisualReportError, match="artifacts are too large"):
        service._validate_outputs(output, manifest, run.id, sensor=run.sensor)


@pytest.mark.parametrize(
    ("sensor", "reported_sensor", "grid", "error"),
    [
        (VesselSensor.SENTINEL_1, "sentinel-1", "native_vv", None),
        (VesselSensor.SENTINEL_2, "sentinel-2", "native_b04", None),
        (VesselSensor.SENTINEL_1, "sentinel-1", "native_b04", "native image navigation"),
        (VesselSensor.SENTINEL_2, "sentinel-2", "native_vv", "native image navigation"),
        (VesselSensor.SENTINEL_1, "sentinel-2", "native_vv", "manifest sensor"),
        (VesselSensor.SENTINEL_2, "sentinel-1", "native_b04", "manifest sensor"),
        (VesselSensor.SENTINEL_1, None, "native_vv", "manifest sensor"),
        (VesselSensor.SENTINEL_1, "missing", "native_vv", "manifest sensor"),
        (VesselSensor.SENTINEL_2, "missing", "native_b04", None),
    ],
)
def test_output_validation_requires_the_authoritative_sensor_grid(
    tmp_path, monkeypatch, sensor, reported_sensor, grid, error
):
    service, _store, run, _renderer, _calls = _fixture(tmp_path, monkeypatch)
    report = service.render(run.id, project_id="project-1")
    cache = service._cache_dir("project-1", run.id, report.renderer_revision)
    output = tmp_path / "validated-output"
    output.mkdir()
    for resource in report.resources:
        shutil.copyfile(cache / resource.name, output / resource.name)
    manifest = dict(report.manifest)
    manifest["sensor"] = reported_sensor
    if reported_sensor == "missing":
        manifest.pop("sensor")
    manifest["display"] = {"viewer": {"pan": True}, "overview_grid": grid}
    if error:
        with pytest.raises(VesselVisualReportError, match=error) as captured:
            service._validate_outputs(output, manifest, run.id, sensor=sensor)
        assert captured.value.code == "RENDER_PROTOCOL_ERROR"
    else:
        resources = service._validate_outputs(output, manifest, run.id, sensor=sensor)
        assert {item.name for item in resources} == {item.name for item in report.resources}


def test_cache_resource_disappearing_during_verification_is_a_cache_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from geonemo.packs.maritime.vessel_detection import visual_report

    service, _store, run, _renderer, _calls = _fixture(tmp_path, monkeypatch)
    report = service.render(run.id, project_id="project-1")
    cache = service._cache_dir("project-1", run.id, report.renderer_revision)
    hash_file = visual_report._sha256_file

    def disappearing(path):
        # A rebuild removes the derived cache after lstat but before the read.
        path.unlink()
        return hash_file(path)

    monkeypatch.setattr(visual_report, "_sha256_file", disappearing)
    assert service._load_cache(cache, cached=True) is None


def test_render_is_run_only_exactly_resolved_cached_and_retrievable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _store, run, _renderer, calls = _fixture(tmp_path, monkeypatch)

    first = service.render(run.id, project_id="project-1")
    second = service.render(run.id, project_id="project-1")

    assert first.cached is False
    assert second.cached is True
    assert len(calls) == 1
    assert [item[0].value for item in calls] == ["sentinel-2"]
    assert [item["asset_id"] for item in first.manifest["bands"]] == [
        "asset-B04",
        "asset-B03",
        "asset-B02",
    ]
    assert all("/tmp/" not in json.dumps(item) for item in first.manifest["bands"])
    assert {item.name for item in first.resources} == {
        "overview.png",
        "report.md",
        "report.html",
        "manifest.json",
    }
    payload, media_type = service.read_artifact(run.id, "overview.png", project_id="project-1")
    assert payload == b"deterministic-png"
    assert media_type == "image/png"


def test_render_rejects_non_succeeded_and_changed_sentinel1_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, store, _run, _renderer, _calls = _fixture(tmp_path, monkeypatch)
    queued = store.create_run(
        project_id="project-1",
        sensor=VesselSensor.SENTINEL_2,
        source=CollectionRecordRef(collection="sentinel", record_id="queued"),
        idempotency_key="queued",
    )
    with pytest.raises(VesselVisualReportConflictError, match="succeeded"):
        service.render(queued.id, project_id="project-1")

    sentinel1 = store.create_run(
        project_id="project-1",
        sensor=VesselSensor.SENTINEL_1,
        source=CollectionRecordRef(collection="sentinel", record_id="S1_TEST"),
        idempotency_key="s1",
    )
    s2_result = store.get_result(_run.id, project_id="project-1")
    store.set_phase(sentinel1.id, phase=VesselRunPhase.SOURCE_VALIDATION, project_id="project-1")
    store.complete_run(
        sentinel1.id,
        s2_result.model_copy(update={"run_id": sentinel1.id, "sensor": VesselSensor.SENTINEL_1}),
        project_id="project-1",
    )
    with pytest.raises(VesselVisualReportError, match="S1 requires one VV"):
        service.render(sentinel1.id, project_id="project-1")


def test_renderer_failure_does_not_change_succeeded_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, store, run, renderer, _calls = _fixture(tmp_path, monkeypatch)
    renderer.write_text("raise SystemExit(9)\n", encoding="utf-8")

    with pytest.raises(VesselVisualReportError) as captured:
        service.render(run.id, project_id="project-1")

    assert captured.value.code == "RENDER_FAILED"
    assert store.get_run(run.id, project_id="project-1").status is VesselRunStatus.SUCCEEDED


def test_artifact_names_and_cached_bytes_are_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _store, run, _renderer, _calls = _fixture(tmp_path, monkeypatch)
    report = service.render(run.id, project_id="project-1")
    with pytest.raises(VesselVisualReportNotFoundError):
        service.read_artifact(run.id, "../overview.png", project_id="project-1")

    overview = next(item for item in report.resources if item.name == "overview.png")
    cache = service._cache_dir("project-1", run.id, report.renderer_revision)
    (cache / overview.name).write_bytes(b"tampered")
    with pytest.raises(VesselVisualReportNotFoundError):
        service.read_artifact(run.id, overview.name, project_id="project-1")


def test_artifact_read_verifies_all_resources_once_and_returns_verified_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from geonemo.packs.maritime.vessel_detection import visual_report

    service, _store, run, _renderer, _calls = _fixture(tmp_path, monkeypatch)
    report = service.render(run.id, project_id="project-1")
    cache = service._cache_dir("project-1", run.id, report.renderer_revision)
    requested = cache / "overview.png"
    expected = requested.read_bytes()
    file_hashes = []
    payload_hashes = []
    reads = []
    hash_file = visual_report._sha256_file
    sha256 = hashlib.sha256
    read_bytes = Path.read_bytes

    def counted_file_hash(path):
        if path.parent == cache:
            file_hashes.append(path.name)
        return hash_file(path)

    def counted_payload_hash(data=b""):
        if data == expected:
            payload_hashes.append(data)
        return sha256(data)

    def captured_bytes(path):
        payload = read_bytes(path)
        if path == requested:
            reads.append(path)
            # Change the underlying file after capture: only captured, verified
            # bytes may be served, never a later unverified filesystem read.
            path.write_bytes(b"x" * len(payload))
        return payload

    monkeypatch.setattr(visual_report, "_sha256_file", counted_file_hash)
    monkeypatch.setattr(visual_report.hashlib, "sha256", counted_payload_hash)
    monkeypatch.setattr(Path, "read_bytes", captured_bytes)
    payload, media_type = service.read_artifact(run.id, "overview.png", project_id="project-1")
    assert payload == expected and media_type == "image/png"
    assert reads == [requested]
    assert payload_hashes == [expected]
    assert sorted(file_hashes) == sorted(
        resource.name for resource in report.resources if resource.name != "overview.png"
    )


@pytest.mark.parametrize("artifact", ["overview.png", "report.html"])
@pytest.mark.parametrize("damage", ["same-size", "symlink", "missing", "disappearing"])
def test_artifact_read_rejects_requested_or_sibling_damage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifact: str, damage: str
) -> None:
    service, _store, run, _renderer, _calls = _fixture(tmp_path, monkeypatch)
    report = service.render(run.id, project_id="project-1")
    cache = service._cache_dir("project-1", run.id, report.renderer_revision)
    damaged = cache / artifact
    original = damaged.read_bytes()
    if damage == "same-size":
        damaged.write_bytes(b"x" * len(original))
    elif damage == "symlink":
        target = tmp_path / "replacement"
        target.write_bytes(original)
        damaged.unlink()
        damaged.symlink_to(target)
    elif damage == "missing":
        damaged.unlink()
    else:
        # Remove it between the size check and the read/hash, as a rebuild can.
        lstat = Path.lstat

        def disappearing(path, *args, **kwargs):
            info = lstat(path, *args, **kwargs)
            if path == damaged:
                path.unlink()
            return info

        monkeypatch.setattr(Path, "lstat", disappearing)
    with pytest.raises(VesselVisualReportNotFoundError):
        service.read_artifact(run.id, "overview.png", project_id="project-1")


def test_cleanup_is_retention_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service, _store, _run, _renderer, _calls = _fixture(tmp_path, monkeypatch)
    old = service.root / "project-1" / "old-run"
    for index in range(3):
        revision = old / (f"{index:x}" * 64)
        revision.mkdir(parents=True)
        os.utime(revision, (1, 1))

    assert service.cleanup_expired(now=time.time(), limit=2) == 2
    assert len(list(old.iterdir())) == 1


@pytest.mark.parametrize("georef", ["affine", "embedded", "annotation"])
def test_s1_report_dispatch_stages_exact_vv_and_annotation(tmp_path, monkeypatch, georef):
    from s1_fixture import s1_product

    service, store, original, renderer, calls = _fixture(tmp_path, monkeypatch)
    selected, manifest = s1_product(tmp_path, georef=georef)
    monkeypatch.setattr(
        "geonemo.packs.maritime.vessel_detection.visual_report.ManifestCollectionResolver.resolve",
        lambda _resolver, sensor, source: manifest,
    )
    run = store.create_run(
        project_id="project-1",
        sensor=VesselSensor.SENTINEL_1,
        source=manifest.source,
        idempotency_key="sar",
    )
    result = store.get_result(original.id, project_id="project-1")
    result = result.model_copy(
        update={
            "run_id": run.id,
            "sensor": VesselSensor.SENTINEL_1,
            "source": VesselSourceProvenance(
                collection=manifest.source.collection,
                record_id=manifest.source.record_id,
                product_type=manifest.product_type,
                canonical_product_name=manifest.canonical_product_name,
                inventory_sha256=manifest.inventory_sha256,
                tree_sha256=manifest.tree_sha256,
            ),
        }
    )
    store.set_phase(run.id, phase=VesselRunPhase.SOURCE_VALIDATION, project_id="project-1")
    store.complete_run(run.id, result, project_id="project-1")
    # A distinct script proves sensor dispatch, independently of S2 rendering.
    sar_renderer = tmp_path / "sar.py"
    sar_renderer.write_text(
        _FAKE_RENDERER.replace('"renderer": "fixture/1"', '"renderer": "sar-fixture/1"')
    )
    service.runtime.settings.vessel_s1_report_renderer_path = sar_renderer
    report = service.render(run.id, project_id="project-1")
    assert report.manifest["renderer"] == "sar-fixture/1"
    assert report.manifest["sensor"] == "sentinel-1"
    assert report.manifest["display"]["overview_grid"] == "native_vv"
    assert [d["band"] for d in report.manifest["bands"]] == ["VV"]
    band = report.manifest["bands"][0]
    assert band["asset_id"] == "measurement-vv"
    assert band["annotation"]["asset_id"] == "annotation-vv"
    assert (
        band["georeferencing_method"]
        == {
            "affine": "affine_crs",
            "embedded": "embedded_gcps",
            "annotation": "safe_annotation_gcps",
        }[georef]
    )
    assert service.render(run.id, project_id="project-1").cached
    assert service.read_artifact(run.id, "report.html", project_id="project-1")[0]


def test_renderer_revision_includes_shared_helper(tmp_path, monkeypatch):
    service, _, _, renderer, _ = _fixture(tmp_path, monkeypatch)
    before = service.renderer_revision
    helper = renderer.parent / "vessel_report_common.py"
    helper.write_text("# helper v1")
    assert service.renderer_revision != before
    first = service.renderer_revision
    helper.write_text("# helper v2")
    assert service.renderer_revision != first
