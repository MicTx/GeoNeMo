# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skills/geonemo-sentinel-2-vessel-detection/scripts/render_vessel_report.py"
)


def load_renderer():
    spec = importlib.util.spec_from_file_location("geonemo_render_vessels", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_bands(staging: Path, *, size: int = 64) -> list[dict[str, str]]:
    rows, columns = np.indices((size, size))
    values = {
        "B04": (rows * 5 + columns * 3 + 100).astype(np.uint16),
        "B03": (rows * 4 + columns * 2 + 200).astype(np.uint16),
        "B02": (rows * 3 + columns * 4 + 300).astype(np.uint16),
    }
    descriptors = []
    for band, data in values.items():
        name = f"{band}.tif"
        path = staging / name
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=size,
            height=size,
            count=1,
            dtype="uint16",
            crs="EPSG:4326",
            transform=from_origin(4.0, 52.0, 0.001, 0.001),
            nodata=0,
        ) as dataset:
            dataset.write(data, 1)
        descriptors.append({
            "band": band,
            "collection": "sentinel-2-l2a",
            "record_id": "S2A-VISUAL",
            "asset_id": f"visual-{band.lower()}",
            "media_contract_version": "2.0",
            "media_type": "image/tiff",
            "media_role": "source",
            "georeferencing_method": "affine_crs",
            "file": name,
            "sha256": digest(path),
        })
    return descriptors


def candidate(identifier: str, longitude: float, latitude: float, confidence: float = 0.8) -> dict[str, object]:
    return {
        "id": identifier,
        "classification": "vessel_candidate",
        "geometry": {"type": "Point", "coordinates": [longitude, latitude]},
        "confidence": confidence,
        "score_type": "uncalibrated_model_score",
        "calibrated": False,
    }


def result_page(
    detections: list[dict[str, object]],
    *,
    total: int | None = None,
    next_cursor: str | None = None,
) -> dict[str, object]:
    return {
        "schema_version": "vessel-detection-result/v1",
        "run_id": "run-visual",
        "sensor": "sentinel-2",
        "source": {
            "collection": "sentinel-2-l2a",
            "record_id": "S2A-VISUAL",
            "product_type": "S2MSI2A",
            "canonical_product_name": "S2A-VISUAL.SAFE",
            "inventory_sha256": "a" * 64,
            "tree_sha256": "b" * 64,
        },
        "detections": detections,
        "total": len(detections) if total is None else total,
        "next_cursor": next_cursor,
        "limitations": ["Synthetic fixture only."],
        "provenance": {
            "service_version": "1.0.0",
            "tool_version": "1.0.0",
            "preprocessing_profile": "s2-nine-band-l2a-v1",
            "model": "s2-vessel-detector",
            "model_revision": "2026-09",
            "checkpoint_sha256": "c" * 64,
            "worker_image": f"registry.example/s2-worker@sha256:{'d' * 64}",
        },
        "completed_at": "2026-09-18T12:00:00Z",
    }


def prepare(tmp_path: Path, detections: list[dict[str, object]] | None = None) -> tuple[Path, dict[str, object]]:
    staging = tmp_path / "staging"
    (staging / "out").mkdir(parents=True)
    bands = write_bands(staging)
    detections = detections if detections is not None else [candidate("candidate-001", 4.032, 51.968)]
    return staging, {"result_pages": [result_page(detections)], "bands": bands}


def run_renderer(staging: Path, payload: dict[str, object]) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "render",
            "--staging-dir",
            str(staging),
            "--output-dir",
            "out",
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    return completed, json.loads(completed.stdout)


def test_renders_true_color_overview_candidate_sheet_and_reports(tmp_path: Path) -> None:
    staging, payload = prepare(tmp_path)

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 0, completed.stderr
    assert response["status"] == "complete"
    manifest = response["data"]["manifest"]
    assert manifest["schema_version"] == "vessel-detection-visual-report/v1"
    assert set(manifest["renderer_runtime"]) == {"numpy", "pillow", "rasterio"}
    assert [item["band"] for item in manifest["bands"]] == ["B04", "B03", "B02"]
    assert manifest["counts"] == {
        "detector_total": 1,
        "table_candidates": 1,
        "rendered_markers": 1,
        "visualized_candidates": 1,
        "skipped_candidates": 0,
    }
    assert manifest["display"]["normalization"] == "per_band_p02_p98_on_bounded_sampling_grid"
    assert manifest["display"]["overview_grid"] == "native_b04"
    assert manifest["display"]["source_width"] == 64
    assert manifest["display"]["source_height"] == 64
    assert manifest["display"]["marker"] == {
        "shape": "hollow_circle",
        "radius_source_pixels": 20,
        "line_width_source_pixels": 3,
        "clear_center_radius_source_pixels": 10,
    }
    assert (staging / "out/overview.png").is_file()
    assert (staging / "out/candidate-sheet-001.png").is_file()
    assert (staging / "out/report.md").is_file()
    assert (staging / "out/report.html").is_file()
    assert digest(staging / "out/manifest.json") == response["data"]["manifest_sha256"]
    report = (staging / "out/report.md").read_text(encoding="utf-8")
    assert "do not independently validate vessel presence" in report
    page = (staging / "out/report.html").read_text(encoding="utf-8")
    assert "Wheel: zoom" in page
    assert "Confidence" in page
    assert "candidate-001" in page
    assert '"unbounded_overzoom":true' in page
    with Image.open(staging / "out/overview.png") as overview:
        assert overview.size == (64, 64)


def test_zero_detections_produces_overview_without_candidate_sheets(tmp_path: Path) -> None:
    staging, payload = prepare(tmp_path, [])

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 0, completed.stderr
    assert response["data"]["manifest"]["counts"]["detector_total"] == 0
    assert list((staging / "out").glob("candidate-sheet-*.png")) == []


def test_multiple_exact_pages_are_preserved_and_exhausted(tmp_path: Path) -> None:
    staging, payload = prepare(tmp_path)
    first = result_page([candidate("candidate-001", 4.02, 51.98)], total=2, next_cursor="opaque-next")
    second = result_page([candidate("candidate-002", 4.04, 51.96)], total=2)
    payload["result_pages"] = [first, second]

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 0, completed.stderr
    manifest = response["data"]["manifest"]
    assert len(manifest["result_page_sha256"]) == 2
    assert [item["id"] for item in manifest["candidate_visualization"]] == [
        "candidate-001",
        "candidate-002",
    ]


@pytest.mark.parametrize("failure", ["incomplete", "duplicate", "open_cursor", "source_mismatch", "checksum"])
def test_rejects_invalid_lineage_and_media(tmp_path: Path, failure: str) -> None:
    staging, payload = prepare(tmp_path)
    if failure == "incomplete":
        payload["result_pages"] = [result_page(payload["result_pages"][0]["detections"], total=2)]
    elif failure == "duplicate":
        row = candidate("candidate-001", 4.03, 51.97)
        payload["result_pages"] = [result_page([row, row], total=2)]
    elif failure == "open_cursor":
        payload["result_pages"][0]["next_cursor"] = "not-terminal"
    elif failure == "source_mismatch":
        payload["bands"][0]["record_id"] = "S2A-OTHER"
    else:
        payload["bands"][0]["sha256"] = "0" * 64

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 2
    assert response["ok"] is False
    assert list((staging / "out").iterdir()) == []


def test_rejects_symlink_and_external_sidecar(tmp_path: Path) -> None:
    staging, payload = prepare(tmp_path)
    original = staging / "B04.tif"
    renamed = staging / "B04-real.tif"
    original.rename(renamed)
    original.symlink_to(renamed.name)
    payload["bands"][0]["sha256"] = digest(renamed)

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 2
    assert "non-symlink" in response["error"]["message"]

    original.unlink()
    renamed.rename(original)
    (staging / "B04.tif.aux.xml").write_text("<PAMDataset/>\n", encoding="utf-8")
    completed, response = run_renderer(staging, payload)
    assert completed.returncode == 2
    assert "sidecar" in response["error"]["message"]


def test_candidate_outside_raster_is_warned_without_changing_detector_total(tmp_path: Path) -> None:
    staging, payload = prepare(tmp_path, [candidate("candidate-outside", 10.0, 10.0)])

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 0, completed.stderr
    manifest = response["data"]["manifest"]
    assert manifest["counts"]["detector_total"] == 1
    assert manifest["counts"]["rendered_markers"] == 0
    assert manifest["counts"]["skipped_candidates"] == 1
    assert "outside_raster" in " ".join(manifest["warnings"])


def test_candidate_limit_is_presentation_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    renderer = load_renderer()
    monkeypatch.setattr(renderer, "MAX_VISUALIZED_CANDIDATES", 2)
    detections = [
        candidate(f"candidate-{index}", 4.02 + index * 0.005, 51.98 - index * 0.005)
        for index in range(1, 4)
    ]
    staging, payload = prepare(tmp_path, detections)
    result = renderer.parse_pages(payload["result_pages"])
    parsed = {
        "result": result,
        "bands": renderer.parse_bands(staging, payload["bands"], result["source"]),
    }

    response = renderer.render(parsed, staging / "out", "out")

    manifest = response["data"]["manifest"]
    assert manifest["counts"]["detector_total"] == 3
    assert manifest["truncated"] is True
    assert [item["id"] for item in manifest["candidate_visualization"]] == [
        "candidate-1",
        "candidate-2",
    ]
    page = (staging / "out/report.html").read_text(encoding="utf-8")
    assert "candidate-1" in page
    assert "candidate-2" in page
    assert "candidate-3" in page


def test_hollow_markers_preserve_overlapping_candidate_centers(tmp_path: Path) -> None:
    detections = [
        candidate("candidate-center", 4.032, 51.968),
        candidate("candidate-on-ring", 4.052, 51.968),
    ]
    staging, payload = prepare(tmp_path, detections)

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 0, completed.stderr
    assert response["data"]["manifest"]["counts"]["rendered_markers"] == 2
    renderer = load_renderer()
    channels = []
    masks = []
    for band in ("B04", "B03", "B02"):
        with rasterio.open(staging / f"{band}.tif") as dataset:
            channels.append(dataset.read(1).astype(np.float32))
            masks.append(dataset.read_masks(1) > 0)
    expected, _stretches = renderer.stretch_rgb(channels, np.logical_and.reduce(masks))
    with Image.open(staging / "out/overview.png") as overview:
        pixels = np.asarray(overview)
    assert np.array_equal(pixels[22:43, 22:43], expected[22:43, 22:43])
    assert np.array_equal(pixels[22:43, 42:63], expected[22:43, 42:63])
    assert tuple(pixels[12, 32]) == (255, 255, 0)


def test_aligns_a_different_source_grid_and_pads_edge_chip(tmp_path: Path) -> None:
    staging, payload = prepare(
        tmp_path, [candidate("candidate-edge", 4.001, 51.999)]
    )
    green = staging / "B03.tif"
    values = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32) + 1
    with rasterio.open(
        green,
        "w",
        driver="GTiff",
        width=32,
        height=32,
        count=1,
        dtype="uint16",
        crs="EPSG:4326",
        transform=from_origin(4.0, 52.0, 0.002, 0.002),
        nodata=0,
    ) as dataset:
        dataset.write(values, 1)
    payload["bands"][1]["sha256"] = digest(green)

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 0, completed.stderr
    assert response["data"]["manifest"]["counts"]["rendered_markers"] == 1
    sheet = Image.open(staging / "out/candidate-sheet-001.png")
    assert sheet.size == (1280, 1136)


def test_nodata_candidate_is_reported_without_a_chip(tmp_path: Path) -> None:
    staging, payload = prepare(
        tmp_path, [candidate("candidate-nodata", 4.032, 51.968)]
    )
    blue = staging / "B02.tif"
    with rasterio.open(blue, "r+") as dataset:
        values = dataset.read(1)
        values[30:35, 30:35] = 0
        dataset.write(values, 1)
    payload["bands"][2]["sha256"] = digest(blue)

    completed, response = run_renderer(staging, payload)

    assert completed.returncode == 0, completed.stderr
    manifest = response["data"]["manifest"]
    assert manifest["counts"]["skipped_candidates"] == 1
    assert "nodata" in " ".join(manifest["warnings"])
    assert list((staging / "out").glob("candidate-sheet-*.png")) == []


def test_rgb_channel_order_is_b04_b03_b02() -> None:
    renderer = load_renderer()
    valid = np.ones((2, 3), dtype=bool)
    red = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.float32)
    green = np.array([[5, 4, 3], [2, 1, 0]], dtype=np.float32)
    blue = np.array([[0, 2, 4], [1, 3, 5]], dtype=np.float32)

    rgb, stretches = renderer.stretch_rgb([red, green, blue], valid)

    assert [item["band"] for item in stretches] == ["B04", "B03", "B02"]
    assert rgb[0, 0, 0] < rgb[-1, -1, 0]
    assert rgb[0, 0, 1] > rgb[-1, -1, 1]
    assert rgb[0, 1, 2] < rgb[0, 2, 2]


def test_repeated_inputs_produce_identical_artifacts(tmp_path: Path) -> None:
    first_stage, first_payload = prepare(tmp_path / "first")
    second_stage, second_payload = prepare(tmp_path / "second")

    first_result, first_response = run_renderer(first_stage, first_payload)
    second_result, second_response = run_renderer(second_stage, second_payload)

    assert first_result.returncode == second_result.returncode == 0
    first_artifacts = first_response["data"]["manifest"]["artifacts"]
    second_artifacts = second_response["data"]["manifest"]["artifacts"]
    assert [(item["kind"], item["sha256"]) for item in first_artifacts] == [
        (item["kind"], item["sha256"]) for item in second_artifacts
    ]
    assert first_response["data"]["manifest_sha256"] == second_response["data"]["manifest_sha256"]


def artifact_input(staging, payload):
    import copy
    page = copy.deepcopy(payload.pop("result_pages")[0])
    aggregate = {k: v for k, v in page.items() if k != "next_cursor"}
    renderer = load_renderer()
    extension = {k: v for k, v in aggregate.items() if k != "schema_version"}
    extension.update(service_result_schema=aggregate["schema_version"], analysis_digest=renderer.sha256_bytes(renderer.canonical(aggregate)),
                     page_digests=[renderer.sha256_bytes(renderer.canonical(page))])
    payload["artifact"] = {"artifact_id": "gkb_saved", "content_hash": "c"*64,
                           "metadata": {"gkb_schema": "1.0", "artifact_id": "gkb_saved", "kind": "observation", "document_type": "finding", "extensions": {"geonemo.ship-detection/v4": extension}}}
    rows = [{"asset_id": band["asset_id"], "spectral_band": band["band"], "resolution_m": 10, "semantic_role": "measurement", "sha256": band["sha256"], "byte_size": (staging/band["file"]).stat().st_size} for band in payload["bands"]]
    payload["media_receipts"] = {"discovery": {"media_contract_version": "2.1"}, "manifest": {"source": extension["source"], "complete": True}, "inspection": rows, "downloads": [{**row, "http_role": "manifest"} for row in rows]}
    return payload


@pytest.mark.parametrize("count", [0, 478])
def test_saved_artifact_renders_without_original_pages(tmp_path, count):
    staging, payload = prepare(tmp_path, [candidate(f"saved-{i}", 4.032, 51.968) for i in range(count)])
    payload = artifact_input(staging, payload)
    completed, result = run_renderer(staging, payload)
    assert completed.returncode == 0, completed.stderr
    manifest = result["data"]["manifest"]
    assert manifest["artifact"]["artifact_id"] == "gkb_saved"
    assert manifest["counts"]["table_candidates"] == count
    page = (staging / "out/report.html").read_text()
    assert "geonemo-ship-report-ready" in page
    for i in range(count): assert f'saved-{i}' in page
    assert "result_pages" not in payload


@pytest.mark.parametrize("field,value", [("http_role", "source"), ("semantic_role", "source"), ("resolution_m", 20), ("sha256", "d"*64)])
def test_artifact_renderer_rejects_invalid_media_roles_and_receipts(tmp_path, field, value):
    staging, payload = prepare(tmp_path)
    payload = artifact_input(staging, payload)
    payload["media_receipts"]["downloads"][0][field] = value
    completed, result = run_renderer(staging, payload)
    assert completed.returncode == 2
    assert result["status"] == "error"
