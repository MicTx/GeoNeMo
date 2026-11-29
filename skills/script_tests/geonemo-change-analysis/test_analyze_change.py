# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skills/geonemo-change-analysis/scripts/analyze_change.py"
)


def write_raster(
    path: Path,
    data: np.ndarray,
    *,
    nodata: int | None = 0,
    transform: object | None = None,
) -> None:
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    driver = "JP2OpenJPEG" if path.suffix.casefold() in {".jp2", ".j2k"} else "GTiff"
    profile: dict[str, object] = {
        "driver": driver,
        "width": data.shape[2],
        "height": data.shape[1],
        "count": data.shape[0],
        "dtype": data.dtype,
        "crs": "EPSG:6933",
        "transform": transform or from_origin(0, data.shape[1], 1, 1),
    }
    if driver == "GTiff":
        profile["nodata"] = nodata
    with rasterio.open(
        path,
        "w",
        **profile,
    ) as dataset:
        dataset.write(data)


def raster_source(record_id: str, filename: str) -> dict[str, str]:
    media_type = "image/jp2" if Path(filename).suffix.casefold() in {".jp2", ".j2k"} else "image/tiff"
    return {
        "collection": "imagery",
        "record_id": record_id,
        "file": filename,
        "asset_id": f"{record_id}-asset",
        "media_contract_version": "2.0",
        "media_type": media_type,
        "media_role": "manifest",
        "georeferencing_method": "affine_crs",
    }


def run_analysis(
    tmp_path: Path,
    before: np.ndarray,
    after: np.ndarray,
    extension: str = ".tif",
    **controls: object,
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    staging = tmp_path / "staging"
    output = staging / "out"
    staging.mkdir()
    output.mkdir()
    before_name = "before" + extension
    after_name = "after" + extension
    write_raster(staging / before_name, before)
    write_raster(staging / after_name, after)
    payload: dict[str, object] = {
        "before": raster_source("before", before_name),
        "after": raster_source("after", after_name),
        **controls,
    }
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "analyze",
            "--staging-dir",
            str(staging),
            "--output-dir",
            "out",
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=tmp_path,
        timeout=30,
        check=False,
    )
    return result, json.loads(result.stdout)


def gradient(size: int) -> np.ndarray:
    rows, columns = np.indices((size, size))
    return (rows + columns + 1).astype(np.uint16)


def load_script_module() -> object:
    spec = importlib.util.spec_from_file_location("geonemo_analyze_change", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reports_no_material_change_for_identical_observable_scenes(tmp_path: Path) -> None:
    scene = gradient(64)

    result, output = run_analysis(tmp_path, scene, scene.copy(), threshold=0.2)

    assert result.returncode == 0, result.stderr
    assert output["data"]["schema_version"] == "geo_change.v3"
    assert output["data"]["before"]["asset_id"] == "before-asset"
    assert output["status"] == "no_material_change"
    assert output["data"]["measurement"]["changed_pixels"] == 0
    assert output["data"]["regions"] == []
    assert {item["kind"] for item in output["data"]["evidence"]} == {
        "normalized_absolute_difference",
        "thresholded_change_mask",
    }


def test_analyzes_self_contained_jpeg2000_pair(tmp_path: Path) -> None:
    scene = np.full((64, 64), 100, dtype=np.uint8)

    result, output = run_analysis(
        tmp_path, scene, scene.copy(), extension=".jp2", threshold=0.2
    )

    assert result.returncode == 0, result.stderr
    assert output["status"] == "no_material_change"
    assert output["data"]["measurement"]["changed_pixels"] == 0


def test_detects_bounded_local_change(tmp_path: Path) -> None:
    before = gradient(64)
    after = before.copy()
    after[20:44, 20:44] += 300

    result, output = run_analysis(
        tmp_path,
        before,
        after,
        threshold=0.25,
        minimum_region_pixels=16,
    )

    assert result.returncode == 0, result.stderr
    assert output["status"] == "detected"
    assert output["data"]["measurement"]["changed_pixels"] >= 16
    assert output["data"]["measurement"]["changed_fraction_of_observable"] > 0
    assert output["data"]["regions"]
    assert all(len(item["bbox_wgs84"]) == 4 for item in output["data"]["regions"])


def test_disconnected_region_inside_polygon_hole_does_not_affect_severity() -> None:
    module = load_script_module()
    changed = np.zeros((9, 9), dtype=bool)
    changed[1:8, 1] = True
    changed[1:8, 7] = True
    changed[1, 1:8] = True
    changed[7, 1:8] = True
    changed[4, 4] = True
    severity = np.zeros((9, 9), dtype=np.float32)
    severity[changed] = 0.2
    severity[4, 4] = 1.0

    regions, truncated = module.regions(
        changed,
        severity,
        from_origin(0, 9, 1, 1),
        minimum=1,
        limit=10,
    )

    assert truncated is False
    assert len(regions) == 2
    assert regions[0]["pixel_count"] == 24
    assert regions[0]["mean_severity"] == pytest.approx(0.2)
    assert regions[0]["maximum_severity"] == pytest.approx(0.2)
    assert regions[1]["pixel_count"] == 1
    assert regions[1]["mean_severity"] == pytest.approx(1.0)


def test_regions_keep_only_the_ranked_top_k() -> None:
    module = load_script_module()
    changed = np.zeros((15, 15), dtype=bool)
    changed[1:4, 1:4] = True
    changed[7:9, 7:9] = True
    changed[12, 12] = True
    severity = np.zeros((15, 15), dtype=np.float32)
    severity[1:4, 1:4] = 0.1
    severity[7:9, 7:9] = 0.2
    severity[12, 12] = 0.9

    regions, truncated = module.regions(
        changed,
        severity,
        from_origin(0, 15, 1, 1),
        minimum=1,
        limit=2,
    )

    assert truncated is True
    assert [region["pixel_count"] for region in regions] == [9, 4]


def test_regions_fail_closed_at_the_component_scan_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    monkeypatch.setattr(module, "MAX_COMPONENTS_SCANNED", 3)
    changed = np.zeros((7, 7), dtype=bool)
    changed[1, 1] = changed[1, 4] = changed[4, 1] = changed[4, 4] = True
    severity = changed.astype(np.float32)

    with pytest.raises(module.InputError, match="component safety limit"):
        module.regions(
            changed,
            severity,
            from_origin(0, 7, 1, 1),
            minimum=1,
            limit=2,
        )


def test_low_observable_coverage_is_indeterminate(tmp_path: Path) -> None:
    scene = np.zeros((20, 20), dtype=np.uint16)
    scene[2:7, 2:7] = gradient(5)

    result, output = run_analysis(tmp_path, scene, scene.copy(), minimum_region_pixels=1)

    assert result.returncode == 0, result.stderr
    assert output["status"] == "indeterminate"
    assert output["data"]["quality"]["observable_pixels"] < 100
    assert output["data"]["measurement"]["changed_pixels"] == 0


def test_grid_is_coarsened_within_requested_pixel_bound(tmp_path: Path) -> None:
    scene = gradient(128)

    result, output = run_analysis(tmp_path, scene, scene.copy(), max_pixels=10_000)

    assert result.returncode == 0, result.stderr
    grid = output["data"]["grid"]
    assert grid["coarsened"] is True
    assert grid["width"] * grid["height"] <= 10_000
    assert output["warnings"] == ["analysis grid was coarsened to honor max_pixels"]


def test_unequal_footprints_require_meaningful_source_coverage(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    output_dir = staging / "out"
    output_dir.mkdir(parents=True)
    wide = gradient(200)
    sliver = gradient(200)[:, :1]
    write_raster(staging / "before.tif", wide, transform=from_origin(0, 200, 1, 1))
    write_raster(staging / "after.tif", sliver, transform=from_origin(199, 200, 1, 1))
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "analyze",
            "--staging-dir",
            str(staging),
            "--output-dir",
            "out",
        ],
        input=json.dumps({
            "before": raster_source("before", "before.tif"),
            "after": raster_source("after", "after.tif"),
            "minimum_region_pixels": 1,
        }),
        text=True,
        capture_output=True,
        cwd=tmp_path,
        timeout=30,
        check=False,
    )
    response = json.loads(result.stdout)

    assert result.returncode == 0, result.stderr
    assert response["status"] == "indeterminate"
    quality = response["data"]["quality"]
    assert quality["observable_pixels"] >= 100
    assert quality["source_observable_coverage"]["before"] == 0.005
    assert quality["source_observable_coverage"]["after"] == 1.0
    assert quality["minimum_source_observable_coverage"] == 0.005


def test_extreme_aspect_ratio_grid_stays_within_pixel_bound(tmp_path: Path) -> None:
    scene = np.arange(1, 100_001, dtype=np.uint32).reshape(1, 100_000)

    result, output = run_analysis(tmp_path, scene, scene.copy(), max_pixels=10_000)

    assert result.returncode == 0, result.stderr
    grid = output["data"]["grid"]
    assert grid["coarsened"] is True
    assert grid["width"] * grid["height"] <= 10_000


def test_change_analysis_rejects_unbounded_band_count(tmp_path: Path) -> None:
    before = np.ones((17, 4, 4), dtype=np.uint8)
    after = np.ones((17, 4, 4), dtype=np.uint8)

    result, output = run_analysis(tmp_path, before, after)

    assert result.returncode == 2
    assert output["ok"] is False
    assert "exceeds raster bounds" in output["error"]["message"]


def test_rejects_output_symlink_that_escapes_staging(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    outside = tmp_path / "outside"
    staging.mkdir()
    outside.mkdir()
    (staging / "out").symlink_to(outside, target_is_directory=True)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "analyze",
            "--staging-dir",
            str(staging),
            "--output-dir",
            "out",
        ],
        input="{}",
        text=True,
        capture_output=True,
        cwd=tmp_path,
        timeout=30,
        check=False,
    )
    output = json.loads(result.stdout)

    assert result.returncode == 2
    assert output["ok"] is False
    assert "beneath staging" in output["error"]["message"]
    assert list(outside.iterdir()) == []


def test_rejects_preexisting_output_file_symlink(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    output = staging / "out"
    outside = tmp_path / "outside.png"
    output.mkdir(parents=True)
    outside.write_bytes(b"unchanged")
    (output / "difference.png").symlink_to(outside)
    scene = gradient(16)
    write_raster(staging / "before.tif", scene)
    write_raster(staging / "after.tif", scene)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "analyze",
            "--staging-dir",
            str(staging),
            "--output-dir",
            "out",
        ],
        input=json.dumps({
            "before": raster_source("before", "before.tif"),
            "after": raster_source("after", "after.tif"),
        }),
        text=True,
        capture_output=True,
        cwd=tmp_path,
        timeout=30,
        check=False,
    )
    response = json.loads(result.stdout)

    assert result.returncode == 2
    assert response["ok"] is False
    assert "empty" in response["error"]["message"]
    assert outside.read_bytes() == b"unchanged"
