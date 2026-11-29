# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


SKILL_DIR = Path(__file__).resolve().parents[2] / "skills/geonemo-imagery-discovery"
BBOX_SCRIPT = SKILL_DIR / "scripts" / "analyze_bbox_overlap.py"
RASTER_SCRIPT = SKILL_DIR / "scripts" / "verify_raster_overlap.py"


def run_script(
    script: Path,
    command: str,
    payload: dict[str, object],
    *arguments: str,
    cwd: Path,
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    result = subprocess.run(
        [sys.executable, str(script), command, *arguments],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=cwd,
        timeout=30,
        check=False,
    )
    return result, json.loads(result.stdout)


def catalog_records() -> list[dict[str, object]]:
    return [
        {"collection": "imagery", "record_id": "a", "bbox": [0, 0, 4, 4]},
        {"collection": "imagery", "record_id": "b", "bbox": [0, 0, 4, 4]},
        {"collection": "imagery", "record_id": "c", "bbox": [0, 0, 3, 3]},
        {"collection": "imagery", "record_id": "d", "bbox": [0, 0, 2, 2]},
    ]


def write_masked_raster(
    path: Path,
    data: np.ndarray,
    *,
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
        profile["nodata"] = 0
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


def test_extent_names_longitude_first_axes_and_rejects_coverage_claim(tmp_path: Path) -> None:
    result, output = run_script(
        BBOX_SCRIPT,
        "extent",
        {
            "collection": "strait-most-recent-500gb",
            "record_count": 592,
            "bounds": [44.503231, 20.666439116955395, 64.930779, 31.770567],
        },
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["data"]["bbox_order"] == ["west", "south", "east", "north"]
    assert output["data"]["named_bounds"] == {
        "west": 44.503231,
        "south": 20.666439116955395,
        "east": 64.930779,
        "north": 31.770567,
    }
    assert output["data"]["coverage_semantics"] == "envelope_only_not_continuous_coverage"
    assert output["data"]["place_name_basis"] == "not_evaluated"
    assert output["warnings"]


def test_hotspots_derives_bbox_from_authoritative_geojson(tmp_path: Path) -> None:
    records = [
        {
            "collection": "imagery",
            "record_id": "polygon",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[55, 25], [56, 25], [56, 26], [55, 26], [55, 25]]],
            },
        },
        {
            "collection": "imagery",
            "record_id": "bbox",
            "bbox": [55.5, 25.5, 56.5, 26.5],
        },
    ]

    result, output = run_script(
        BBOX_SCRIPT,
        "hotspots",
        {"records": records, "minimum_count": 2},
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["data"]["bbox_order"] == ["west", "south", "east", "north"]
    assert output["data"]["hotspots"][0]["bbox"] == [55.5, 25.5, 56.0, 26.0]


def test_overlap_results_emit_presentation_safe_named_coordinates(tmp_path: Path) -> None:
    bbox = [50.836071, 28.509369, 51.080563, 28.912569]
    records = [
        {"collection": "imagery", "record_id": record_id, "bbox": bbox}
        for record_id in ("a", "b")
    ]

    hotspot_result, hotspot_output = run_script(
        BBOX_SCRIPT,
        "hotspots",
        {"records": records, "minimum_count": 2},
        cwd=tmp_path,
    )
    aligned_result, aligned_output = run_script(
        BBOX_SCRIPT,
        "aligned-sets",
        {"records": records, "set_size": 2},
        cwd=tmp_path,
    )

    assert hotspot_result.returncode == 0, hotspot_result.stderr
    assert aligned_result.returncode == 0, aligned_result.stderr
    expected = {
        "named_bounds": {
            "west_longitude": 50.836071,
            "south_latitude": 28.509369,
            "east_longitude": 51.080563,
            "north_latitude": 28.912569,
        },
        "center": {"longitude": 50.958317, "latitude": 28.710969},
        "display_location": (
            "28.509369° N to 28.912569° N; 50.836071° E to 51.080563° E"
        ),
    }
    assert hotspot_output["data"]["hotspots"][0]["location"] == expected
    assert aligned_output["data"]["sets"][0]["common_location"] == expected
    assert hotspot_output["data"]["geojson"]["features"][0]["properties"]["location"] == expected


def test_raster_overlap_accepts_self_contained_jpeg2000(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    pixels = np.full((32, 32), 100, dtype=np.uint8)
    write_masked_raster(staging / "left.jp2", pixels)
    write_masked_raster(staging / "right.jp2", pixels)

    result, output = run_script(
        RASTER_SCRIPT,
        "verify",
        {
            "rasters": [
                raster_source("left", "left.jp2"),
                raster_source("right", "right.jp2"),
            ]
        },
        "--staging-dir",
        str(staging),
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["status"] == "complete"
    assert output["data"]["valid_mask_iou"] == pytest.approx(1.0)
    assert output["data"]["rasters"][0]["asset_id"] == "left-asset"
    assert output["data"]["rasters"][0]["media_contract_version"] == "2.0"


def test_raster_overlap_rejects_incompatible_media_contract(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    pixels = np.full((8, 8), 1, dtype=np.uint8)
    write_masked_raster(staging / "left.tif", pixels)
    write_masked_raster(staging / "right.tif", pixels)
    left = raster_source("left", "left.tif")
    left["media_contract_version"] = "1.0"

    result, output = run_script(
        RASTER_SCRIPT,
        "verify",
        {"rasters": [left, raster_source("right", "right.tif")]},
        "--staging-dir",
        str(staging),
        cwd=tmp_path,
    )

    assert result.returncode == 2
    assert "compatible 2.x" in output["error"]["message"]


def test_aligned_sets_are_ranked_deterministically_before_limit(tmp_path: Path) -> None:
    result, output = run_script(
        BBOX_SCRIPT,
        "aligned-sets",
        {"records": catalog_records(), "set_size": 2, "rank_by": "alignment", "limit": 2},
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["ok"] is True
    assert output["truncated"] is True
    assert output["data"]["exactness"] == "exact_within_candidates"
    assert output["data"]["evaluation_truncated"] is False
    assert output["data"]["result_limit_applied"] is True
    assert output["warnings"] == []
    ranked_ids = [
        [record["record_id"] for record in item["records"]]
        for item in output["data"]["sets"]
    ]
    assert ranked_ids == [["a", "b"], ["a", "c"]]
    assert output["data"]["sets"][0]["minimum_common_coverage"] == 1.0


def test_aligned_sets_reports_combination_bound(tmp_path: Path) -> None:
    result, output = run_script(
        BBOX_SCRIPT,
        "aligned-sets",
        {
            "records": catalog_records(),
            "set_size": 2,
            "limit": 20,
            "max_combinations": 2,
        },
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["truncated"] is True
    assert output["data"]["evaluated_combinations"] == 2
    assert output["data"]["exactness"] == "best_evaluated"
    assert output["data"]["evaluation_truncated"] is True
    assert output["warnings"] == ["combination evaluation stopped at max_combinations"]


def test_aligned_sets_streams_exact_top_k_across_many_matches(tmp_path: Path) -> None:
    records = [
        {
            "collection": "imagery",
            "record_id": f"record-{index:03d}",
            "bbox": [0, 0, 4, 4],
        }
        for index in range(200)
    ]
    result, output = run_script(
        BBOX_SCRIPT,
        "aligned-sets",
        {"records": records, "set_size": 2, "rank_by": "alignment", "limit": 3},
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["truncated"] is True
    assert output["data"]["evaluated_combinations"] == 19_900
    assert output["data"]["result_limit_applied"] is True
    assert [
        [record["record_id"] for record in item["records"]]
        for item in output["data"]["sets"]
    ] == [
        ["record-000", "record-001"],
        ["record-000", "record-002"],
        ["record-000", "record-003"],
    ]


def test_hotspots_streams_exact_top_k_across_many_support_sets(tmp_path: Path) -> None:
    records = []
    for index in range(100):
        bbox = [float(index), 0.0, float(index) + 0.5, 1.0]
        for suffix in ("a", "b"):
            records.append(
                {
                    "collection": "imagery",
                    "record_id": f"pair-{index:03d}-{suffix}",
                    "bbox": bbox,
                }
            )
    result, output = run_script(
        BBOX_SCRIPT,
        "hotspots",
        {"records": records, "minimum_count": 2, "limit": 3},
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["truncated"] is True
    assert output["data"]["maximum_depth"] == 2
    assert [
        [record["record_id"] for record in item["records"]]
        for item in output["data"]["hotspots"]
    ] == [
        ["pair-000-a", "pair-000-b"],
        ["pair-001-a", "pair-001-b"],
        ["pair-002-a", "pair-002-b"],
    ]


def test_raster_overlap_uses_nodata_masks_and_coarsens_to_bound(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    left = np.zeros((200, 200), dtype=np.uint8)
    right = np.zeros((200, 200), dtype=np.uint8)
    left[:, :100] = 1
    right[:100, :] = 1
    write_masked_raster(staging / "left.tif", left)
    write_masked_raster(staging / "right.tif", right)

    result, output = run_script(
        RASTER_SCRIPT,
        "verify",
        {
            "rasters": [
                raster_source("left", "left.tif"),
                raster_source("right", "right.tif"),
            ],
            "max_pixels": 10_000,
        },
        "--staging-dir",
        str(staging),
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["status"] == "complete"
    data = output["data"]
    assert data["geometry_basis"] == "reprojected_dataset_valid_masks"
    assert data["grid"]["coarsened"] is True
    assert data["grid"]["width"] * data["grid"]["height"] <= 10_000
    assert data["valid_overlap_pixels"] < data["valid_union_pixels"]
    assert data["valid_mask_iou"] == pytest.approx(1 / 3, abs=0.02)
    assert output["warnings"] == ["analysis grid was coarsened to honor max_pixels"]


def test_raster_overlap_uses_union_extent_for_unequal_footprints(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    write_masked_raster(
        staging / "wide.tif",
        np.ones((10, 10), dtype=np.uint8),
        transform=from_origin(0, 10, 1, 1),
    )
    write_masked_raster(
        staging / "sliver.tif",
        np.ones((10, 1), dtype=np.uint8),
        transform=from_origin(9, 10, 1, 1),
    )

    result, output = run_script(
        RASTER_SCRIPT,
        "verify",
        {
            "rasters": [
                raster_source("wide", "wide.tif"),
                raster_source("sliver", "sliver.tif"),
            ]
        },
        "--staging-dir",
        str(staging),
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    data = output["data"]
    assert data["extent_basis"] == "union_of_authoritative_raster_extents"
    assert data["valid_overlap_pixels"] == 10
    assert data["valid_union_pixels"] == 100
    assert data["valid_mask_iou"] == pytest.approx(0.1)
    assert data["minimum_valid_coverage"] == pytest.approx(0.1)
    assert {item["record_id"]: item["overlap_coverage"] for item in data["rasters"]} == {
        "wide": pytest.approx(0.1),
        "sliver": pytest.approx(1.0),
    }


def test_extreme_aspect_ratio_grid_stays_within_pixel_bound(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    pixels = np.ones((1, 100_000), dtype=np.uint8)
    write_masked_raster(staging / "one.tif", pixels)
    write_masked_raster(staging / "two.tif", pixels)

    result, output = run_script(
        RASTER_SCRIPT,
        "verify",
        {
            "rasters": [
                raster_source("one", "one.tif"),
                raster_source("two", "two.tif"),
            ],
            "max_pixels": 10_000,
        },
        "--staging-dir",
        str(staging),
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    grid = output["data"]["grid"]
    assert grid["coarsened"] is True
    assert grid["width"] * grid["height"] <= 10_000


def test_raster_overlap_rejects_unbounded_band_count(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    write_masked_raster(staging / "many.tif", np.ones((17, 4, 4), dtype=np.uint8))
    write_masked_raster(staging / "one.tif", np.ones((4, 4), dtype=np.uint8))

    result, output = run_script(
        RASTER_SCRIPT,
        "verify",
        {
            "rasters": [
                raster_source("many", "many.tif"),
                raster_source("one", "one.tif"),
            ]
        },
        "--staging-dir",
        str(staging),
        cwd=tmp_path,
    )

    assert result.returncode == 2
    assert output["ok"] is False
    assert "decoded raster bounds" in output["error"]["message"]


def test_raster_overlap_rejects_staged_symlink(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    data = np.ones((16, 16), dtype=np.uint8)
    write_masked_raster(staging / "real.tif", data)
    write_masked_raster(staging / "other.tif", data)
    (staging / "alias.tif").symlink_to(staging / "real.tif")

    result, output = run_script(
        RASTER_SCRIPT,
        "verify",
        {
            "rasters": [
                raster_source("one", "alias.tif"),
                raster_source("two", "other.tif"),
            ]
        },
        "--staging-dir",
        str(staging),
        cwd=tmp_path,
    )

    assert result.returncode == 2
    assert output["ok"] is False
    assert output["error"]["code"] == "invalid_input"
    assert "non-symlink" in output["error"]["message"]
