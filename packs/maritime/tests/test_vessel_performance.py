# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline equivalence checks for spatial suppression and S2 scratch encoding."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import box

from geonemo.packs.maritime.vessel_detection.runtime_contract import RuntimeAsset, VesselWorkerInput
from geonemo.packs.maritime.vessel_detection.runtime_postprocess import deduplicate_cross_tile
from geonemo.packs.maritime.vessel_detection.runtime_preprocessing import (
    prepare_s2_inputs,
    s2_scale_dn,
)
from geonemo.packs.maritime.vessel_detection.runtime_profiles import S2_BANDS, S2_NATIVE_RESOLUTION
from geonemo.packs.maritime.vessel_detection.runtime_seam import box_iou, merge_crop_predictions


@pytest.mark.parametrize("level", ["L1C", "L2A"])
@pytest.mark.parametrize("baseline,offset", [(399, 0), (400, -1000), (512, -1000)])
def test_integer_dn_transform_matches_float_reference_for_entire_uint16_domain(
    level, baseline, offset
):
    values = np.arange(65536, dtype="uint16")
    reference = np.clip(values.astype("float32") + offset, 0, 10000).astype("uint16")
    np.testing.assert_array_equal(s2_scale_dn(values, level=level, baseline=baseline), reference)


def reference_merge(outputs, tolerance=3.0, threshold=0.5):
    proposals = [(i, feature) for i, pending in enumerate(outputs) for feature in pending.output]
    proposals.sort(key=lambda item: -float(item[1].properties["score"]))
    kept = []
    for crop, feature in proposals:
        bounds = feature.geometry.shp.bounds
        center = ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
        duplicate = False
        for old_crop, old in kept:
            if old_crop == crop:
                continue
            old_box = old.geometry.shp.bounds
            old_center = ((old_box[0] + old_box[2]) / 2, (old_box[1] + old_box[3]) / 2)
            if (
                math.hypot(center[0] - old_center[0], center[1] - old_center[1]) <= tolerance
                or box_iou(bounds, old_box) >= threshold
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append((crop, feature))
    return [feature for _, feature in kept]


def crop_outputs(count=500, seed=85):
    rng = np.random.default_rng(seed)
    outputs = [SimpleNamespace(output=[]) for _ in range(5)]
    for i in range(count):
        x, y = rng.uniform(-100, 100, 2)
        w, h = rng.uniform(0, 50, 2)
        feature = SimpleNamespace(
            geometry=SimpleNamespace(shp=box(x, y, x + w, y + h)),
            properties={"score": float(rng.choice([0.05, 0.5, 0.9])), "id": i},
        )
        outputs[i % 5].output.append(feature)
    return outputs


@pytest.mark.parametrize("tolerance,threshold", [(3, 0.5), (0, 0.5), (3, 0), (3, 1), (64, 0.1)])
def test_indexed_crop_merger_matches_greedy_reference(tolerance, threshold):
    outputs = crop_outputs()
    expected = reference_merge(outputs, tolerance, threshold)
    actual = merge_crop_predictions(outputs, seam_tolerance_px=tolerance, iou_threshold=threshold)
    assert [id(item) for item in actual] == [id(item) for item in expected]


def test_crop_merger_preserves_boundary_distance_iou_and_same_crop():
    outputs = [SimpleNamespace(output=[]) for _ in range(3)]
    # Equal scores preserve input order; centers exactly three pixels apart match.
    # Wide overlapping boxes must match on IoU even with far-apart centers.
    for crop, bounds in [
        (0, (-2, -2, 0, 0)),
        (0, (-2, -2, 0, 0)),
        (1, (1, -2, 3, 0)),
        (0, (100, 100, 200, 200)),
        (1, (110, 100, 210, 200)),
        (2, (2, -2, 4, 0)),
        (1, (300, 300, 300, 300)),
    ]:
        outputs[crop].output.append(
            SimpleNamespace(geometry=SimpleNamespace(shp=box(*bounds)), properties={"score": 0.8})
        )
    actual = merge_crop_predictions(outputs, seam_tolerance_px=3, iou_threshold=0.5)
    assert [id(item) for item in actual] == [id(item) for item in reference_merge(outputs)]
    assert merge_crop_predictions([], seam_tolerance_px=3, iou_threshold=0.5) == []


def test_indexed_point_deduplication_matches_original():
    rng = np.random.default_rng(85)
    proposals = [
        {"pixel_x": float(x), "pixel_y": float(y), "score": float(score), "tile_id": str(i % 4)}
        for i, (x, y, score) in enumerate(rng.uniform([-20, -20, 0], [20, 20, 1], (1000, 3)))
    ]
    kept = []
    for value in sorted(proposals, key=lambda item: (-item["score"], item["tile_id"])):
        if not any(
            value["tile_id"] != old["tile_id"]
            and math.hypot(value["pixel_x"] - old["pixel_x"], value["pixel_y"] - old["pixel_y"])
            <= 3.0
            for old in kept
        ):
            kept.append(dict(value))
    expected = sorted(kept, key=lambda item: (item["pixel_y"], item["pixel_x"]))
    assert deduplicate_cross_tile(proposals) == expected


def test_point_deduplication_preserves_exact_distance_and_negative_cell_boundaries():
    proposals = [
        {"pixel_x": -3.0, "pixel_y": -3.0, "score": 0.9, "tile_id": "a"},
        {"pixel_x": 0.0, "pixel_y": -3.0, "score": 0.8, "tile_id": "b"},
        {"pixel_x": 0.01, "pixel_y": -3.0, "score": 0.7, "tile_id": "b"},
    ]
    assert deduplicate_cross_tile(proposals) == [proposals[0], proposals[2]]


@pytest.mark.parametrize(
    "level,baseline,driver",
    [
        ("L1C", 399, "GTiff"),
        ("L1C", 512, "GTiff"),
        ("L2A", 512, "GTiff"),
        ("L2A", 512, "JP2OpenJPEG"),
    ],
)
def test_s2_scratch_rasters_are_lossless_geotiffs_on_the_reference_grid(
    tmp_path, level, baseline, driver
):
    rng = np.random.default_rng(85)
    paths, assets = {}, []
    width, height = (1056, 1040) if driver == "GTiff" else (96, 80)
    for band in S2_BANDS:
        resolution = S2_NATIVE_RESOLUTION[band]
        scale = int(resolution / 10)
        path = tmp_path / (band + (".tif" if driver == "GTiff" else ".jp2"))
        data = rng.integers(0, 14000, (height // scale, width // scale), dtype="uint16")
        data[:3, :3] = 0
        with rasterio.open(
            path,
            "w",
            driver=driver,
            width=width // scale,
            height=height // scale,
            count=1,
            dtype="uint16",
            crs="EPSG:32639",
            nodata=0,
            transform=from_origin(300000, 2800000, resolution, resolution),
        ) as output:
            output.write(data, 1)
        paths[band] = path
        assets.append(
            RuntimeAsset(
                id=band,
                relative_path=path.name,
                semantic_role="measurement",
                media_type="image/tiff",
                byte_size=path.stat().st_size,
                sha256="0" * 64,
                spectral_band=band,
                resolution_m=resolution,
            )
        )
    for name, role, band in [
        (f"MTD_MSI{level}.xml", "metadata", None),
        ("GRANULE/G1/MTD_TL.xml", "metadata", None),
        ("SCL.tif", "classification", "SCL"),
    ]:
        assets.append(
            RuntimeAsset(
                id=name,
                relative_path=name,
                semantic_role=role,
                media_type="application/xml",
                byte_size=0,
                sha256="0" * 64,
                spectral_band=band,
            )
        )
    request = VesselWorkerInput.model_validate(
        {
            "run_id": "offline",
            "profile": "s2-allenai-nine-band-v1",
            "sensor": "sentinel-2",
            "processing_level": level,
            "processing_baseline": baseline,
            "assets": assets,
            "source": {
                "collection": "offline",
                "record_id": "offline",
                "canonical_product_name": "test.SAFE",
                "product_type": "S2MSI2A",
                "inventory_sha256": "0" * 64,
                "tree_sha256": "0" * 64,
            },
        }
    )
    outputs, _ = prepare_s2_inputs(request, paths, tmp_path / "aligned")
    with rasterio.open(paths["B02"]) as reference:
        for band in S2_BANDS:
            with (
                rasterio.open(paths[band]) as source,
                WarpedVRT(
                    source,
                    crs=reference.crs,
                    transform=reference.transform,
                    width=reference.width,
                    height=reference.height,
                    resampling=Resampling.nearest,
                    nodata=0,
                ) as aligned,
                rasterio.open(outputs[band]) as actual,
            ):
                values = aligned.read(1, masked=True)
                expected = s2_scale_dn(values.filled(0), level=level, baseline=baseline)
                expected[np.ma.getmaskarray(values)] = 0
                assert actual.driver == "GTiff"
                assert actual.crs == reference.crs and actual.transform == reference.transform
                assert (actual.width, actual.height) == (width, height)
                assert actual.nodata == 0
                np.testing.assert_array_equal(actual.read(1), expected)
