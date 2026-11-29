# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for chip geometry and georeferencing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from safe_fixture import make_safe, require_gpu_raster, require_native_proj, tci_pixels

from cugeo.pipeline.chipper import ChipSpec, _apply_stretch, _windows, chip_product, read_manifest
from cugeo.pipeline.geo import bounds_to_wgs84, window_locations
from cugeo.pipeline.safe import SafeProduct


def test_windows_are_fully_contained() -> None:
    spec = ChipSpec(size=512)
    windows = list(_windows(1100, 1100, spec))
    assert windows == [(0, 0), (0, 512), (512, 0), (512, 512)]


def test_windows_honour_stride() -> None:
    spec = ChipSpec(size=512, stride=256)
    windows = list(_windows(1024, 1024, spec))
    # Overlapping stride yields 3 positions per axis: 0, 256, 512.
    assert len(windows) == 9


def test_windows_over_full_tile() -> None:
    windows = list(_windows(10980, 10980, ChipSpec(size=512)))
    assert len(windows) == 21 * 21


def test_stretch_expands_to_full_range() -> None:
    array = np.full((4, 4, 3), 50, dtype=np.uint8)
    array[0, 0] = 20
    array[1, 1] = 90
    low = np.array([20.0, 20.0, 20.0], dtype=np.float32)
    high = np.array([90.0, 90.0, 90.0], dtype=np.float32)
    out = _apply_stretch(array, low, high)
    assert out[0, 0].tolist() == [0, 0, 0]
    assert out[1, 1].tolist() == [255, 255, 255]
    assert out.dtype == np.uint8


def test_stretch_clips_out_of_range_values() -> None:
    array = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    low = np.array([50.0] * 3, dtype=np.float32)
    high = np.array([100.0] * 3, dtype=np.float32)
    out = _apply_stretch(array, low, high)
    assert out[0, 0].tolist() == [0, 0, 0]
    assert out[0, 1].tolist() == [255, 255, 255]


@pytest.mark.parametrize("crs,origin", [("EPSG:32619", (300000, 4700040)), ("EPSG:32756", (320000, 6240000))])
def test_grid_centers_and_four_corner_bounds_match_proj(crs, origin):
    from affine import Affine
    from pyproj import Transformer

    require_native_proj()
    transform = Affine(10, 0.5, origin[0], 0.25, -10, origin[1])
    origins = [(0, 0), (512, 1024), (10496, 10496)]
    xs, ys, lons, lats = window_locations(transform, crs, origins, 512)
    oracle = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    for i, (row, col) in enumerate(origins):
        points = [transform * (col + dx, row + dy) for dx, dy in ((0, 0), (512, 0), (512, 512), (0, 512), (256, 256))]
        expected_lon, expected_lat = oracle.transform(*zip(*points, strict=True))
        # 1e-9 degrees is under 0.12 mm; catches swapped axes and NW-corner centers.
        np.testing.assert_allclose(lons[i], expected_lon, atol=1e-9, rtol=0)
        np.testing.assert_allclose(lats[i], expected_lat, atol=1e-9, rtol=0)
        np.testing.assert_allclose(np.column_stack((xs[i], ys[i])), points, atol=0, rtol=0)
    bounds = bounds_to_wgs84(crs, origin[0], origin[1] - 5120, origin[0] + 5120, origin[1])
    lon, lat = oracle.transform(
        [origin[0], origin[0], origin[0] + 5120, origin[0] + 5120],
        [origin[1] - 5120, origin[1], origin[1] - 5120, origin[1]],
    )
    np.testing.assert_allclose(bounds, (min(lon), min(lat), max(lon), max(lat)), atol=1e-9, rtol=0)


@pytest.mark.parametrize("level", ["L1C", "L2A"])
def test_chip_product_writes_pixels_and_georeferenced_manifest(tmp_path, monkeypatch, level):
    from affine import Affine
    from PIL import Image
    from pyproj import Transformer

    require_gpu_raster(jpeg2000=True)
    require_native_proj()
    monkeypatch.setenv("CUGEO_PIPELINE_SESSION_LOG", "off")
    product = SafeProduct.from_dir(make_safe(tmp_path, level=level, pixels=True))
    chips_dir = tmp_path / "chips"
    chips = chip_product(product, chips_dir, ChipSpec(size=4, limit=2, stretch=False))
    pixels = tci_pixels()
    transform = Affine(10, 0, 300000, 0, -10, 4700040)
    oracle = Transformer.from_crs("EPSG:32619", "EPSG:4326", always_xy=True)
    for chip in chips:
        row, col = chip.pixel_row, chip.pixel_col
        with Image.open(chips_dir / chip.chip_file) as image:
            np.testing.assert_array_equal(image, pixels[row : row + 4, col : col + 4])
        x, y = transform * (col + 2, row + 2)
        lon, lat = oracle.transform(x, y)
        assert chip.center_lon == pytest.approx(lon, abs=1e-9)
        assert chip.center_lat == pytest.approx(lat, abs=1e-9)
        assert chip.ground_width_m == 40.0
    manifest = read_manifest(chips_dir)
    assert manifest == [chip.as_record() for chip in chips]
    assert len(chips) == 2
    assert chips[0].chip_id != chips[1].chip_id

def test_read_manifest_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_manifest(tmp_path)


def test_chip_record_uses_the_center_and_product_identity(tmp_path):
    from dataclasses import replace

    from affine import Affine
    from pyproj import Transformer

    from cugeo.pipeline.chipper import _describe_chip

    product = SafeProduct.from_dir(make_safe(tmp_path))
    transform = Affine(10, 0, 300000, 0, -10, 4700040)
    corners = [(0, 0), (512, 0), (512, 512), (0, 512), (256, 256)]
    xs, ys = zip(*(transform * point for point in corners), strict=True)
    lons, lats = Transformer.from_crs(32619, 4326, always_xy=True).transform(xs, ys)
    location = xs, ys, lons, lats
    chip = _describe_chip(product, transform, "EPSG:32619", 0, 0, 512, 0, 20, location)
    assert chip.center_lon == pytest.approx(lons[-1], abs=1e-9)
    assert chip.center_lat == pytest.approx(lats[-1], abs=1e-9)
    assert chip.west == min(lons[:-1])
    assert chip.north == max(lats[:-1])
    assert chip.ground_width_m == 5120
    other = _describe_chip(
        replace(product, processing_baseline="05.13"), transform, "EPSG:32619", 0, 0, 512, 0, 20, location
    )
    assert chip.chip_id != other.chip_id
