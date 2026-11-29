# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused native-raster tests for the bounded media gateway."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from geonemo.knowledge.media_inspection import (
    native_histogram,
    pixel_value,
    render_preview,
    render_tile,
    source_description,
)

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402


@pytest.fixture
def geotiff(tmp_path):
    path = tmp_path / "native.tif"
    horizontal = np.arange(512, dtype=np.uint16)[None, :]
    first = np.repeat(horizontal, 256, axis=0)
    second = first + 1_000
    third = first + 2_000
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=512,
        height=256,
        count=3,
        dtype="uint16",
        crs="EPSG:4326",
        transform=from_origin(-120.0, 45.0, 0.01, 0.01),
        nodata=65_535,
    ) as dataset:
        dataset.write(np.stack([first, second, third]))
        dataset.descriptions = ("VV", "VH", "derived")
    return path


def test_geotiff_description_and_native_pixel(geotiff) -> None:
    description = source_description(geotiff, {"geo_bbox": [0, 0, 1, 1]})
    assert description == {
        "format": "GTiff",
        "mode": "uint16",
        "width": 512,
        "height": 256,
        "bands": ["VV", "VH", "derived"],
        "band_count": 3,
        "band_names": ["VV", "VH", "derived"],
        "dtypes": ["uint16", "uint16", "uint16"],
        "nodata": 65_535.0,
        "crs": "EPSG:4326",
        "geo_bbox": [-120, 42.44, -114.88, 45],
    }
    assert source_description(geotiff, {})["geo_bbox"] == pytest.approx(
        [-120.0, 42.44, -114.88, 45.0]
    )

    pixel = pixel_value(geotiff, 10, 20)
    assert pixel["values"] == [10, 1_010, 2_010]
    assert pixel["nodata"] is False
    assert pixel["lonlat"] == pytest.approx([-119.895, 44.795])


def test_geotiff_preview_and_tile_use_display_stretch(geotiff) -> None:
    preview = render_preview(
        geotiff,
        max_width=256,
        max_height=256,
        bands="1,2,3",
        stretch="percentile",
    )
    with Image.open(BytesIO(preview)) as image:
        assert image.format == "JPEG"
        assert image.size == (256, 128)
        assert image.mode == "RGB"

    tile = render_tile(
        geotiff,
        level=1,
        tile_x=1,
        tile_y=0,
        bands="1",
        stretch="minmax",
    )
    with Image.open(BytesIO(tile)) as image:
        assert image.format == "PNG"
        assert image.size == (256, 256)
        assert image.mode == "L"


def test_geotiff_histogram_preserves_native_values(geotiff) -> None:
    result = native_histogram(geotiff, bands="1,2", bins=16)
    assert result["value_kind"] == "native"
    assert result["sampled"] is True
    assert result["sample_size"] == 512 * 256 * 2
    assert len(result["bands"]) == 2
    assert result["bands"][0]["min"] == 0
    assert result["bands"][0]["max"] == 511
    assert sum(result["bands"][0]["counts"]) == 512 * 256
    assert len(result["bands"][0]["edges"]) == 17


def test_nodata_is_excluded_from_display_bounds_and_histograms(geotiff) -> None:
    with rasterio.open(geotiff, "r+") as dataset:
        block = dataset.read(1)
        block[:, :256] = 65_535
        dataset.write(block, 1)

    histogram = native_histogram(geotiff, bands="1", bins=16)
    assert histogram["sample_size"] == 256 * 256
    assert histogram["bands"][0]["min"] == 256
    assert histogram["bands"][0]["max"] == 511

    preview = render_preview(
        geotiff,
        max_width=256,
        max_height=256,
        bands="1",
        stretch="percentile",
    )
    with Image.open(BytesIO(preview)) as image:
        assert image.getpixel((10, 64))[0] < 10


def test_invalid_band_selection_is_rejected(geotiff) -> None:
    with pytest.raises(ValueError, match="available bands"):
        render_preview(
            geotiff,
            max_width=256,
            max_height=256,
            bands="4",
            stretch="percentile",
        )


def test_jp2_openjpeg_supports_windowed_inspection(tmp_path) -> None:
    path = tmp_path / "sentinel-band.jp2"
    values = np.arange(128 * 128, dtype=np.uint16).reshape((128, 128))
    try:
        with rasterio.open(
            path,
            "w",
            driver="JP2OpenJPEG",
            width=128,
            height=128,
            count=1,
            dtype="uint16",
            crs="EPSG:4326",
            transform=from_origin(55.0, 27.0, 0.0001, 0.0001),
        ) as dataset:
            dataset.write(values, 1)
    except Exception as exc:  # pragma: no cover - depends on the GDAL build
        pytest.skip(f"JP2OpenJPEG writer is unavailable: {exc}")

    description = source_description(path, {}, require_windowed=True)
    assert description["format"] == "JP2OpenJPEG"
    assert description["width"] == 128
    assert pixel_value(path, 3, 2, require_windowed=True)["values"][0] >= 0
    preview = render_preview(
        path,
        max_width=64,
        max_height=64,
        bands="1",
        stretch="percentile",
        require_windowed=True,
    )
    with Image.open(BytesIO(preview)) as image:
        assert image.size == (64, 64)
    histogram = native_histogram(
        path, bands="1", bins=8, require_windowed=True
    )
    assert sum(histogram["bands"][0]["counts"]) == 128 * 128
