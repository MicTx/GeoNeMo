# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_origin

from geonemo.knowledge.media_georeferencing import (
    GeoreferencingStatus,
    RasterGeoreferencing,
    georeferenced_window_geotiff,
    pixel_center_wgs84,
    raster_bounds_wgs84,
    resolve_raster_georeferencing,
)


def _write_raster(
    path: Path,
    *,
    transform: Affine = Affine.identity(),
    crs: str | None = None,
    gcps: list[GroundControlPoint] | None = None,
) -> np.ndarray:
    values = np.arange(100, dtype=np.uint16).reshape(10, 10)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype=values.dtype,
        transform=transform,
        crs=crs,
    ) as dataset:
        dataset.write(values, 1)
        if gcps is not None:
            dataset.gcps = (gcps, CRS.from_epsg(4326))
    return values


def _annotation_xml(*, width: int = 10, height: int = 10) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<product xmlns="urn:sentinel:s1">
  <imageAnnotation><imageInformation>
    <numberOfSamples>{width}</numberOfSamples>
    <numberOfLines>{height}</numberOfLines>
  </imageInformation></imageAnnotation>
  <geolocationGrid><geolocationGridPointList count="4">
    <geolocationGridPoint><line>0</line><pixel>0</pixel><latitude>40</latitude><longitude>-120</longitude><height>0</height></geolocationGridPoint>
    <geolocationGridPoint><line>0</line><pixel>9</pixel><latitude>40</latitude><longitude>-119</longitude><height>0</height></geolocationGridPoint>
    <geolocationGridPoint><line>9</line><pixel>0</pixel><latitude>39</latitude><longitude>-120</longitude><height>0</height></geolocationGridPoint>
    <geolocationGridPoint><line>9</line><pixel>9</pixel><latitude>39</latitude><longitude>-119</longitude><height>0</height></geolocationGridPoint>
  </geolocationGridPointList></geolocationGrid>
</product>
"""


def test_resolves_affine_crs_and_transforms_pixel_center(tmp_path: Path) -> None:
    path = tmp_path / "affine.tif"
    _write_raster(path, transform=from_origin(-120, 40, 0.1, 0.1), crs="EPSG:4326")

    result = resolve_raster_georeferencing(path)

    assert result.status is GeoreferencingStatus.AFFINE_CRS
    assert result.method == "affine_crs"
    assert pixel_center_wgs84(result, row=0, col=0) == pytest.approx((-119.95, 39.95))


def test_embedded_gcps_take_precedence_over_annotation(tmp_path: Path) -> None:
    path = tmp_path / "gcps.tif"
    gcps = [
        GroundControlPoint(row=0, col=0, x=-120, y=40),
        GroundControlPoint(row=0, col=9, x=-119, y=40),
        GroundControlPoint(row=9, col=0, x=-120, y=39),
        GroundControlPoint(row=9, col=9, x=-119, y=39),
    ]
    _write_raster(path, gcps=gcps)
    invalid_annotation = tmp_path / "invalid.xml"
    invalid_annotation.write_text("not XML")

    result = resolve_raster_georeferencing(path, annotation_path=invalid_annotation)

    assert result.status is GeoreferencingStatus.EMBEDDED_GCPS
    longitude, latitude = pixel_center_wgs84(result, row=4, col=4)
    assert longitude == pytest.approx(-119.5, abs=0.06)
    assert latitude == pytest.approx(39.5, abs=0.06)


def test_missing_or_invalid_authority_is_explicitly_unsupported(tmp_path: Path) -> None:
    path = tmp_path / "plain.tif"
    _write_raster(path)

    result = resolve_raster_georeferencing(path)

    assert result.status is GeoreferencingStatus.UNSUPPORTED
    assert not result.supported
    assert result.crs is None
    with pytest.raises(ValueError, match="no authoritative"):
        pixel_center_wgs84(result, row=0, col=0)


def test_bounded_geotiff_window_has_concrete_wgs84_transform(tmp_path: Path) -> None:
    path = tmp_path / "affine.tif"
    source = _write_raster(path, transform=from_origin(-120, 40, 0.1, 0.1), crs="EPSG:4326")
    georeferencing = resolve_raster_georeferencing(path)

    payload = georeferenced_window_geotiff(
        path,
        georeferencing,
        col_off=2,
        row_off=3,
        width=4,
        height=2,
        output_width=4,
        output_height=2,
    )

    with MemoryFile(payload) as memory, memory.open() as output:
        assert output.crs == CRS.from_epsg(4326)
        assert tuple(output.transform) == pytest.approx(tuple(from_origin(-119.8, 39.7, 0.1, 0.1)))
        assert output.read(1).tolist() == source[3:5, 2:6].tolist()


def test_bounds_fail_closed_across_antimeridian() -> None:
    georeferencing = RasterGeoreferencing(
        status=GeoreferencingStatus.EMBEDDED_GCPS,
        crs=CRS.from_epsg(4326),
        gcps=(
            GroundControlPoint(row=0, col=0, x=179, y=10),
            GroundControlPoint(row=0, col=9, x=-179, y=10),
            GroundControlPoint(row=9, col=0, x=179, y=9),
            GroundControlPoint(row=9, col=9, x=-179, y=9),
        ),
    )

    with pytest.raises(ValueError, match="antimeridian"):
        raster_bounds_wgs84(georeferencing, width=10, height=10)


def test_geotiff_window_writes_mask_for_uncovered_pixels(tmp_path: Path) -> None:
    path = tmp_path / "rotated.tif"
    transform = Affine.translation(-120, 40) * Affine.rotation(30) * Affine.scale(0.1, -0.1)
    _write_raster(path, transform=transform, crs="EPSG:4326")
    georeferencing = resolve_raster_georeferencing(path)

    payload = georeferenced_window_geotiff(
        path,
        georeferencing,
        col_off=0,
        row_off=0,
        width=10,
        height=10,
        output_width=20,
        output_height=20,
    )

    with MemoryFile(payload) as memory, memory.open() as output:
        mask = output.dataset_mask()
        assert 0 in mask
        assert 255 in mask


def test_geotiff_window_mask_uses_only_selected_bands(tmp_path: Path) -> None:
    path = tmp_path / "band-masks.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=2,
        dtype="uint8",
        nodata=0,
        transform=from_origin(-120, 40, 0.1, 0.1),
        crs="EPSG:4326",
    ) as dataset:
        dataset.write(np.zeros((4, 4), dtype=np.uint8), 1)
        dataset.write(np.ones((4, 4), dtype=np.uint8), 2)
    georeferencing = resolve_raster_georeferencing(path)

    payload = georeferenced_window_geotiff(
        path,
        georeferencing,
        col_off=0,
        row_off=0,
        width=4,
        height=4,
        output_width=4,
        output_height=4,
        bands=(1,),
    )

    with MemoryFile(payload) as memory, memory.open() as output:
        assert not output.dataset_mask().any()


def test_geotiff_window_enforces_source_output_and_byte_bounds(tmp_path: Path) -> None:
    path = tmp_path / "affine.tif"
    _write_raster(path, transform=from_origin(-120, 40, 0.1, 0.1), crs="EPSG:4326")
    georeferencing = resolve_raster_georeferencing(path)
    arguments = {
        "col_off": 0,
        "row_off": 0,
        "width": 10,
        "height": 10,
        "output_width": 10,
        "output_height": 10,
    }

    with pytest.raises(ValueError, match="source window exceeds the pixel limit"):
        georeferenced_window_geotiff(path, georeferencing, max_source_pixels=99, **arguments)
    with pytest.raises(ValueError, match="output window exceeds the pixel limit"):
        georeferenced_window_geotiff(path, georeferencing, max_output_pixels=99, **arguments)
    with pytest.raises(ValueError, match="source window exceeds the byte limit"):
        georeferenced_window_geotiff(path, georeferencing, max_output_bytes=199, **arguments)
    output_heavy = {**arguments, "width": 2, "height": 2}
    with pytest.raises(ValueError, match="output window exceeds the byte limit"):
        georeferenced_window_geotiff(
            path,
            georeferencing,
            max_output_bytes=199,
            **output_heavy,
        )
    with pytest.raises(ValueError, match="source window exceeds the raster bounds"):
        georeferenced_window_geotiff(path, georeferencing, **{**arguments, "col_off": 1})


def test_geotiff_window_bounds_multiband_source_allocation(tmp_path: Path) -> None:
    path = tmp_path / "many-bands.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=2,
        dtype="float64",
        transform=from_origin(-120, 40, 0.1, 0.1),
        crs="EPSG:4326",
    ) as dataset:
        dataset.write(np.ones((2, 10, 10), dtype=np.float64))
    georeferencing = resolve_raster_georeferencing(path)

    with pytest.raises(ValueError, match="source window exceeds the byte limit"):
        georeferenced_window_geotiff(
            path,
            georeferencing,
            col_off=0,
            row_off=0,
            width=10,
            height=10,
            output_width=1,
            output_height=1,
            max_output_bytes=1599,
        )
