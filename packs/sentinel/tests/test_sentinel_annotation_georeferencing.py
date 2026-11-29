# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sentinel-1 SAFE annotations georeference rasters through the toolkit's media resolver.

The Sentinel pack registers its annotation reader with the part registry; the toolkit's
georeferencing tests cover rasters without annotations.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rasterio.crs import CRS
from rasterio.io import MemoryFile

from geonemo.knowledge.media_georeferencing import (
    GeoreferencingStatus,
    georeferenced_window_geotiff,
    pixel_center_wgs84,
    resolve_raster_georeferencing,
)
from geonemo.packs.sentinel.annotation import parse_s1_annotation_gcps
from test_media_georeferencing import _annotation_xml, _write_raster


def test_safe_annotation_grid_is_bounded_and_dimension_checked(tmp_path: Path) -> None:
    path = tmp_path / "plain.tif"
    _write_raster(path)
    annotation = tmp_path / "annotation.xml"
    annotation.write_text(_annotation_xml())

    points = parse_s1_annotation_gcps(annotation, raster_width=10, raster_height=10)
    result = resolve_raster_georeferencing(path, annotation_path=annotation)

    assert len(points) == 4
    assert (points[0].row, points[0].col) == (0.5, 0.5)
    assert result.status is GeoreferencingStatus.ANNOTATION_GCPS
    assert pixel_center_wgs84(result, row=0, col=0) == pytest.approx((-120.0, 40.0))
    assert pixel_center_wgs84(result, row=4, col=4) == pytest.approx(
        (-119.555555, 39.555555), abs=1e-5
    )

    annotation.write_text(_annotation_xml(width=11))
    with pytest.raises(ValueError, match="width does not match"):
        parse_s1_annotation_gcps(annotation, raster_width=10, raster_height=10)


def test_annotation_rejects_entities_symlinks_and_excess_points(tmp_path: Path) -> None:
    entity_xml = tmp_path / "entity.xml"
    entity_xml.write_text("<!DOCTYPE x [<!ENTITY y 'bad'>]><x>&y;</x>")
    with pytest.raises(ValueError, match="DTDs and entities"):
        parse_s1_annotation_gcps(entity_xml)

    annotation = tmp_path / "annotation.xml"
    annotation.write_text(_annotation_xml())
    symlink = tmp_path / "annotation-link.xml"
    symlink.symlink_to(annotation)
    with pytest.raises(ValueError, match="not a symlink"):
        parse_s1_annotation_gcps(symlink)

    with pytest.raises(ValueError, match="point limit|count is outside"):
        parse_s1_annotation_gcps(annotation, max_gcps=3)

    annotation.write_text(_annotation_xml().replace('count="4"', 'count="5"'))
    with pytest.raises(ValueError, match="count does not match"):
        parse_s1_annotation_gcps(annotation, raster_width=10, raster_height=10)

    annotation.write_text(
        _annotation_xml()
        .replace("<longitude>-119</longitude>", "<longitude>-120</longitude>")
        .replace("<latitude>39</latitude>", "<latitude>40</latitude>")
    )
    with pytest.raises(ValueError, match="usable geolocation grid"):
        parse_s1_annotation_gcps(annotation, raster_width=10, raster_height=10)

    repeated = (
        "<geolocationGridPoint><line>0</line><pixel>0</pixel>"
        "<latitude>40</latitude><longitude>-120</longitude></geolocationGridPoint>"
    )
    large_grid = (
        _annotation_xml()
        .replace('count="4"', 'count="10001"')
        .replace("</geolocationGridPointList>", repeated * 9_997 + "</geolocationGridPointList>")
    )
    annotation.write_text(large_grid)
    assert len(parse_s1_annotation_gcps(annotation, raster_width=10, raster_height=10)) == 10_001


def test_safe_annotation_gcps_can_materialize_a_wgs84_window(tmp_path: Path) -> None:
    path = tmp_path / "plain.tif"
    _write_raster(path)
    annotation = tmp_path / "annotation.xml"
    annotation.write_text(_annotation_xml())
    georeferencing = resolve_raster_georeferencing(path, annotation_path=annotation)

    payload = georeferenced_window_geotiff(
        path,
        georeferencing,
        col_off=0,
        row_off=0,
        width=10,
        height=10,
        output_width=10,
        output_height=10,
    )

    with MemoryFile(payload) as memory, memory.open() as output:
        assert output.crs == CRS.from_epsg(4326)
        assert output.width == output.height == 10
        assert output.bounds.left == pytest.approx(-120.055555, abs=1e-5)
        assert output.bounds.right == pytest.approx(-118.944444, abs=1e-5)
