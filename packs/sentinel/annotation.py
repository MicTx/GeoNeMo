# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sentinel-1 annotation geolocation grids, read for raster georeferencing.

The Sentinel pack registers ``parse_s1_annotation_gcps`` as the media service's
annotation reader (``PartRegistry.add_annotation_reader``).
"""

from __future__ import annotations

import math
import stat
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

from geonemo.knowledge.media_georeferencing import MAX_GCP_COUNT, usable_gcps

if TYPE_CHECKING:
    from rasterio.control import GroundControlPoint

MAX_ANNOTATION_BYTES = 8 * 1024 * 1024


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ElementTree.Element, name: str) -> str | None:
    for child in element:
        if _local_name(child.tag) == name:
            return child.text
    return None


def _number(element: ElementTree.Element, name: str) -> float:
    text = _child_text(element, name)
    if text is None:
        raise ValueError(f"annotation geolocation point is missing {name}")
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"annotation {name} is not numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"annotation {name} must be finite")
    return value


def parse_s1_annotation_gcps(
    annotation_path: Path | str,
    *,
    raster_width: int | None = None,
    raster_height: int | None = None,
    max_bytes: int = MAX_ANNOTATION_BYTES,
    max_gcps: int = MAX_GCP_COUNT,
) -> tuple[GroundControlPoint, ...]:
    """Read a bounded local Sentinel-1 annotation geolocation grid.

    DTDs and entity declarations are rejected before parsing. Symlinks and
    non-regular files are rejected so callers cannot accidentally hand XML
    parsing to an unrelated filesystem object.
    """
    from rasterio.control import GroundControlPoint

    path = Path(annotation_path)
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise ValueError("annotation must be a regular local file, not a symlink")
    if metadata.st_size > max_bytes:
        raise ValueError("annotation exceeds the byte limit")
    with path.open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("annotation exceeds the byte limit")
    upper_payload = payload.upper()
    if b"<!DOCTYPE" in upper_payload or b"<!ENTITY" in upper_payload:
        raise ValueError("annotation DTDs and entities are unsupported")
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError as exc:
        raise ValueError("annotation XML is invalid") from exc

    declared_width: int | None = None
    declared_height: int | None = None
    declared_count: int | None = None
    grid_list_count = 0
    points: list[GroundControlPoint] = []
    for element in root.iter():
        local_name = _local_name(element.tag)
        if local_name == "numberOfSamples" and element.text:
            declared_width = int(element.text)
        elif local_name == "numberOfLines" and element.text:
            declared_height = int(element.text)
        elif local_name == "geolocationGridPointList":
            grid_list_count += 1
            count_text = next(
                (
                    value
                    for attribute, value in element.attrib.items()
                    if _local_name(attribute) == "count"
                ),
                None,
            )
            if count_text is None:
                raise ValueError("annotation geolocation grid is missing its declared count")
            try:
                declared_count = int(count_text)
            except ValueError as exc:
                raise ValueError("annotation geolocation-grid count is invalid") from exc
            if declared_count < 1 or declared_count > max_gcps:
                raise ValueError("annotation geolocation-grid count is outside valid bounds")
        elif local_name == "geolocationGridPoint":
            if len(points) >= max_gcps:
                raise ValueError("annotation exceeds the geolocation-point limit")
            row = _number(element, "line")
            col = _number(element, "pixel")
            latitude = _number(element, "latitude")
            longitude = _number(element, "longitude")
            height_text = _child_text(element, "height")
            height = float(height_text) if height_text is not None else 0.0
            if not math.isfinite(height):
                raise ValueError("annotation height must be finite")
            if row < 0 or col < 0 or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                raise ValueError("annotation geolocation point is outside valid bounds")
            # SAFE line/pixel values identify image sample centers, while GDAL
            # GCP pixel/line coordinates are corner based. Normalize once so
            # Rasterio's ordinary ``offset="center"`` semantics remain correct.
            points.append(
                GroundControlPoint(
                    row=row + 0.5,
                    col=col + 0.5,
                    x=longitude,
                    y=latitude,
                    z=height,
                )
            )

    if grid_list_count != 1 or declared_count is None:
        raise ValueError("annotation must contain exactly one declared geolocation grid")
    if declared_count != len(points):
        raise ValueError("annotation geolocation-grid count does not match its points")

    if raster_width is not None:
        if declared_width is None:
            raise ValueError("annotation is missing the measurement raster width")
        if declared_width is not None and declared_width != raster_width:
            raise ValueError("annotation width does not match the measurement raster")
        if any(point.col < 0.5 or point.col > raster_width - 0.5 for point in points):
            raise ValueError("annotation geolocation point exceeds the raster width")
    if raster_height is not None:
        if declared_height is None:
            raise ValueError("annotation is missing the measurement raster height")
        if declared_height is not None and declared_height != raster_height:
            raise ValueError("annotation height does not match the measurement raster")
        if any(point.row < 0.5 or point.row > raster_height - 0.5 for point in points):
            raise ValueError("annotation geolocation point exceeds the raster height")
    result = tuple(points)
    if not usable_gcps(result, width=raster_width, height=raster_height):
        raise ValueError("annotation does not contain a usable geolocation grid")
    return result
