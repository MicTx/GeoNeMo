# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Footprint normalization and geodesic geometry helpers."""

from __future__ import annotations

import math
from typing import Any


def bbox_polygon(bbox: list[float] | tuple[float, ...]) -> dict[str, Any] | None:
    if len(bbox) != 4:
        return None
    try:
        minx, miny, maxx, maxy = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    if (
        not all(math.isfinite(value) for value in (minx, miny, maxx, maxy))
        or not (-180 <= minx < maxx <= 180)
        or not (-90 <= miny < maxy <= 90)
    ):
        return None
    return {
        "type": "Polygon",
        "coordinates": [[
            [minx, miny],
            [maxx, miny],
            [maxx, maxy],
            [minx, maxy],
            [minx, miny],
        ]],
    }


def footprint_from_payload(
    payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    raw = payload.get("geo_footprint")
    if isinstance(raw, dict) and raw.get("type") in {"Polygon", "MultiPolygon"}:
        return raw, str(payload.get("geometry_basis") or "footprint")
    bbox = payload.get("geo_bbox")
    if isinstance(bbox, (list, tuple)):
        return bbox_polygon(bbox), "bbox_fallback"
    return None, "missing"


def shape_from_payload(payload: dict[str, Any], *, geometry_level: str = "auto"):
    try:
        from shapely.geometry import box, shape
    except ImportError as exc:  # pragma: no cover - required runtime dependency
        raise ImportError("Quantified overlap requires shapely>=2.0") from exc
    if geometry_level != "bbox":
        footprint = payload.get("geo_footprint")
        if isinstance(footprint, dict):
            try:
                geom = shape(footprint)
                if geom.is_valid and not geom.is_empty:
                    return geom, str(payload.get("geometry_basis") or "footprint")
            except (TypeError, ValueError):
                pass
    bbox = payload.get("geo_bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            geom = box(*(float(value) for value in bbox))
            if geom.is_valid and not geom.is_empty:
                return geom, "bbox_fallback"
        except (TypeError, ValueError):
            pass
    return None, "missing"


def geodesic_area_km2(geometry: Any) -> float:
    if geometry is None or geometry.is_empty:
        return 0.0
    try:
        from pyproj import Geod
    except ImportError as exc:  # pragma: no cover - required runtime dependency
        raise ImportError("Quantified overlap requires pyproj>=3.6") from exc
    geod = Geod(ellps="WGS84")
    area, _ = geod.geometry_area_perimeter(geometry)
    return abs(float(area)) / 1_000_000.0


def geometry_mapping(geometry: Any) -> dict[str, Any] | None:
    if geometry is None or geometry.is_empty:
        return None
    from shapely.geometry import mapping

    return mapping(geometry)


def intersecting_h3_cells(geometry: Any, resolution: int = 5) -> list[str]:
    """Return every coarse H3-cell envelope intersected by a geometry.

    ``h3.geo_to_cells`` selects cells by center containment, which can miss a
    small footprint crossing a cell boundary. Expanding those cells (plus the
    geometry centroid) by one ring gives a bounded candidate set. We retain a
    cell when its bounding rectangle intersects the footprint. These overlapping
    envelopes deliberately form conservative upper-bound buckets for exact
    bbox-depth refinement.
    """
    import h3
    from shapely.geometry import Polygon

    if geometry is None or geometry.is_empty:
        return []
    centroid = geometry.centroid
    seeds = {h3.latlng_to_cell(centroid.y, centroid.x, resolution)}
    try:
        seeds.update(h3.geo_to_cells(geometry_mapping(geometry), resolution))
    except (TypeError, ValueError):
        pass
    candidates = {
        candidate
        for seed in seeds
        for candidate in h3.grid_disk(seed, 1)
    }
    cells: list[str] = []
    for cell in candidates:
        boundary = h3.cell_to_boundary(cell)
        polygon = Polygon([(lon, lat) for lat, lon in boundary])
        if polygon.envelope.intersects(geometry):
            cells.append(cell)
    return sorted(cells)
