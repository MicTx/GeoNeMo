#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.3.2", "shapely==2.1.1"]
# ///
"""Select authoritative footprints with positive-area overlap of a WGS84 region.

JSON stdin/stdout only. The host owns catalog retrieval, pagination and durable progress.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

from shapely.geometry import shape

IMPLEMENTATION = "select_region_footprints.py/1.0.0"
MAX_INPUT_BYTES = 4 * 1024 * 1024
MAX_VERTICES = 4096
MAX_RECORDS = 50


def geometry(value: Any, label: str):
    if not isinstance(value, dict) or set(value) != {"type", "coordinates"}:
        raise ValueError(f"{label} must be a GeoJSON Polygon or MultiPolygon")
    if value["type"] not in {"Polygon", "MultiPolygon"}:
        raise ValueError(f"{label} must be a GeoJSON Polygon or MultiPolygon")
    polygons = [value["coordinates"]] if value["type"] == "Polygon" else value["coordinates"]
    if not isinstance(polygons, list) or not polygons:
        raise ValueError(f"{label} must contain nonempty polygons")
    vertices = 0
    for polygon in polygons:
        if not isinstance(polygon, list) or not polygon:
            raise ValueError(f"{label} must contain nonempty rings")
        for ring in polygon:
            if not isinstance(ring, list) or len(ring) < 4 or ring[0] != ring[-1]:
                raise ValueError(f"{label} rings must be closed with at least four positions")
            vertices += len(ring)
            if vertices > MAX_VERTICES:
                raise ValueError(f"{label} exceeds the vertex limit")
            for position in ring:
                if not isinstance(position, list) or len(position) != 2:
                    raise ValueError(f"{label} requires two-dimensional WGS84 positions")
                if any(isinstance(n, bool) or not isinstance(n, (int, float))
                       or not math.isfinite(n) for n in position):
                    raise ValueError(f"{label} coordinates must be finite numbers")
                if not -180 <= position[0] <= 180 or not -90 <= position[1] <= 90:
                    raise ValueError(f"{label} coordinates are outside WGS84")
    result = shape(value)
    if result.is_empty or not result.is_valid or result.area <= 0:
        raise ValueError(f"{label} must be a valid positive-area polygon")
    if result.bounds[2] - result.bounds[0] >= 180:
        raise ValueError(f"{label} must not cross the antimeridian")
    return result


def select(payload: dict[str, Any], *, bounds_only: bool) -> dict[str, Any]:
    allowed = {"region"} if bounds_only else {"region", "records"}
    if set(payload) != allowed:
        raise ValueError("input fields must be " + ", ".join(sorted(allowed)))
    region = geometry(payload["region"], "region")
    result = {
        "bbox": list(region.bounds),
        "bbox_order": ["west", "south", "east", "north"],
        "geometry_basis": "catalog_footprint",
        "predicate": "positive_area_intersection",
        "coordinate_system": "WGS84_non_antimeridian_planar",
        "coverage_semantics": "source_footprint_not_observable_pixel_coverage",
    }
    if bounds_only:
        return result
    records = payload["records"]
    if not isinstance(records, list) or len(records) > MAX_RECORDS:
        raise ValueError("records must contain at most 50 authoritative footprints")
    selected, excluded, unverified = [], [], []
    seen = set()
    for record in records:
        if not isinstance(record, dict) or set(record) - {"collection", "record_id", "geometry"}:
            raise ValueError("record contains unsupported fields")
        identity = {}
        for key, limit in [("collection", 128), ("record_id", 4096)]:
            value = record.get(key)
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise ValueError("record identity must be bounded nonempty text")
            identity[key] = value
        token = (identity["collection"], identity["record_id"])
        if token in seen:
            raise ValueError("record identities must be unique")
        seen.add(token)
        try:
            footprint = geometry(record.get("geometry"), "footprint")
        except ValueError as exc:
            unverified.append({**identity, "reason": str(exc)})
            continue
        if region.intersection(footprint).area > 0:
            selected.append(identity)
        else:
            excluded.append({**identity, "reason": "no_positive_area_polygon_overlap"})
    result.update(selected=selected, excluded=excluded, unverified=unverified,
                  candidate_count=len(records), matched_count=len(selected),
                  excluded_count=len(excluded), unverified_count=len(unverified))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["bounds", "select"])
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise ValueError("input exceeds the 4 MiB limit")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("input must be one JSON object")
        data = select(payload, bounds_only=args.command == "bounds")
        output = {"ok": True, "status": "complete", "data": data,
                  "warnings": [], "truncated": False,
                  "provenance": {"implementation": IMPLEMENTATION}}
        code = 0
    except (ValueError, UnicodeError) as exc:
        output = {"ok": False, "status": "error", "data": None,
                  "warnings": [], "truncated": False,
                  "error": {"code": "invalid_input", "message": str(exc)},
                  "provenance": {"implementation": IMPLEMENTATION}}
        code = 2
    print(json.dumps(output, allow_nan=False))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
