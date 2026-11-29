#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, deterministic WGS84 bbox overlap analysis.

Input and output are JSON. This script performs no network or filesystem access.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from typing import Any, Iterable

MAX_RECORDS = 200
MAX_INPUT_BYTES = 4 * 1024 * 1024
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
EARTH_RADIUS_KM = 6371.0088
IMPLEMENTATION = "analyze_bbox_overlap.py/2.2.0"


class InputError(ValueError):
    pass


def fail(message: str) -> None:
    json.dump({"ok": False, "status": "error", "data": None, "warnings": [], "truncated": False,
               "error": {"code": "invalid_input", "message": message},
               "provenance": {"implementation": IMPLEMENTATION}}, sys.stdout)
    sys.stdout.write("\n")
    raise SystemExit(2)


def read_input() -> dict[str, Any]:
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError("input exceeds the 4 MiB safety limit")
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError("stdin must contain one JSON object") from exc
    if not isinstance(value, dict):
        raise InputError("input must be a JSON object")
    return value


def strict_keys(value: dict[str, Any], allowed: set[str], label: str) -> None:
    extras = sorted(set(value) - allowed)
    if extras:
        raise InputError(f"{label} contains unknown fields: {', '.join(extras)}")


def number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise InputError(f"{label} must be a finite number")
    return float(value)


def integer(value: Any, label: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise InputError(f"{label} must be an integer from {low} through {high}")
    return value


def normalize_bbox(value: Any, label: str) -> list[float]:
    """Validate one non-antimeridian WGS84 [west, south, east, north] bbox."""
    if not isinstance(value, list) or len(value) != 4:
        raise InputError(f"{label} must contain [west, south, east, north]")
    bbox = [number(item, label) for item in value]
    west, south, east, north = bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90) or east - west >= 180:
        raise InputError(
            f"{label} must be a positive non-antimeridian WGS84 "
            "[west, south, east, north] extent"
        )
    return bbox


def geometry_bbox(value: Any, label: str) -> list[float]:
    """Derive a bbox from one bounded GeoJSON Polygon or MultiPolygon."""
    if not isinstance(value, dict) or set(value) != {"type", "coordinates"}:
        raise InputError(f"{label} must be a GeoJSON Polygon or MultiPolygon")
    geometry_type = value.get("type")
    coordinates = value.get("coordinates")
    if geometry_type not in {"Polygon", "MultiPolygon"} or not isinstance(coordinates, list):
        raise InputError(f"{label} must be a GeoJSON Polygon or MultiPolygon")

    positions: list[tuple[float, float]] = []

    def walk(node: Any, depth: int) -> None:
        if depth == 0:
            if not isinstance(node, list) or len(node) < 2:
                raise InputError(f"{label} contains an invalid position")
            longitude = number(node[0], f"{label} longitude")
            latitude = number(node[1], f"{label} latitude")
            if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
                raise InputError(f"{label} contains a position outside WGS84 bounds")
            positions.append((longitude, latitude))
            if len(positions) > 100_000:
                raise InputError(f"{label} contains too many positions")
            return
        if not isinstance(node, list) or not node:
            raise InputError(f"{label} contains invalid coordinates")
        for child in node:
            walk(child, depth - 1)

    walk(coordinates, 2 if geometry_type == "Polygon" else 3)
    if len(positions) < 4:
        raise InputError(f"{label} contains too few positions")
    return normalize_bbox(
        [
            min(item[0] for item in positions),
            min(item[1] for item in positions),
            max(item[0] for item in positions),
            max(item[1] for item in positions),
        ],
        f"{label} envelope",
    )


def normalize_record(value: Any, index: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InputError(f"records[{index}] must be an object")
    strict_keys(
        value,
        {
            "collection",
            "record_id",
            "bbox",
            "geometry",
            "modality",
            "product",
            "sensor",
        },
        f"records[{index}]",
    )
    collection = value.get("collection")
    record_id = value.get("record_id")
    if not isinstance(collection, str) or not collection.strip() or len(collection) > 128:
        raise InputError(f"records[{index}].collection is invalid")
    if not isinstance(record_id, str) or not record_id.strip() or len(record_id) > 256:
        raise InputError(f"records[{index}].record_id is invalid")
    has_bbox = value.get("bbox") is not None
    has_geometry = value.get("geometry") is not None
    if has_bbox == has_geometry:
        raise InputError(f"records[{index}] must contain exactly one of bbox or geometry")
    bbox = (
        normalize_bbox(value.get("bbox"), f"records[{index}].bbox")
        if has_bbox
        else geometry_bbox(value.get("geometry"), f"records[{index}].geometry")
    )
    row = {"collection": collection.strip(), "record_id": record_id.strip(), "bbox": bbox}
    for name in ("modality", "product", "sensor"):
        item = value.get(name)
        if item is not None:
            if not isinstance(item, str) or not item.strip() or len(item) > 128:
                raise InputError(f"records[{index}].{name} is invalid")
            row[name] = item.strip()
    return row


def records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw = payload.get("records")
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_RECORDS:
        raise InputError(f"records must contain 2 through {MAX_RECORDS} entries")
    result = [normalize_record(item, index) for index, item in enumerate(raw)]
    keys = [(row["collection"], row["record_id"]) for row in result]
    if len(keys) != len(set(keys)):
        raise InputError("catalog record references must be unique")
    return sorted(result, key=record_key)


def record_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["collection"], row["record_id"]


def ref(row: dict[str, Any]) -> dict[str, str]:
    return {"collection": row["collection"], "record_id": row["record_id"]}


def bbox_area_km2(bbox: Iterable[float]) -> float:
    west, south, east, north = bbox
    return EARTH_RADIUS_KM ** 2 * math.radians(east - west) * abs(
        math.sin(math.radians(north)) - math.sin(math.radians(south))
    )


def coordinate_text(value: float, positive: str, negative: str) -> str:
    """Format one WGS84 ordinate with an explicit hemisphere."""
    hemisphere = positive if value >= 0 else negative
    magnitude = f"{abs(value):.6f}".rstrip("0").rstrip(".")
    return f"{magnitude}° {hemisphere}"


def location_summary(bbox: list[float]) -> dict[str, Any]:
    """Return presentation-safe named coordinates for one WGS84 bbox."""
    west, south, east, north = bbox
    latitude_range = (
        f"{coordinate_text(south, 'N', 'S')} to {coordinate_text(north, 'N', 'S')}"
    )
    longitude_range = (
        f"{coordinate_text(west, 'E', 'W')} to {coordinate_text(east, 'E', 'W')}"
    )
    return {
        "named_bounds": {
            "west_longitude": west,
            "south_latitude": south,
            "east_longitude": east,
            "north_latitude": north,
        },
        "center": {
            "longitude": round((west + east) / 2, 12),
            "latitude": round((south + north) / 2, 12),
        },
        "display_location": f"{latitude_range}; {longitude_range}",
    }


def extent(payload: dict[str, Any]) -> tuple[dict[str, Any], bool, list[str]]:
    """Describe an authoritative collection envelope without implying filled coverage."""
    strict_keys(payload, {"bounds", "collection", "record_count"}, "input")
    bbox = normalize_bbox(payload.get("bounds"), "bounds")
    collection = payload.get("collection")
    if not isinstance(collection, str) or not collection.strip() or len(collection) > 128:
        raise InputError("collection must be a non-empty string of at most 128 characters")
    record_count = integer(payload.get("record_count"), "record_count", 0, 10_000_000)
    west, south, east, north = bbox
    named_bounds = {"west": west, "south": south, "east": east, "north": north}
    data = {
        "collection": collection.strip(),
        "record_count": record_count,
        "bbox": bbox,
        "bbox_order": ["west", "south", "east", "north"],
        "named_bounds": named_bounds,
        "envelope_center": {
            "longitude": (west + east) / 2,
            "latitude": (south + north) / 2,
        },
        "envelope_area_km2": bbox_area_km2(bbox),
        "geometry_basis": "collection_union_bbox",
        "coverage_semantics": "envelope_only_not_continuous_coverage",
        "place_name_basis": "not_evaluated",
        "geojson": polygon(bbox),
    }
    warnings = [
        "The collection union bbox can include areas with no imagery; use footprint overlap "
        "analysis for actual catalog-envelope coverage."
    ]
    return data, False, warnings


def intersection(rows: Iterable[dict[str, Any]]) -> list[float] | None:
    boxes = [row["bbox"] for row in rows]
    box = [max(item[0] for item in boxes), max(item[1] for item in boxes),
           min(item[2] for item in boxes), min(item[3] for item in boxes)]
    return box if box[0] < box[2] and box[1] < box[3] else None


def pair_iou(left: dict[str, Any], right: dict[str, Any]) -> float:
    common = intersection((left, right))
    common_area = bbox_area_km2(common) if common else 0.0
    union_area = bbox_area_km2(left["bbox"]) + bbox_area_km2(right["bbox"]) - common_area
    return common_area / union_area if union_area else 0.0


def polygon(bbox: list[float]) -> dict[str, Any]:
    west, south, east, north = bbox
    return {"type": "Polygon", "coordinates": [[[west, south], [east, south], [east, north],
                                                    [west, north], [west, south]]]}


def feature_collection(items: list[dict[str, Any]], bbox_key: str) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": polygon(item[bbox_key]),
         "properties": {key: value for key, value in item.items() if key != bbox_key}}
        for item in items
    ]}


def hotspot_rank(item: dict[str, Any]) -> tuple[Any, ...]:
    """Return the deterministic best-first ordering for a hotspot."""
    return (
        -item["count"],
        -item["area_km2"],
        tuple(item["bbox"]),
        tuple((row["collection"], row["record_id"]) for row in item["records"]),
    )


def hotspots(payload: dict[str, Any]) -> tuple[dict[str, Any], bool, list[str]]:
    strict_keys(payload, {"records", "minimum_count", "limit"}, "input")
    rows = records(payload)
    minimum = integer(payload.get("minimum_count", 2), "minimum_count", 2, min(200, len(rows)))
    limit = integer(payload.get("limit", 20), "limit", 1, 100)
    xs = sorted({x for row in rows for x in (row["bbox"][0], row["bbox"][2])})
    best = 0
    candidates: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
    truncated = False
    for west, east in zip(xs, xs[1:]):
        if east <= west:
            continue
        x = (west + east) / 2
        active = [row for row in rows if row["bbox"][0] <= x < row["bbox"][2]]
        ys = sorted({y for row in active for y in (row["bbox"][1], row["bbox"][3])})
        for south, north in zip(ys, ys[1:]):
            if north <= south:
                continue
            y = (south + north) / 2
            support = tuple(row for row in active if row["bbox"][1] <= y < row["bbox"][3])
            if len(support) < minimum or len(support) < best:
                continue
            if len(support) > best:
                best = len(support)
                candidates = {}
                truncated = False
            key = tuple(record_key(row) for row in support)
            if key in candidates:
                continue
            common = intersection(support)
            assert common is not None
            item = {"count": len(support), "bbox": common, "area_km2": bbox_area_km2(common),
                    "location": location_summary(common),
                    "records": [ref(row) for row in support]}
            if len(candidates) < limit:
                candidates[key] = item
                continue
            # A support set deterministically maps to one common bbox, so an
            # evicted set can never become better on a later grid cell. Keep
            # only the exact top-k rows while still recording that more than k
            # distinct maximum-depth supports existed.
            truncated = True
            worst_key = max(candidates, key=lambda candidate: hotspot_rank(candidates[candidate]))
            if hotspot_rank(item) < hotspot_rank(candidates[worst_key]):
                del candidates[worst_key]
                candidates[key] = item
    ranked = sorted(candidates.values(), key=hotspot_rank)
    return {"hotspots": ranked, "maximum_depth": best,
            "bbox_order": ["west", "south", "east", "north"],
            "geometry_basis": "catalog_bbox",
            "exactness": "exact_within_candidates", "geojson": feature_collection(ranked, "bbox")}, truncated, []


def string_list(payload: dict[str, Any], name: str) -> list[str]:
    value = payload.get(name, [])
    if not isinstance(value, list) or len(value) > 16 or any(not isinstance(item, str) or not item.strip() for item in value):
        raise InputError(f"{name} must be an array of at most 16 non-empty strings")
    return sorted({item.strip().casefold() for item in value})


def satisfies(rows: tuple[dict[str, Any], ...], attribute: str, required: list[str]) -> bool:
    return not required or set(required) <= {str(row.get(attribute, "")).casefold() for row in rows}


def aligned_sets(payload: dict[str, Any]) -> tuple[dict[str, Any], bool, list[str]]:
    allowed = {"records", "set_size", "minimum_coverage", "minimum_iou", "minimum_area_km2",
               "required_modalities", "required_products", "required_sensors", "rank_by", "limit",
               "max_combinations"}
    strict_keys(payload, allowed, "input")
    rows = records(payload)
    set_size = integer(payload.get("set_size", 2), "set_size", 2, min(8, len(rows)))
    limit = integer(payload.get("limit", 20), "limit", 1, 100)
    maximum = integer(payload.get("max_combinations", 100_000), "max_combinations", 1, 100_000)
    minimum_coverage = number(payload.get("minimum_coverage", 0.0), "minimum_coverage")
    minimum_iou = number(payload.get("minimum_iou", 0.0), "minimum_iou")
    minimum_area = number(payload.get("minimum_area_km2", 0.0), "minimum_area_km2")
    if not 0 <= minimum_coverage <= 1 or not 0 <= minimum_iou <= 1 or minimum_area < 0:
        raise InputError("coverage and IoU thresholds must be within 0..1 and area must be non-negative")
    rank_by = payload.get("rank_by", "alignment")
    if rank_by not in {"alignment", "common_area"}:
        raise InputError("rank_by must be alignment or common_area")
    requirements = {name: string_list(payload, f"required_{name}s") for name in ("modality", "product", "sensor")}
    if rank_by == "common_area":
        rank = lambda item: (-item["common_area_km2"], -item["minimum_common_coverage"],
                             tuple((row["collection"], row["record_id"]) for row in item["records"]))
    else:
        rank = lambda item: (-item["minimum_common_coverage"], -item["minimum_pairwise_iou"],
                             -item["common_area_km2"],
                             tuple((row["collection"], row["record_id"]) for row in item["records"]))
    ranked: list[dict[str, Any]] = []
    evaluated = 0
    accepted = 0
    evaluation_truncated = False
    for chosen in itertools.combinations(rows, set_size):
        if evaluated >= maximum:
            evaluation_truncated = True
            break
        evaluated += 1
        if any(not satisfies(chosen, name, required) for name, required in requirements.items()):
            continue
        common = intersection(chosen)
        if common is None:
            continue
        common_area = bbox_area_km2(common)
        areas = [bbox_area_km2(row["bbox"]) for row in chosen]
        coverages = [common_area / area for area in areas]
        pairwise = [{"left": ref(left), "right": ref(right), "iou": pair_iou(left, right)}
                    for left, right in itertools.combinations(chosen, 2)]
        if min(coverages) < minimum_coverage or min(item["iou"] for item in pairwise) < minimum_iou or common_area < minimum_area:
            continue
        item = {"records": [ref(row) for row in chosen], "common_bbox": common,
                "common_location": location_summary(common),
                "common_area_km2": common_area, "minimum_common_coverage": min(coverages),
                "coverage_by_record": [{"record": ref(row), "coverage": coverage}
                                       for row, coverage in zip(chosen, coverages)],
                "pairwise_iou": pairwise, "minimum_pairwise_iou": min(row["iou"] for row in pairwise),
                "geometry_basis": "catalog_bbox", "positional_accuracy": "unknown"}
        accepted += 1
        if len(ranked) < limit:
            ranked.append(item)
        else:
            worst = max(range(len(ranked)), key=lambda index: rank(ranked[index]))
            if rank(item) < rank(ranked[worst]):
                ranked[worst] = item
    ranked.sort(key=rank)
    output_truncated = accepted > limit
    truncated = evaluation_truncated or output_truncated
    warnings = ["combination evaluation stopped at max_combinations"] if evaluation_truncated else []
    return {"sets": ranked, "evaluated_combinations": evaluated,
            "bbox_order": ["west", "south", "east", "north"],
            "geometry_basis": "catalog_bbox",
            "exactness": "best_evaluated" if evaluation_truncated else "exact_within_candidates",
            "evaluation_truncated": evaluation_truncated,
            "result_limit_applied": output_truncated,
            "geojson": feature_collection(ranked, "common_bbox")}, truncated, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extent", "hotspots", "aligned-sets"))
    args = parser.parse_args()
    try:
        payload = read_input()
        if args.command == "extent":
            data, truncated, warnings = extent(payload)
        elif args.command == "hotspots":
            data, truncated, warnings = hotspots(payload)
        else:
            data, truncated, warnings = aligned_sets(payload)
        result = {"ok": True, "status": "complete", "data": data, "warnings": warnings,
                  "truncated": truncated, "provenance": {"implementation": IMPLEMENTATION}}
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if len(encoded.encode()) > MAX_OUTPUT_BYTES:
            raise InputError("output exceeds the 8 MiB safety limit")
        print(encoded)
    except InputError as exc:
        print(f"invalid input: {exc}", file=sys.stderr)
        fail(str(exc))
    except Exception as exc:
        print(f"overlap analysis failed safely ({type(exc).__name__})", file=sys.stderr)
        print(json.dumps({"ok": False, "status": "error", "data": None, "warnings": [],
                          "truncated": False,
                          "error": {"code": "execution_failed", "message": "overlap analysis failed safely"},
                          "provenance": {"implementation": IMPLEMENTATION}},
                         sort_keys=True, separators=(",", ":")))
        raise SystemExit(3)


if __name__ == "__main__":
    main()
