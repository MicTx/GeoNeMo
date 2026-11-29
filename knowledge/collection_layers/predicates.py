# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed exact predicates over admitted source values; scores are not probabilities."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime

from .contracts import LayerError
from .fields import MISSING

# Raised for a malformed stored value. A query excludes that row and reports
# it, rather than failing for every reader of the concept.
SOURCE_VALUE_ERRORS = frozenset({"INVALID_GEOMETRY", "INVALID_TIME", "INVALID_TEXT"})


def attribute(actual, op, expected):
    import json

    if op not in {"eq", "in", "gte", "lte", "exists"}:
        raise LayerError("INVALID_QUERY", "attribute operator is unsupported")
    if op == "exists":
        if type(expected) is not bool:
            raise LayerError("INVALID_QUERY", "exists requires a boolean")
        return (actual is not MISSING) == expected
    if op == "in" and (not isinstance(expected, list) or len(expected) > 100):
        raise LayerError("INVALID_QUERY", "membership requires at most 100 values")
    if actual is MISSING:
        return False

    def equal(a, b):
        # Integers and floats compare by value, as gte/lte already do, so a
        # stored 4.0 equals a requested 4. Booleans are never numbers here.
        if type(a) in {int, float} and type(b) in {int, float}:
            return a == b
        return type(a) is type(b) and json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)

    if op == "eq":
        return equal(actual, expected)
    if op == "in":
        return any(equal(actual, item) for item in expected)
    numeric = type(actual) in {int, float} and type(expected) in {int, float}
    if not numeric and not (isinstance(actual, str) and isinstance(expected, str)):
        return False
    return actual >= expected if op == "gte" else actual <= expected


def geometry(value, crs):
    from shapely.geometry import shape

    if not isinstance(value, dict):
        raise LayerError("INVALID_GEOMETRY", "spatial values require GeoJSON geometry")
    try:
        geom = shape(value)
    except Exception:
        raise LayerError("INVALID_GEOMETRY", "geometry cannot be decoded") from None
    if (
        not geom.is_valid
        or geom.is_empty
        or geom.has_z
        or not all(math.isfinite(x) for x in geom.bounds)
    ):
        raise LayerError("INVALID_GEOMETRY", "geometry must be valid, finite and two dimensional")
    if crs.upper() == "EPSG:4326":
        minx, miny, maxx, maxy = geom.bounds
        if not (-180 <= minx <= maxx <= 180 and -90 <= miny <= maxy <= 90):
            raise LayerError("INVALID_GEOMETRY", "geographic coordinates are outside WGS84 bounds")

        def check_parts(raw):
            coordinates = raw.get("coordinates", [])
            pending = [coordinates]
            while pending:
                ring = pending.pop()
                if isinstance(ring, list) and ring and isinstance(ring[0], (list, tuple)):
                    if ring[0] and isinstance(ring[0][0], (float, int)):
                        if any(
                            abs(float(a[0]) - float(b[0])) > 180
                            for a, b in zip(ring, ring[1:], strict=False)
                        ):
                            raise LayerError(
                                "INVALID_GEOMETRY",
                                "split dateline-crossing geometry before planar predicates",
                            )
                    else:
                        pending.extend(ring)
            for child in raw.get("geometries", []):
                check_parts(child)

        check_parts(value)
    return geom


def spatial(actual, condition, crs):
    if actual is MISSING or actual is None:
        return False
    left, right = geometry(actual, crs), geometry(condition.geometry, crs)
    return bool(getattr(left, condition.relation)(right))


def instant(value):
    if not isinstance(value, str):
        raise LayerError("INVALID_TIME", "temporal source values require RFC3339 strings")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise LayerError("INVALID_TIME", "temporal source value is invalid") from None
    if result.tzinfo is None:
        raise LayerError("INVALID_TIME", "temporal source values require a timezone")
    return result.astimezone(UTC)


def temporal(actual, condition):
    if actual is MISSING or actual is None:
        return False
    value = instant(actual)
    return (condition.start is None or value >= condition.start) and (
        condition.end is None or value <= condition.end
    )


def lexical(actual, condition):
    if actual is MISSING or actual is None:
        return False, 0.0
    if not isinstance(actual, str):
        raise LayerError("INVALID_TEXT", "lexical source values require strings")
    expected = re.findall(r"\w+", condition.text.casefold())
    terms = set(re.findall(r"\w+", actual.casefold()))
    count = sum(term in terms for term in expected)
    matches = count == len(expected) if condition.mode == "all" else count > 0
    return matches, float(count)
