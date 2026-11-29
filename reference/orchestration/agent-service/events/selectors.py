# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded catalog event selectors independent of agent missions.

Only the agent service selects events, so they moved here from core.
"""

from shapely.errors import ShapelyError
from shapely.geometry import shape


def validate_selector(value):
    if set(value) - {"filters", "region"}:
        raise ValueError("unsupported event selector")
    filters = value.get("filters", {})
    if (
        not isinstance(filters, dict)
        or len(filters) > 16
        or set(filters) - {"sensor", "platform", "product", "modality", "instrument"}
        or any(not isinstance(v, str) or not v or len(v) > 128 for v in filters.values())
    ):
        raise ValueError("event selectors require bounded exact metadata")
    if value.get("region") is not None:
        region = shape(value["region"])
        if (
            region.geom_type not in {"Polygon", "MultiPolygon"}
            or not region.is_valid
            or region.is_empty
        ):
            raise ValueError("event region must be a valid polygon")
        if region.area <= 0 or len(region.wkb) > 65536:
            raise ValueError("event region must have bounded positive area")
    return value


def matches(selector, event):
    if not selector:
        return True
    for candidate in (event.before, event.after):
        if candidate is None:
            continue
        if any(candidate.get(k) != v for k, v in selector.get("filters", {}).items()):
            continue
        if selector.get("region") is None or candidate.get("footprint") is None:
            return True
        try:
            footprint = shape(candidate["footprint"])
            if not footprint.is_valid or footprint.is_empty:
                return True
            if shape(selector["region"]).intersection(footprint).area > 0:
                return True
        except (ValueError, TypeError, ShapelyError):
            return True
    return False
