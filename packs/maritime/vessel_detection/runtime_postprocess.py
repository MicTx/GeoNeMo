# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic candidate validation, seam suppression, and WGS84 conversion."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from .runtime_contract import RuntimeContractError


def deduplicate_cross_tile(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Suppress only equivalent predictions originating in different overlapping tiles."""
    kept: list[dict[str, Any]] = []
    cells: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for value in sorted(proposals, key=lambda item: (-float(item["score"]), str(item["tile_id"]))):
        x, y = float(value["pixel_x"]), float(value["pixel_y"])
        if not all(math.isfinite(item) for item in (x, y, float(value["score"]))):
            raise RuntimeContractError("detector produced a non-finite candidate")
        if not 0 <= float(value["score"]) <= 1:
            raise RuntimeContractError("detector score is outside [0, 1]")
        cell = (math.floor(x / 3.0), math.floor(y / 3.0))
        duplicate = any(
            value["tile_id"] != old["tile_id"]
            and math.hypot(x - float(old["pixel_x"]), y - float(old["pixel_y"])) <= 3.0
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for old in cells.get((cell[0] + dx, cell[1] + dy), ())
        )
        if not duplicate:
            candidate = dict(value)
            kept.append(candidate)
            cells[cell].append(candidate)
    return sorted(kept, key=lambda item: (float(item["pixel_y"]), float(item["pixel_x"])))


def wgs84_points(proposals: list[dict[str, Any]], reference_raster) -> list[tuple[float, float]]:
    """Convert pixel centers from an affine or GCP raster to WGS84."""
    from pyproj import Transformer
    from rasterio.transform import GCPTransformer

    gcps, gcp_crs = reference_raster.gcps
    if gcps and gcp_crs:
        with GCPTransformer(gcps) as transformer:
            xy = [
                transformer.xy(float(item["pixel_y"]), float(item["pixel_x"]), offset="center")
                for item in proposals
            ]
        source_crs = gcp_crs
    elif reference_raster.crs is not None and not reference_raster.transform.is_identity:
        xy = [
            reference_raster.xy(float(item["pixel_y"]), float(item["pixel_x"]), offset="center")
            for item in proposals
        ]
        source_crs = reference_raster.crs
    else:
        raise RuntimeContractError("reference raster has no usable georeferencing")
    project = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    result = [project.transform(x, y) for x, y in xy]
    if any(not (-180 <= lon <= 180 and -90 <= lat <= 90) for lon, lat in result):
        raise RuntimeContractError("candidate transformed outside WGS84 bounds")
    return result

