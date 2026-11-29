# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt native raster grids and coordinate arrays to cugeo.proj."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from affine import Affine
from cugeo.proj import Transformer

from cugeo.pipeline.safe import SafeProductError

WGS84 = "EPSG:4326"


def raster_transform(dataset) -> Affine:
    """Require a native dataset's finite, invertible pixel-corner transform and CRS."""
    transform = dataset.transform
    if transform is None or dataset.crs is None:
        raise SafeProductError("Raster dataset requires a transform and CRS")
    value = Affine(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f)
    if not np.isfinite(tuple(value)[:6]).all() or value.determinant == 0:
        raise SafeProductError("Raster dataset has an invalid transform")
    return value


def to_lonlat(source_crs: str, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Transform equally shaped coordinate arrays to finite WGS84 longitude/latitude."""
    xs, ys = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if xs.shape != ys.shape:
        raise ValueError("Coordinate array shapes differ")
    if xs.size == 0:
        return xs.copy(), ys.copy()
    with Transformer.from_crs(source_crs, WGS84, always_xy=True) as transformer:
        lon, lat = transformer.transform(xs.reshape(-1), ys.reshape(-1))
    lon, lat = np.asarray(lon).reshape(xs.shape), np.asarray(lat).reshape(ys.shape)
    if not (np.isfinite(lon).all() and np.isfinite(lat).all() and (np.abs(lat) <= 90).all()):
        raise SafeProductError("Raster coordinates do not transform to finite WGS84 positions")
    return lon, lat


def window_locations(transform: Affine, crs: str, origins: Sequence[tuple[int, int]], size: int):
    """Return projected corners and WGS84 corners/centers in one transform per product/batch."""
    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 2)
    rows, cols = origins[:, 0, None], origins[:, 1, None]
    dx = np.array([0, size, size, 0, size / 2])
    dy = np.array([0, 0, size, size, size / 2])
    xs, ys = transform * (cols + dx, rows + dy)
    lons, lats = to_lonlat(crs, xs, ys)
    return xs, ys, lons, lats


def bounds_to_wgs84(source_crs: str, min_x: float, min_y: float, max_x: float, max_y: float):
    """Transform all four projected corners to WGS84 ``(west, south, east, north)``."""
    lons, lats = to_lonlat(source_crs, [min_x, min_x, max_x, max_x], [min_y, max_y, min_y, max_y])
    return float(lons.min()), float(lats.min()), float(lons.max()), float(lats.max())


def bbox_wkt(west: float, south: float, east: float, north: float) -> str:
    corners = [(west, south), (east, south), (east, north), (west, north), (west, south)]
    return "POLYGON((" + ", ".join(f"{lon:.6f} {lat:.6f}" for lon, lat in corners) + "))"
