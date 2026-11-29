# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative, bounded raster georeferencing helpers.

Catalog footprints are deliberately absent from this module.  A raster is
georeferenceable only when the raster itself contains an affine CRS or GCPs,
or when an explicit local annotation supplies a geolocation grid. A sensor pack
reads its annotations (``PartRegistry.add_annotation_reader``), such as the
Sentinel pack's Sentinel-1 annotations.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from affine import Affine

if TYPE_CHECKING:
    from rasterio.control import GroundControlPoint
    from rasterio.crs import CRS
    from rasterio.windows import Window

MAX_GCP_COUNT = 16_500
MAX_SOURCE_PIXELS = 16_000_000
MAX_OUTPUT_PIXELS = 4_000_000
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_BAND_COUNT = 16
PERIMETER_SEGMENTS = 32


class GeoreferencingStatus(StrEnum):
    """The authoritative source selected for a raster transform."""

    AFFINE_CRS = "affine_crs"
    EMBEDDED_GCPS = "embedded_gcps"
    # A pack's annotation grid. The wire value keeps its first name (public contract).
    ANNOTATION_GCPS = "safe_annotation_gcps"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class RasterGeoreferencing:
    """A resolved raster-to-world transform, or an explicit unsupported result."""

    status: GeoreferencingStatus
    crs: CRS | None = None
    transform: Affine | None = None
    gcps: tuple[GroundControlPoint, ...] = ()
    reason: str | None = None

    @property
    def method(self) -> str:
        """Return the stable wire-friendly method name."""
        return self.status.value

    @property
    def supported(self) -> bool:
        return self.status is not GeoreferencingStatus.UNSUPPORTED


# read(annotation_path, *, raster_width, raster_height) returns the annotation's
# geolocation grid as GCPs in EPSG:4326, or raises OSError or ValueError.
AnnotationReader = Callable[..., "tuple[GroundControlPoint, ...]"]


def _unsupported(reason: str) -> RasterGeoreferencing:
    return RasterGeoreferencing(GeoreferencingStatus.UNSUPPORTED, reason=reason)


def _usable_affine(value: Affine) -> bool:
    coefficients = (value.a, value.b, value.c, value.d, value.e, value.f)
    return (
        all(math.isfinite(number) for number in coefficients)
        and not value.almost_equals(Affine.identity())
        and not math.isclose(value.a * value.e - value.b * value.d, 0.0, abs_tol=1e-15)
    )


def usable_gcps(
    gcps: tuple[GroundControlPoint, ...],
    *,
    width: int | None = None,
    height: int | None = None,
) -> bool:
    if len(gcps) < 3:
        return False
    if any(
        not all(
            math.isfinite(value)
            for value in (point.row, point.col, point.x, point.y, point.z)
        )
        for point in gcps
    ):
        return False
    def noncollinear(points: set[tuple[float, float]]) -> bool:
        if len(points) < 3:
            return False
        first, second = tuple(points)[:2]
        return any(
            not math.isclose(
                (second[0] - first[0]) * (point[1] - first[1])
                - (second[1] - first[1]) * (point[0] - first[0]),
                0.0,
                abs_tol=1e-12,
            )
            for point in points
        )

    pixels = {(point.row, point.col) for point in gcps}
    world = {(point.y, point.x) for point in gcps}
    if not noncollinear(pixels) or not noncollinear(world):
        return False
    rows = [point.row for point in gcps]
    cols = [point.col for point in gcps]
    if width is not None and (min(cols) > 0.5 or max(cols) < width - 1.0):
        return False
    if height is not None and (min(rows) > 0.5 or max(rows) < height - 1.0):
        return False
    return True


def _annotation_reader() -> AnnotationReader | None:
    from geonemo.core.parts import environment_parts

    readers = environment_parts().annotation_readers
    return readers[0] if readers else None


def resolve_raster_georeferencing(
    raster_path: Path | str,
    *,
    annotation_path: Path | str | None = None,
) -> RasterGeoreferencing:
    """Resolve georeferencing in strict affine, embedded-GCP, annotation order."""
    import rasterio
    from rasterio.crs import CRS

    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_SKIP="VRT WMS WCS HTTP",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="",
        GDAL_PAM_ENABLED="NO",
    ):
        with rasterio.open(raster_path) as dataset:
            if dataset.crs is not None and _usable_affine(dataset.transform):
                return RasterGeoreferencing(
                    GeoreferencingStatus.AFFINE_CRS,
                    crs=dataset.crs,
                    transform=dataset.transform,
                )
            embedded_gcps, embedded_crs = dataset.gcps
            embedded = tuple(embedded_gcps)
            if embedded_crs is not None and usable_gcps(
                embedded,
                width=dataset.width,
                height=dataset.height,
            ):
                return RasterGeoreferencing(
                    GeoreferencingStatus.EMBEDDED_GCPS,
                    crs=embedded_crs,
                    gcps=embedded,
                )
            if annotation_path is None:
                return _unsupported("raster has no authoritative affine CRS or embedded GCPs")
            read_annotation = _annotation_reader()
            if read_annotation is None:
                return _unsupported("no installed pack reads the raster's annotation")
            try:
                annotation_gcps = read_annotation(
                    annotation_path,
                    raster_width=dataset.width,
                    raster_height=dataset.height,
                )
            except (OSError, ValueError) as exc:
                return _unsupported(f"raster annotation is unusable: {exc}")
            return RasterGeoreferencing(
                GeoreferencingStatus.ANNOTATION_GCPS,
                crs=CRS.from_epsg(4326),
                gcps=annotation_gcps,
            )


def _require_supported(georeferencing: RasterGeoreferencing) -> None:
    if not georeferencing.supported or georeferencing.crs is None:
        raise ValueError(georeferencing.reason or "raster georeferencing is unsupported")


def _source_xy(
    georeferencing: RasterGeoreferencing,
    row: float,
    col: float,
    *,
    offset: str = "center",
) -> tuple[float, float]:
    _require_supported(georeferencing)
    if georeferencing.transform is not None:
        offsets = {"center": (0.5, 0.5), "ul": (0.0, 0.0)}
        col_offset, row_offset = offsets[offset]
        x, y = georeferencing.transform * (col + col_offset, row + row_offset)
        return float(x), float(y)
    from rasterio.transform import GCPTransformer

    with GCPTransformer(list(georeferencing.gcps)) as transformer:
        x, y = transformer.xy(row, col, offset=offset)
    return float(x), float(y)


def _source_coordinates(
    georeferencing: RasterGeoreferencing,
    rows: list[float],
    cols: list[float],
) -> tuple[list[float], list[float]]:
    """Transform pixel-corner coordinates in one bounded transformer call."""
    _require_supported(georeferencing)
    if georeferencing.transform is not None:
        transformed = [
            georeferencing.transform * (col, row)
            for row, col in zip(rows, cols, strict=True)
        ]
        return (
            [float(coordinate[0]) for coordinate in transformed],
            [float(coordinate[1]) for coordinate in transformed],
        )
    from rasterio.transform import GCPTransformer

    with GCPTransformer(list(georeferencing.gcps)) as transformer:
        xs, ys = transformer.xy(rows, cols, offset="ul")
    return [float(value) for value in xs], [float(value) for value in ys]


def pixel_center_wgs84(
    georeferencing: RasterGeoreferencing,
    *,
    row: float,
    col: float,
) -> tuple[float, float]:
    """Transform one pixel center to ``(longitude, latitude)`` in WGS84."""
    from rasterio.crs import CRS
    from rasterio.warp import transform

    x, y = _source_xy(georeferencing, row, col)
    if georeferencing.crs == CRS.from_epsg(4326):
        return x, y
    longitude, latitude = transform(georeferencing.crs, "EPSG:4326", [x], [y])
    return float(longitude[0]), float(latitude[0])


def _window_bounds_wgs84(
    georeferencing: RasterGeoreferencing,
    window: Window,
) -> tuple[float, float, float, float]:
    from rasterio.crs import CRS
    from rasterio.warp import transform

    row_min = float(window.row_off)
    row_max = float(window.row_off + window.height)
    col_min = float(window.col_off)
    col_max = float(window.col_off + window.width)
    row_samples = np.linspace(row_min, row_max, PERIMETER_SEGMENTS + 1).tolist()
    col_samples = np.linspace(col_min, col_max, PERIMETER_SEGMENTS + 1).tolist()
    rows = (
        [row_min] * len(col_samples)
        + [row_max] * len(col_samples)
        + row_samples
        + row_samples
    )
    cols = (
        col_samples
        + col_samples
        + [col_min] * len(row_samples)
        + [col_max] * len(row_samples)
    )
    xs, ys = _source_coordinates(georeferencing, rows, cols)
    if georeferencing.crs == CRS.from_epsg(4326):
        longitudes, latitudes = xs, ys
    else:
        longitudes, latitudes = transform(georeferencing.crs, "EPSG:4326", xs, ys)
    if max(longitudes) - min(longitudes) > 180:
        raise ValueError("georeferencing across the antimeridian is unsupported")
    if any(not -180 <= value <= 180 for value in longitudes) or any(
        not -90 <= value <= 90 for value in latitudes
    ):
        raise ValueError("georeferencing produces coordinates outside WGS84 bounds")
    bounds = min(longitudes), min(latitudes), max(longitudes), max(latitudes)
    invalid_extent = bounds[0] >= bounds[2] or bounds[1] >= bounds[3]
    if not all(math.isfinite(value) for value in bounds) or invalid_extent:
        raise ValueError("georeferencing cannot produce a finite window extent")
    return bounds


def raster_bounds_wgs84(
    georeferencing: RasterGeoreferencing,
    *,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Return authoritative WGS84 bounds for the complete raster."""
    from rasterio.windows import Window

    if width < 1 or height < 1:
        raise ValueError("raster dimensions must be positive")
    return _window_bounds_wgs84(georeferencing, Window(0, 0, width, height))


def georeferenced_window_geotiff(
    raster_path: Path | str,
    georeferencing: RasterGeoreferencing,
    *,
    col_off: int,
    row_off: int,
    width: int,
    height: int,
    output_width: int,
    output_height: int,
    bands: tuple[int, ...] | None = None,
    max_source_pixels: int = MAX_SOURCE_PIXELS,
    max_output_pixels: int = MAX_OUTPUT_PIXELS,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> bytes:
    """Warp a bounded pixel window to an in-memory EPSG:4326 GeoTIFF."""
    import rasterio
    from rasterio.control import GroundControlPoint
    from rasterio.enums import Resampling
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject
    from rasterio.windows import Window

    _require_supported(georeferencing)
    dimensions = (col_off, row_off, width, height, output_width, output_height)
    if any(not isinstance(value, int) or isinstance(value, bool) for value in dimensions):
        raise ValueError("window offsets and dimensions must be integers")
    if col_off < 0 or row_off < 0 or min(width, height, output_width, output_height) < 1:
        raise ValueError("window offsets must be non-negative and dimensions must be positive")
    if width * height > max_source_pixels:
        raise ValueError("source window exceeds the pixel limit")
    if output_width * output_height > max_output_pixels:
        raise ValueError("output window exceeds the pixel limit")

    window = Window(col_off, row_off, width, height)
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_SKIP="VRT WMS WCS HTTP",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="",
        GDAL_PAM_ENABLED="NO",
    ):
        with rasterio.open(raster_path) as dataset:
            exceeds_width = window.col_off + window.width > dataset.width
            exceeds_height = window.row_off + window.height > dataset.height
            if exceeds_width or exceeds_height:
                raise ValueError("source window exceeds the raster bounds")
            selected = bands or tuple(range(1, dataset.count + 1))
            if (
                not selected
                or len(selected) > min(dataset.count, MAX_BAND_COUNT)
                or len(set(selected)) != len(selected)
            ):
                raise ValueError("bands must uniquely select available raster bands")
            if any(
                not isinstance(band, int) or band < 1 or band > dataset.count
                for band in selected
            ):
                raise ValueError("bands must uniquely select available raster bands")
            dtype = np.dtype(dataset.dtypes[selected[0] - 1])
            if any(np.dtype(dataset.dtypes[band - 1]) != dtype for band in selected):
                raise ValueError("selected bands must share one data type")
            source_bytes = width * height * len(selected) * dtype.itemsize
            if source_bytes > max_output_bytes:
                raise ValueError("source window exceeds the byte limit")
            output_bytes = output_width * output_height * len(selected) * dtype.itemsize
            if output_bytes > max_output_bytes:
                raise ValueError("output window exceeds the byte limit")
            source = dataset.read(selected, window=window)
            selected_masks = dataset.read_masks(selected, window=window)
            source_mask = np.min(selected_masks, axis=0)
            nodata = dataset.nodata

        destination = np.zeros((len(selected), output_height, output_width), dtype=dtype)
        destination_mask = np.zeros((output_height, output_width), dtype=np.uint8)
        destination_transform = from_bounds(
            *_window_bounds_wgs84(georeferencing, window),
            output_width,
            output_height,
        )
        warp_options: dict[str, object] = {
            "src_crs": georeferencing.crs,
            "src_nodata": nodata,
            "dst_transform": destination_transform,
            "dst_crs": "EPSG:4326",
            "dst_nodata": nodata,
            "resampling": Resampling.nearest,
            "num_threads": 1,
            "warp_mem_limit": max(1, max_output_bytes // (1024 * 1024)),
        }
        if georeferencing.transform is not None:
            warp_options["src_transform"] = georeferencing.transform * Affine.translation(
                col_off, row_off
            )
        else:
            warp_options["gcps"] = [
                GroundControlPoint(
                    row=point.row - row_off,
                    col=point.col - col_off,
                    x=point.x,
                    y=point.y,
                    z=point.z,
                    id=point.id,
                    info=point.info,
                )
                for point in georeferencing.gcps
            ]
        reproject(source, destination, **warp_options)
        mask_options = {
            **warp_options,
            "src_nodata": 0,
            "dst_nodata": 0,
        }
        reproject(source_mask, destination_mask, **mask_options)

        with MemoryFile() as memory:
            with memory.open(
                driver="GTiff",
                width=output_width,
                height=output_height,
                count=len(selected),
                dtype=dtype,
                crs="EPSG:4326",
                transform=destination_transform,
                nodata=nodata,
                compress="deflate",
            ) as output:
                output.write(destination)
                output.write_mask(destination_mask)
            payload = memory.read()
    if len(payload) > max_output_bytes:
        raise ValueError("encoded output exceeds the byte limit")
    return payload


__all__ = [
    "MAX_GCP_COUNT",
    "AnnotationReader",
    "GeoreferencingStatus",
    "RasterGeoreferencing",
    "georeferenced_window_geotiff",
    "pixel_center_wgs84",
    "raster_bounds_wgs84",
    "resolve_raster_georeferencing",
    "usable_gcps",
]
