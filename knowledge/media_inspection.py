# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded native-raster inspection and display rendering helpers."""

from __future__ import annotations

import io
import math
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .media_georeferencing import RasterGeoreferencing, pixel_center_wgs84

TILE_SIZE = 256


def _rasterio():
    try:
        import rasterio

        return rasterio
    except Exception:  # noqa: BLE001 - Pillow remains a supported fallback
        return None


@contextmanager
def _open_raster(path: Path | str):
    """Open only the selected local file without GDAL sibling/network discovery."""
    rasterio = _rasterio()
    if rasterio is None:
        raise RuntimeError("rasterio is unavailable")
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_SKIP="VRT WMS WCS HTTP",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="",
        GDAL_PAM_ENABLED="NO",
    ):
        with rasterio.open(path) as dataset:
            if dataset.driver not in {"GTiff", "JPEG", "PNG", "WEBP", "JP2OpenJPEG"}:
                raise ValueError("raster driver is unsupported")
            yield dataset


def _selected_bands(raw: str | None, count: int) -> list[int]:
    if raw:
        try:
            selected = [int(value.strip()) for value in raw.split(",") if value.strip()]
        except ValueError as exc:
            raise ValueError("bands must be a comma-separated list of band numbers") from exc
        if not selected or len(selected) > 3 or any(band < 1 or band > count for band in selected):
            raise ValueError("bands must select between one and three available bands")
        return selected
    return list(range(1, min(count, 3) + 1))


def source_description(
    path: Path,
    payload: dict[str, Any],
    *,
    require_windowed: bool = False,
) -> dict[str, Any]:
    """Describe a raster without reading its full pixel array."""
    rasterio = _rasterio()
    if rasterio is not None:
        try:
            with _open_raster(path) as dataset:
                bands = [
                    description or f"Band {number}"
                    for number, description in enumerate(dataset.descriptions, start=1)
                ]
                geo_bbox = None
                if geo_bbox is None and dataset.crs:
                    try:
                        from rasterio.warp import transform_bounds

                        geo_bbox = list(
                            transform_bounds(
                                dataset.crs,
                                "EPSG:4326",
                                *dataset.bounds,
                                densify_pts=21,
                            )
                        )
                    except Exception:  # noqa: BLE001 - bounds are optional metadata
                        geo_bbox = None
                return {
                    "format": dataset.driver,
                    "mode": dataset.dtypes[0] if dataset.dtypes else "unknown",
                    "width": dataset.width,
                    "height": dataset.height,
                    "bands": bands,
                    "band_count": dataset.count,
                    "band_names": bands,
                    "dtypes": list(dataset.dtypes),
                    "nodata": dataset.nodata,
                    "crs": str(dataset.crs) if dataset.crs else None,
                    "geo_bbox": geo_bbox,
                }
        except Exception:  # noqa: BLE001 - ordinary images are handled by Pillow
            if require_windowed:
                raise
    with Image.open(path) as image:
        bands = list(image.getbands())
        return {
            "format": image.format,
            "mode": image.mode,
            "width": image.width,
            "height": image.height,
            "bands": bands,
            "band_count": len(bands),
            "band_names": bands,
            "dtypes": [image.mode] * len(bands),
            "nodata": None,
            "crs": None,
            "geo_bbox": None,
        }


def _display_uint8(
    array: np.ndarray,
    stretch: str,
    bounds: tuple[tuple[float, float], ...] | None = None,
) -> np.ndarray:
    if array.ndim == 2:
        array = array[None, ...]
    channels: list[np.ndarray] = []
    for index, band in enumerate(array[:3]):
        masked = np.ma.asarray(band)
        data = masked.astype(np.float64).filled(np.nan)
        finite = masked.compressed()
        finite = finite[np.isfinite(finite)]
        if not finite.size:
            channels.append(np.zeros(data.shape, dtype=np.uint8))
            continue
        if bounds and index < len(bounds):
            low, high = bounds[index]
        elif stretch == "none" and np.issubdtype(band.dtype, np.integer):
            limits = np.iinfo(band.dtype)
            low, high = float(limits.min), float(limits.max)
        elif stretch == "minmax":
            low, high = float(finite.min()), float(finite.max())
        else:
            low, high = (float(value) for value in np.percentile(finite, [2, 98]))
        if high <= low:
            high = low + 1.0
        channels.append(
            np.nan_to_num(
                np.clip((data - low) * 255.0 / (high - low), 0, 255),
                nan=0.0,
            ).astype(np.uint8)
        )
    if len(channels) == 1:
        return channels[0]
    while len(channels) < 3:
        channels.append(channels[-1])
    return np.stack(channels[:3], axis=-1)


@lru_cache(maxsize=128)
def _global_bounds_cached(
    path_string: str,
    modified_ns: int,
    size: int,
    selected: tuple[int, ...],
    stretch: str,
) -> tuple[tuple[float, float], ...]:
    del modified_ns, size  # They form the coherent-file cache key.
    rasterio = _rasterio()
    if rasterio is None:
        return ()
    from rasterio.enums import Resampling

    with _open_raster(path_string) as dataset:
        scale = min(1.0, 512 / max(dataset.width, dataset.height))
        height = max(1, round(dataset.height * scale))
        width = max(1, round(dataset.width * scale))
        sample = dataset.read(
            selected,
            out_shape=(len(selected), height, width),
            resampling=Resampling.average,
            masked=True,
        )
    bounds: list[tuple[float, float]] = []
    for band in sample:
        finite = np.ma.asarray(band).compressed()
        finite = finite[np.isfinite(finite)]
        if not finite.size:
            bounds.append((0.0, 1.0))
        elif stretch == "none" and np.issubdtype(band.dtype, np.integer):
            limits = np.iinfo(band.dtype)
            bounds.append((float(limits.min), float(limits.max)))
        elif stretch == "minmax":
            bounds.append((float(finite.min()), float(finite.max())))
        else:
            low, high = np.percentile(finite, [2, 98])
            bounds.append((float(low), float(high)))
    return tuple(bounds)


def _global_bounds(
    path: Path,
    selected: list[int],
    stretch: str,
) -> tuple[tuple[float, float], ...]:
    stat = path.stat()
    return _global_bounds_cached(
        str(path),
        stat.st_mtime_ns,
        stat.st_size,
        tuple(selected),
        stretch,
    )


def _image_bytes(array: np.ndarray, format_name: str) -> bytes:
    image = Image.fromarray(array, mode="L" if array.ndim == 2 else "RGB")
    output = io.BytesIO()
    save_image = image.convert("RGB") if format_name == "JPEG" else image
    save_image.save(output, format=format_name, optimize=True)
    return output.getvalue()


def render_preview(
    path: Path,
    *,
    max_width: int,
    max_height: int,
    bands: str | None,
    stretch: str,
    require_windowed: bool = False,
) -> bytes:
    info = source_description(path, {}, require_windowed=require_windowed)
    selected = _selected_bands(bands, info["band_count"])
    scale = min(1.0, max_width / info["width"], max_height / info["height"])
    width = max(1, round(info["width"] * scale))
    height = max(1, round(info["height"] * scale))
    rasterio = _rasterio()
    if rasterio is not None:
        try:
            from rasterio.enums import Resampling

            with _open_raster(path) as dataset:
                array = dataset.read(
                    selected,
                    out_shape=(len(selected), height, width),
                    resampling=Resampling.bilinear,
                    masked=True,
                )
            shown = _display_uint8(array, stretch, _global_bounds(path, selected, stretch))
            return _image_bytes(shown, "JPEG")
        except Exception:  # noqa: BLE001 - fall through for non-raster Pillow sources
            if require_windowed:
                raise
    with Image.open(path) as source:
        image = source.copy()
    image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.convert("RGB").save(output, format="JPEG", optimize=True)
    return output.getvalue()


def tile_geometry(
    width: int,
    height: int,
    max_level: int,
    level: int,
    tile_x: int,
    tile_y: int,
) -> tuple[int, int, int, int, int, int]:
    if level < 0 or level > max_level or tile_x < 0 or tile_y < 0:
        raise ValueError("media tile is outside image bounds")
    scale = 2 ** (max_level - level)
    level_width = math.ceil(width / scale)
    level_height = math.ceil(height / scale)
    level_x = tile_x * TILE_SIZE
    level_y = tile_y * TILE_SIZE
    if level_x >= level_width or level_y >= level_height:
        raise ValueError("media tile is outside image bounds")
    output_width = min(TILE_SIZE, level_width - level_x)
    output_height = min(TILE_SIZE, level_height - level_y)
    left, top = level_x * scale, level_y * scale
    right = min(width, (level_x + output_width) * scale)
    bottom = min(height, (level_y + output_height) * scale)
    return left, top, right, bottom, output_width, output_height


def render_tile(
    path: Path,
    *,
    level: int,
    tile_x: int,
    tile_y: int,
    bands: str | None,
    stretch: str,
    require_windowed: bool = False,
) -> bytes:
    info = source_description(path, {}, require_windowed=require_windowed)
    max_level = max(0, math.ceil(math.log2(max(info["width"], info["height"]) / TILE_SIZE)))
    left, top, right, bottom, width, height = tile_geometry(
        info["width"], info["height"], max_level, level, tile_x, tile_y
    )
    selected = _selected_bands(bands, info["band_count"])
    rasterio = _rasterio()
    if rasterio is not None:
        try:
            from rasterio.enums import Resampling
            from rasterio.windows import Window

            with _open_raster(path) as dataset:
                array = dataset.read(
                    selected,
                    window=Window(left, top, right - left, bottom - top),
                    out_shape=(len(selected), height, width),
                    resampling=Resampling.bilinear,
                    masked=True,
                )
            shown = _display_uint8(array, stretch, _global_bounds(path, selected, stretch))
            return _image_bytes(shown, "PNG")
        except Exception:  # noqa: BLE001 - Pillow handles ordinary images
            if require_windowed:
                raise
    with Image.open(path) as source:
        image = source.crop((left, top, right, bottom))
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    if image.mode not in {"L", "RGB", "RGBA"}:
        image = image.convert("RGB")
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def pixel_value(
    path: Path,
    x: int,
    y: int,
    *,
    require_windowed: bool = False,
    georeferencing: RasterGeoreferencing | None = None,
) -> dict[str, Any]:
    info = source_description(path, {}, require_windowed=require_windowed)
    if x < 0 or y < 0 or x >= info["width"] or y >= info["height"]:
        raise ValueError("pixel is outside image bounds")
    rasterio = _rasterio()
    if rasterio is not None:
        try:
            with _open_raster(path) as dataset:
                values = dataset.read(window=((y, y + 1), (x, x + 1)))[:, 0, 0]
                native = [value.item() if hasattr(value, "item") else value for value in values]
                nodata = bool(
                    dataset.nodata is not None and all(value == dataset.nodata for value in values)
                )
                lonlat: list[float] | None = None
                if georeferencing is not None and georeferencing.supported:
                    lon, lat = pixel_center_wgs84(georeferencing, row=y, col=x)
                    lonlat = [float(lon), float(lat)]
                elif dataset.crs:
                    projected_x, projected_y = dataset.xy(y, x, offset="center")
                    try:
                        from pyproj import Transformer

                        lon, lat = Transformer.from_crs(
                            dataset.crs, "EPSG:4326", always_xy=True
                        ).transform(projected_x, projected_y)
                        lonlat = [float(lon), float(lat)]
                    except Exception:  # noqa: BLE001 - raw pixel values remain useful
                        if str(dataset.crs).upper() in {"EPSG:4326", "OGC:CRS84"}:
                            lonlat = [float(projected_x), float(projected_y)]
            return {"x": x, "y": y, "values": native, "nodata": nodata, "lonlat": lonlat}
        except Exception:  # noqa: BLE001 - Pillow fallback supports ordinary images
            if require_windowed:
                raise
    with Image.open(path) as image:
        value = image.getpixel((x, y))
    values = list(value) if isinstance(value, tuple) else [value]
    return {"x": x, "y": y, "values": values, "nodata": False, "lonlat": None}


def native_histogram(
    path: Path,
    *,
    bands: str | None,
    bins: int,
    require_windowed: bool = False,
) -> dict[str, Any]:
    info = source_description(path, {}, require_windowed=require_windowed)
    selected = _selected_bands(bands, info["band_count"])
    arrays: list[np.ndarray] = []
    rasterio = _rasterio()
    if rasterio is not None:
        try:
            from rasterio.enums import Resampling

            with _open_raster(path) as dataset:
                scale = min(1.0, 512 / max(dataset.width, dataset.height))
                height = max(1, round(dataset.height * scale))
                width = max(1, round(dataset.width * scale))
                sample = dataset.read(
                    selected,
                    out_shape=(len(selected), height, width),
                    resampling=Resampling.average,
                    masked=True,
                )
            arrays = [sample[index] for index in range(sample.shape[0])]
        except Exception:  # noqa: BLE001 - Pillow fallback supports ordinary images
            if require_windowed:
                raise
            arrays = []
    if not arrays:
        with Image.open(path) as source:
            image = source.copy()
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        array = np.asarray(image)
        arrays = (
            [array] if array.ndim == 2 else [array[..., index] for index in range(array.shape[-1])]
        )
        arrays = arrays[: len(selected)]
    results: list[dict[str, Any]] = []
    for band_number, data in zip(selected, arrays, strict=False):
        masked = np.ma.asarray(data)
        finite = masked.compressed()
        finite = finite[np.isfinite(finite)]
        if not finite.size:
            continue
        counts, edges = np.histogram(finite, bins=bins)
        results.append(
            {
                "band": band_number,
                "min": float(finite.min()),
                "max": float(finite.max()),
                "mean": float(finite.mean()),
                "stddev": float(finite.std()),
                "counts": counts.tolist(),
                "edges": edges.tolist(),
            }
        )
    return {
        "sampled": True,
        "sample_size": int(sum(np.ma.asarray(array).count() for array in arrays)),
        "value_kind": "native",
        "bands": results,
    }
