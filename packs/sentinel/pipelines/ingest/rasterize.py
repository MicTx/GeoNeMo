# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode SAFE TCI windows through cugeo.raster for the hosted NIM graph."""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
from nemo_retriever.operators.abstract_operator import AbstractOperator

from cugeo.pipeline.chipper import NODATA_VALUE, Chip, ChipSpec, _apply_stretch, _describe_chip, _windows
from cugeo.pipeline.geo import raster_transform, window_locations
from cugeo.pipeline.pipeline import PAGE_COLUMNS, page_row_from_chip
from cugeo.pipeline.safe import SafeProduct

logger = logging.getLogger(__name__)

RASTER_BACKENDS = ("cugeo_raster",)
DEFAULT_RASTER_BACKEND = "cugeo_raster"
RASTER_STAGE_NAME = "Sentinel2RasterOperator"


class RasterBackendError(RuntimeError):
    """Raised when the cugeo-raster SAFE decoder cannot be used."""


def resolve_raster_backend(explicit: str | None = None) -> str:
    """Require the native cugeo-raster windowed reader."""
    if not explicit:
        from cugeo.pipeline.ingest import load_dotenv

        load_dotenv()
    value = (explicit or os.environ.get("CUGEO_PIPELINE_RASTER_BACKEND") or DEFAULT_RASTER_BACKEND).strip().lower()
    if value not in RASTER_BACKENDS:
        raise ValueError(f"Unknown raster backend {value!r}; expected one of {', '.join(RASTER_BACKENDS)}")
    return value


def load_cugeo_raster() -> Any:
    """Import cugeo-raster or raise an install hint."""
    try:
        cugeo_raster = importlib.import_module("cugeo.raster")
    except ImportError as exc:
        raise RasterBackendError(
            "Install cugeo-raster with nvJPEG2000 support; "
            "see packs/sentinel/pipelines/ingest/README.md."
        ) from exc
    return cugeo_raster


def iter_raster_chips(
    product: SafeProduct,
    spec: ChipSpec | None = None,
    *,
    open_product: Callable[..., Any] | None = None,
    open_raster: Callable[..., Any] | None = None,
    backend: str = "cugeo_raster",
    on_device: bool = False,
) -> Iterator[tuple[Chip, Any, dict[str, Any]]]:
    """Yield ``(chip, rgb, raster metadata)`` from cugeo-raster window reads.

    Both openers default to ``cugeo_raster.open``. Tests can inject readers without
    loading the native library. ``on_device=True`` leaves each window in the
    decoder's CUDA buffer; the caller must not require a NumPy copy.
    """
    spec = spec or ChipSpec()
    backend = resolve_raster_backend(backend)
    if open_product is None or open_raster is None:
        cugeo_raster = load_cugeo_raster()
        open_product = open_product or cugeo_raster.open
        open_raster = open_raster or cugeo_raster.open

    with open_product(product.metadata_path) as safe, open_raster(product.tci_path) as dataset:
        extra = _safe_record(safe, product)
        with safe.open_band("B02", resolution_metres=10) as reference:
            expected_transform = raster_transform(reference)
            transform = raster_transform(dataset)
            if (
                (dataset.height, dataset.width) != (reference.height, reference.width)
                or str(dataset.crs) != str(reference.crs)
                or not transform.almost_equals(expected_transform, precision=1e-8)
            ):
                raise RasterBackendError(f"{product.tci_path} does not match the native SAFE 10 m grid")
        crs = str(dataset.crs)
        if dataset.count != 3:
            raise RasterBackendError(f"TCI JPEG2000 must have 3 bands; cugeo-raster reported {dataset.count}")
        dtype = dataset.dtypes[0]
        origins = list(_windows(dataset.height, dataset.width, spec))
        locations = window_locations(transform, crs, origins, spec.size)
        stretch = None
        if spec.stretch:
            stretch = _preview_stretch(dataset, spec, dtype=dtype)
        emitted = 0
        skipped_nodata = 0
        logger.info("Rasterizing %s with %s (%d x %d)", product.tci_path.name, backend, dataset.width, dataset.height)
        for index, (row, col) in enumerate(origins):
            window = _window(col, row, spec.size)
            array = _read_window(
                dataset,
                window,
                dtype=dtype,
                on_device=on_device,
            )
            nodata_fraction = _nodata_fraction(array)
            if nodata_fraction > spec.max_nodata_fraction:
                skipped_nodata += 1
                continue
            if stretch is not None:
                array = _apply_stretch_device(array, *stretch) if on_device else _apply_stretch(array, *stretch)
            elif not _is_uint8(array):
                raise RasterBackendError(f"TCI samples are {array.dtype}; pass stretch=True so chips stay 8-bit RGB")
            yield (
                _describe_chip(
                    product,
                    transform,
                    crs,
                    row,
                    col,
                    spec.size,
                    nodata_fraction,
                    float(array.mean()),
                    tuple(values[index] for values in locations),
                ),
                array,
                extra,
            )
            emitted += 1
            if emitted % 50 == 0:
                logger.info("Rasterized %d chips", emitted)
            if spec.limit is not None and emitted >= spec.limit:
                logger.info("Stopping at chip limit of %d", spec.limit)
                break
        logger.info("Rasterized %d chips (skipped %d for nodata)", emitted, skipped_nodata)


def _safe_record(safe: Any, product: SafeProduct) -> dict[str, Any]:
    bands = safe.bands
    return {
        "raster_backend": "cugeo_raster",
        "raster_route": "cugeo_raster-jpeg2000",
        "safe_level": safe.level,
        "safe_granule": product.granule_dir.name,
        "safe_bands": " ".join(f"{band.name}:{band.resolution_metres}" for band in bands),
    }


def _window(col: int, row: int, size: int) -> Any:
    """cugeo-raster windows are ``(x, y, width, height)`` with column-major x."""
    from cugeo.raster.windows import Window

    return Window(col, row, size, size)


def _cupy_module() -> Any:
    try:
        import cupy as cp
    except ImportError as exc:
        raise RasterBackendError(
            "cugeo-raster JPEG2000 decode writes into a CUDA array. Install CuPy and a cugeo-raster build "
            "with nvJPEG2000 support."
        ) from exc
    return cp


def _cuda_out(height: int, width: int, bands: int, dtype: Any) -> Any:
    """Caller-owned CUDA output. cugeo-raster refuses host buffers for JPEG2000."""
    return _cupy_module().empty((bands, height, width), dtype=dtype)


def _read_window(
    dataset: Any,
    window: Any,
    *,
    dtype: Any,
    on_device: bool = False,
) -> Any:
    cp = _cupy_module()
    with cp.cuda.Stream(non_blocking=True) as stream:
        out = _cuda_out(window.height, window.width, 3, dtype)
        decoded = dataset.read(
            indexes=(1, 2, 3),
            window=window,
            out=out,
            backend="nvjpeg2k",
            overview_policy="base",
            stream=stream,
        )
        array = out if decoded is None else decoded
        if on_device:
            return _as_device_hwc(array)
        return _as_hwc(_to_numpy(array))


def _as_device_hwc(array: Any) -> Any:
    """Return ``H x W x 3`` without copying a CUDA buffer to the host."""
    shape = tuple(getattr(array, "shape", ()))
    if len(shape) != 3:
        raise RasterBackendError(f"cugeo-raster chip must be 3-D, got shape {shape}")
    if shape[0] != 3 and shape[-1] == 3:
        return array
    if shape[0] == 3:
        transpose = getattr(array, "transpose", None)
        if not callable(transpose):
            raise RasterBackendError(f"cugeo-raster chip must have 3 bands, got shape {shape}")
        return transpose(1, 2, 0)
    raise RasterBackendError(f"cugeo-raster chip must have 3 bands, got shape {shape}")


def _array_module(array: Any) -> Any:
    if type(array).__module__.split(".")[0] == "cupy":
        import cupy as cp

        return cp
    return np


def _nodata_fraction(array: Any) -> float:
    module = _array_module(array)
    return float(module.all(array == NODATA_VALUE, axis=2).mean())


def _is_uint8(array: Any) -> bool:
    return np.dtype(getattr(array, "dtype", np.uint8)) == np.uint8


def _apply_stretch_device(array: Any, low: Any, high: Any) -> Any:
    """Stretch a CUDA window in place's library. Host arrays are uploaded once."""
    import cupy as cp

    values = array if _array_module(array) is cp else cp.asarray(array)
    low_v = cp.asarray(np.asarray(low), dtype=cp.float32)
    high_v = cp.asarray(np.asarray(high), dtype=cp.float32)
    scaled = (values.astype(cp.float32) - low_v) * (255.0 / (high_v - low_v))
    return cp.clip(scaled, 0, 255).astype(cp.uint8)


def _to_numpy(array: Any) -> np.ndarray:
    getter = getattr(array, "get", None)
    if callable(getter):
        return np.asarray(getter())
    return np.asarray(array)


def _as_hwc(array: np.ndarray) -> np.ndarray:
    """Return a ``H x W x 3`` view, accepting cugeo-raster BIP or BSQ output."""
    if array.ndim != 3:
        raise RasterBackendError(f"cugeo-raster chip must be 3-D, got shape {array.shape}")
    if array.shape[0] != 3 and array.shape[-1] == 3:
        return array
    if array.shape[0] == 3:
        return np.moveaxis(array, 0, -1)
    raise RasterBackendError(f"cugeo-raster chip must have 3 bands, got shape {array.shape}")


def _preview_stretch(
    dataset: Any,
    spec: ChipSpec,
    *,
    dtype: Any,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Percentile stretch from one reduced CUDA read of the whole tile."""
    low_pct, high_pct = spec.stretch_percentiles
    height, width = min(1024, dataset.height), min(1024, dataset.width)
    from cugeo.raster.enums import Resampling

    resampling = Resampling.nearest if (height, width) == (dataset.height, dataset.width) else Resampling.bilinear
    out = _cuda_out(height, width, 3, dtype)
    decoded = dataset.read(
        indexes=(1, 2, 3),
        out=out,
        resampling=resampling,
        backend="nvjpeg2k",
    )
    preview = _as_hwc(_to_numpy(out if decoded is None else decoded))
    valid = preview[~np.all(preview == NODATA_VALUE, axis=2)]
    if valid.size == 0:
        return None
    low, high = np.percentile(valid, [low_pct, high_pct], axis=0)
    if np.any(high <= low):
        return None
    return low.astype(np.float32), high.astype(np.float32)


class Sentinel2RasterOperator(AbstractOperator):
    """Expand SAFE paths into page rows by decoding JPEG2000 with cugeo-raster.

    Input is a DataFrame with a ``path`` column pointing at SAFE product
    directories. Output matches the page-row schema used by
    ``Sentinel2ChipOperator``, so collapse, Clay, and the vector store are
    unchanged. Pixels come from windowed cugeo-raster reads of the TCI JPEG2000
    after ``cugeo_raster.open`` checks the product catalog.
    """

    PRESERVE_PANDAS_OUTPUT = True

    def __init__(self, spec: ChipSpec | None = None, backend: str = "cugeo_raster") -> None:
        resolved = spec or ChipSpec()
        super().__init__(spec=resolved, backend=backend)
        self.spec = resolved
        self.backend = resolve_raster_backend(backend)

    def preprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def process(self, data: Any, **kwargs: Any) -> Any:
        if not isinstance(data, pd.DataFrame) or data.empty:
            return pd.DataFrame(columns=list(PAGE_COLUMNS))

        rows: list[dict[str, Any]] = []
        for _, row in data.iterrows():
            product_path = row.get("path")
            if not product_path:
                continue
            from cugeo.pipeline.l1b import page_rows_for_l1b

            l1b_rows = page_rows_for_l1b(product_path, self.spec)
            if l1b_rows is not None:
                rows.extend(l1b_rows)
                continue
            product = SafeProduct.from_dir(str(product_path))
            rows.extend(self._rows_for_product(product))

        if not rows:
            return pd.DataFrame(columns=list(PAGE_COLUMNS))
        return pd.DataFrame(rows)

    def postprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def _rows_for_product(self, product: SafeProduct) -> list[dict[str, Any]]:
        return [
            page_row_from_chip(product, chip, array, page_number=index, extra_content=extra)
            for index, (chip, array, extra) in enumerate(
                iter_raster_chips(product, self.spec, backend=self.backend), start=1
            )
        ]
