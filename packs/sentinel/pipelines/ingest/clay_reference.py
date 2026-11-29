# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit reference footprints and COG-compatible radiometry for SAFE inputs.

Sampling uses the native raster pixel contract. Reference footprints use
projected densified bounds; the manifest identifies their acquisition.
"""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from affine import Affine
from cugeo.proj import Transformer

from cugeo.pipeline.safe import SafeProduct, SafeProductError
from cugeo.pipeline.sentinel_l2a import CLAY_BANDS

PROFILE = "clay-v1.5-cog-dn-projected-bounds-bilinear-fp32"


def load_manifest(path: str | Path, metadata_path: Path) -> list[dict]:
    """Reject mismatched acquisitions and invalid reference footprints before decoding."""
    try:
        document = json.loads(Path(path).read_text())
        product = SafeProduct.from_dir(metadata_path)
        if document["product_uri"] != product.product_uri:
            raise SafeProductError("Reference manifest product_uri does not match the SAFE product")
        records = document["records"]
        if not records or any(not isinstance(r["cell_id"], str) or not r["cell_id"] for r in records):
            raise SafeProductError("Reference records require nonempty cell IDs")
        if len({r["cell_id"] for r in records}) != len(records):
            raise SafeProductError("Reference cell IDs must be distinct")
        for record in records:
            b = record["bbox"]
            x0, y0, x1, y1 = (float(b[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
            record["bbox"] = dict(zip(("xmin", "ymin", "xmax", "ymax"), (x0, y0, x1, y1), strict=True))
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or not (
                -180 <= x0 < x1 <= 180 and -90 <= y0 < y1 <= 90
            ):
                raise SafeProductError("Reference bbox must be finite WGS84 bounds")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SafeProductError(f"Invalid reference manifest {path}: {exc}") from exc
    return records


def band_radiometry(reader) -> tuple[float, float]:
    """Read quantification and additive DN offset from a native SAFE band reader."""
    tags = reader.tags(1)
    try:
        quantification = float(tags["QUANTIFICATION_VALUE"])
        offset_key = "BOA_ADD_OFFSET" if "BOA_ADD_OFFSET" in tags else "RADIO_ADD_OFFSET"
        offset = float(tags[offset_key])
        if not math.isfinite(quantification) or quantification <= 0 or not math.isfinite(offset):
            raise ValueError("nonfinite radiometry or nonpositive quantification")
        if reader.nodata is None or not math.isfinite(reader.nodata):
            raise SafeProductError("Clay spectral input requires a finite native SAFE nodata value")
    except (KeyError, TypeError, ValueError) as exc:
        raise SafeProductError("Native SAFE band is missing valid radiometry") from exc
    return offset, quantification


def load_radiometry(metadata_path: Path) -> tuple[dict[str, float], float]:
    """Read native SAFE band radiometry, with no inferred defaults or XML replica."""
    from cugeo.raster import open as open_raster

    offsets, quantifications = {}, set()
    with open_raster(metadata_path) as catalog:
        for band in CLAY_BANDS:
            resolution = 10 if band in {"B02", "B03", "B04", "B08"} else 20
            with catalog.open_band(band, resolution_metres=resolution) as reader:
                offset, quantification = band_radiometry(reader)
                offsets[band] = offset
                quantifications.add(quantification)
    if len(quantifications) != 1:
        raise SafeProductError("Native SAFE bands have different quantification values")
    return offsets, quantifications.pop()


def cog_values(pixels, offsets: list[float], quantification: float, *, nodata=None):
    """Apply SAFE offsets and the positive COG floor on the native pixel grid."""
    import cupy as cp

    scaled = (pixels.astype(cp.float32) + cp.asarray(offsets, dtype=cp.float32)[:, None, None]) * (
        10000 / quantification
    )
    missing = cp.asarray([0] * len(offsets) if nodata is None else nodata)[:, None, None]
    return cp.where(pixels != missing, cp.maximum(scaled, 1), 0)


def reference_grids(records: list[dict], crs) -> list[Affine]:
    """Project all densified reference bounds in one cugeo.proj array call."""
    along = np.linspace(0.0, 1.0, 23)
    points = []
    for record in records:
        b = record["bbox"]
        xs = b["xmin"] + along * (b["xmax"] - b["xmin"])
        ys = b["ymin"] + along * (b["ymax"] - b["ymin"])
        points.append(
            (
                np.concatenate((xs, xs, np.full(23, b["xmin"]), np.full(23, b["xmax"]))),
                np.concatenate((np.full(23, b["ymin"]), np.full(23, b["ymax"]), ys, ys)),
            )
        )
    if not points:
        return []
    x, y = np.asarray(points).transpose(1, 0, 2)
    with Transformer.from_crs(4326, str(crs), always_xy=True) as project:
        eastings, northings = project.transform(x.reshape(-1), y.reshape(-1))
    eastings = np.asarray(eastings).reshape(len(records), -1)
    northings = np.asarray(northings).reshape(len(records), -1)
    if not (np.isfinite(eastings).all() and np.isfinite(northings).all()):
        raise SafeProductError("Reference bounds cannot be projected to the native grid")
    return [
        Affine((max(xs) - min(xs)) / 256, 0, min(xs), 0, -(max(ys) - min(ys)) / 256, max(ys))
        for xs, ys in zip(eastings, northings, strict=True)
    ]


def reference_grid(record: dict, crs) -> Affine:
    return reference_grids([record], crs)[0]


def sample_band(pixels, source_transform: Affine, target_transform: Affine, size: int = 256, *, pending=None):
    """Submit native bilinear sampling on the caller's non-default CuPy stream.

    ``pending`` retains native executions through the caller's batch. Without it,
    the call waits for its native work before returning the device output.
    """
    import cupy as cp
    from cugeo.raster.enums import Resampling
    from cugeo.raster.lowlevel import AffineWarp

    mapping = ~source_transform * target_transform
    output = cp.empty((size, size), dtype=cp.float32)
    status = cp.empty((size, size), dtype=cp.uint8)
    with ExitStack() as local_scope:
        scope = local_scope if pending is None else pending
        plan = AffineWarp(
            pixels.shape,
            output.shape,
            "float32",
            mapping,
            resampling=Resampling.bilinear,
            source_nodata=0,
            output_fill=0,
        )
        scope.callback(plan.close)
        prepared = plan.prepare_cuda()
        scope.callback(prepared.close)
        execution = prepared.enqueue(pixels, output, status, stream=cp.cuda.get_current_stream())
        scope.callback(execution.close)
        return output


def sample_groups(ten, twenty, ten_transform, twenty_transform, target, size: int = 256, *, pending=None):
    import cupy as cp

    sources = [(ten, i, ten_transform) for i in (2, 1, 0)]
    sources += [(twenty, i, twenty_transform) for i in (0, 1, 2)]
    sources += [(ten, 3, ten_transform)]
    sources += [(twenty, i, twenty_transform) for i in (3, 4, 5)]
    return cp.stack(
        [sample_band(a[i], transform, target, size, pending=pending) for a, i, transform in sources], axis=-1
    )
