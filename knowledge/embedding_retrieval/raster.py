# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned cuGeo native-grid windows; model-specific normalization stays in recipes/encoders."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import tempfile
from dataclasses import asdict
from pathlib import Path

from .contracts import PreparedInput, Representation, RetrievalError, canonical


class CuGeoWindows:
    """Host TIFF reference route, explicitly selected; no decoder fallback.

    The operator supplies the verified package digest and public cugeo.raster module.
    A recipe declares bands, integer source windows, raw digital-number units and a
    validity mask. Sensor calibration and grid changes require separately qualified
    cuGeo preparers rather than implicit transformations here.
    """

    def __init__(self, raster, *, package_digest, max_bytes=16 * 1024 * 1024):
        if not package_digest or not 1 <= max_bytes <= 64 * 1024 * 1024:
            raise ValueError("pinned package and bounded output required")
        self.raster, self.package_digest, self.max_bytes = raster, package_digest, max_bytes

    def prepare(self, source, content, recipe):
        import numpy as np

        if (
            recipe.package_digest != self.package_digest
            or recipe.output_schema != "raster-chw-f32-v1"
        ):
            raise RetrievalError("INCOMPATIBLE_RECIPE", "raster recipe/package contract differs")
        if recipe.input_schema != "image/tiff" or source.media_type != "image/tiff":
            raise RetrievalError("INCOMPATIBLE_RECIPE", "native host reference requires TIFF input")
        parameters = json.loads(recipe.parameters_json)
        if set(parameters) != {"bands", "windows", "units", "nodata"} or (
            parameters["units"] != "digital_number" or parameters["nodata"] != "mask"
        ):
            raise ValueError(
                "raster recipe must declare windows, bands, raw units and nodata masking"
            )
        bands, windows = parameters["bands"], parameters["windows"]
        if (
            not isinstance(bands, list)
            or not 1 <= len(bands) <= 64
            or any(type(b) is not int or b < 1 for b in bands)
            or len(set(bands)) != len(bands)
        ):
            raise ValueError("invalid raster band selection")
        if not isinstance(windows, list) or not 1 <= len(windows) <= 256:
            raise ValueError("raster windows must be bounded")
        size = 0
        for window in windows:
            if (
                not isinstance(window, list)
                or len(window) != 4
                or any(type(v) is not int for v in window)
                or min(window[:2]) < 0
                or min(window[2:]) < 1
            ):
                raise ValueError("invalid integer raster window")
            size += len(bands) * window[2] * window[3] * 5
        if size > self.max_bytes:
            raise RetrievalError("BUDGET_EXHAUSTED", "raster tensors exceed preparation budget")
        with tempfile.TemporaryDirectory(prefix="geonemo-raster-") as directory:
            path = Path(directory) / "source.tif"
            path.write_bytes(content)
            with self.raster.open(path) as dataset:
                transform, crs = dataset.transform, dataset.crs
                if transform is None or crs is None:
                    raise RetrievalError("INCOMPATIBLE_RECIPE", "source grid and CRS are required")
                if max(bands) > dataset.count:
                    raise ValueError("raster band is outside the source")
                for x, y, width, height in windows:
                    if x + width > dataset.width or y + height > dataset.height:
                        raise ValueError("raster window is outside the source")
                    values, receipt = dataset.read(
                        # The scalar public API returns H,W, including native
                        # single-band TIFFs. Add the explicit CHW axis below.
                        indexes=bands[0] if len(bands) == 1 else bands,
                        window=self.raster.Window(x, y, width, height),
                        layout="bsq",
                        overview_policy="base",
                        return_receipt=True,
                        memory_budget_bytes=self.max_bytes,
                        max_workers=1,
                    )
                    if receipt.fallback or receipt.output_residency != "host":
                        raise RetrievalError("UNQUALIFIED_PREPARATION", "cuGeo route differs")
                    values = np.asarray(values)
                    if len(bands) == 1:
                        if values.shape != (height, width):
                            raise ValueError("cuGeo returned incompatible scalar band shape")
                        values = values[None, :, :]
                    if (
                        values.shape != (len(bands), height, width)
                        or values.dtype.kind not in "uif"
                    ):
                        raise ValueError("cuGeo returned incompatible tensor shape or dtype")
                    valid = np.isfinite(values)
                    if dataset.nodata is not None:
                        valid &= values != dataset.nodata
                    converted = values.astype("<f4")
                    if not np.isfinite(converted[valid]).all():
                        raise ValueError("valid raster values overflow float32")
                    converted[~valid] = 0
                    grid = [
                        transform.a,
                        transform.b,
                        transform.c + transform.a * x + transform.b * y,
                        transform.d,
                        transform.e,
                        transform.f + transform.d * x + transform.e * y,
                    ]
                    if not all(math.isfinite(v) for v in grid):
                        raise ValueError("invalid raster grid")
                    locator = {
                        "window": [x, y, width, height],
                        "bands": bands,
                        "transform": grid,
                        "crs": str(crs),
                        "units": "digital_number",
                    }
                    header = canonical(
                        {
                            "shape": [len(bands), height, width],
                            "dtype": "<f4",
                            "layout": "CHW",
                            "mask_dtype": "uint8",
                        }
                    ).encode()
                    payload = (
                        struct.pack("<I", len(header))
                        + header
                        + converted.tobytes(order="C")
                        + valid.astype("uint8").tobytes(order="C")
                    )
                    size += 4 + len(header)
                    if size > self.max_bytes:
                        raise RetrievalError(
                            "BUDGET_EXHAUSTED", "raster tensor headers exceed budget"
                        )
                    yield PreparedInput(
                        Representation(
                            source,
                            recipe.id,
                            canonical(locator),
                            hashlib.sha256(payload).hexdigest(),
                            recipe.output_schema,
                        ),
                        payload,
                        canonical(
                            {"package_digest": self.package_digest, "cugeo": asdict(receipt)}
                        ),
                    )
