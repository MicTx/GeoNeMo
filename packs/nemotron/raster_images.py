# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit native TIFF display windows for the existing Nemotron image encoder."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import struct
from pathlib import Path

from geonemo.knowledge.embedding_retrieval.contracts import (
    PreparedInput,
    Recipe,
    Representation,
    RetrievalError,
    canonical,
)
from geonemo.knowledge.embedding_retrieval.raster import CuGeoWindows

from .retrieval import NEMOTRON_SCHEMA, NemotronInputs


def package_digest(raster):
    """Match the installed-code receipt produced by qualify-retrieval-cugeo.py."""
    root = Path(raster.__file__).parent
    digest = hashlib.sha256()
    for path in sorted([*root.rglob("*.py"), root / "libcugeo_raster.so"]):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return "cugeo-raster@sha256:" + digest.hexdigest()


def raster_image_recipe(package, bands, windows, ranges):
    """Bind every display choice; no guessed scaling, sensor calibration or resampling."""
    if not re.fullmatch(r"cugeo-raster@sha256:[0-9a-f]{64}", package):
        raise ValueError("raster images require the installed cuGeo package digest")
    if (
        not isinstance(bands, list)
        or len(bands) not in {1, 3}
        or any(type(b) is not int or not 1 <= b <= 64 for b in bands)
        or len(set(bands)) != len(bands)
    ):
        raise ValueError("raster images require one or three ordered, distinct bands")
    if not isinstance(windows, list) or not 1 <= len(windows) <= 256:
        raise ValueError("raster image windows must be bounded")
    for window in windows:
        if (
            not isinstance(window, list)
            or len(window) != 4
            or any(type(v) is not int for v in window)
            or min(window[:2]) < 0
            or min(window[2:]) < 1
            or window[2] * window[3] > 16777216
        ):
            raise ValueError("invalid native raster image window")
    if not isinstance(ranges, list) or len(ranges) != len(bands):
        raise ValueError("each raster image band requires an explicit display range")
    for limits in ranges:
        if (
            not isinstance(limits, list)
            or len(limits) != 2
            or any(type(v) not in {int, float} or not math.isfinite(v) for v in limits)
            or not limits[0] < limits[1]
            or not math.isfinite(limits[1] - limits[0])
        ):
            raise ValueError("raster image display ranges must be finite and increasing")
    return Recipe(
        "cugeo-nemotron-images",
        package,
        "image/tiff",
        NEMOTRON_SCHEMA,
        canonical(
            {
                "bands": bands,
                "windows": windows,
                "ranges": ranges,
                "renderer": "linear-rgb-v1",
                "units": "digital_number",
                "nodata": "black",
            }
        ),
        media_types=("image/tiff", "text/plain", "text/markdown"),
    )


class CuGeoNemotronImages:
    """Use host cuGeo pixels and a declared display mapping, then normal encoding.

    A one-band window is repeated across RGB. Otherwise bands map to RGB in order.
    Valid samples are clipped to their declared range and rounded to nearest-even
    uint8; a pixel with any invalid channel is black. The native grid is preserved.
    This is a display recipe, not calibrated SAR or reflectance preprocessing.
    """

    def __init__(self, raster, *, expected_digest, max_bytes=16 * 1024 * 1024):
        if package_digest(raster) != expected_digest:
            raise ValueError("installed cuGeo package differs from configured digest")
        self.native = CuGeoWindows(raster, package_digest=expected_digest, max_bytes=max_bytes)
        self.max_bytes = max_bytes

    def prepare(self, source, content, recipe):
        import numpy as np
        from PIL import Image

        parameters = json.loads(recipe.parameters_json)
        expected = raster_image_recipe(
            recipe.package_digest,
            parameters.get("bands"),
            parameters.get("windows"),
            parameters.get("ranges"),
        )
        if recipe != expected or recipe.package_digest != self.native.package_digest:
            raise RetrievalError("INCOMPATIBLE_RECIPE", "raster image preparation differs")
        if source.media_type in {"text/plain", "text/markdown"}:
            yield from NemotronInputs().prepare(source, content, recipe)
            return
        if source.authority == "query":
            raise RetrievalError("INCOMPATIBLE_QUERY", "Nemotron images require document role")
        native_recipe = Recipe(
            "cugeo-windows",
            recipe.package_digest,
            "image/tiff",
            "raster-chw-f32-v1",
            canonical(
                {key: parameters[key] for key in ("bands", "windows", "units")} | {"nodata": "mask"}
            ),
        )
        total = 0
        for item in self.native.prepare(source, content, native_recipe):
            size = struct.unpack("<I", item.value[:4])[0]
            shape = json.loads(item.value[4 : 4 + size])["shape"]
            count = math.prod(shape)
            pixels = np.frombuffer(item.value, dtype="<f4", offset=4 + size, count=count)
            pixels = pixels.reshape(shape).astype("float64")
            mask = np.frombuffer(item.value, dtype="uint8", offset=4 + size + count * 4)
            mask = mask.reshape(shape).all(axis=0)
            for channel, (low, high) in zip(pixels, parameters["ranges"], strict=True):
                channel[:] = np.rint(np.clip((channel - low) / (high - low), 0, 1) * 255)
            rgb = np.repeat(pixels, 3, axis=0) if len(pixels) == 1 else pixels
            rgb[:, ~mask] = 0
            output = io.BytesIO()
            Image.fromarray(rgb.astype("uint8").transpose(1, 2, 0)).save(output, format="PNG")
            encoded = output.getvalue()
            if len(encoded) > 8 * 1024 * 1024:
                raise RetrievalError("BUDGET_EXHAUSTED", "raster image exceeds model budget")
            value = b"data:image/png;base64," + base64.b64encode(encoded)
            total += len(value)
            if total > self.max_bytes:
                raise RetrievalError("BUDGET_EXHAUSTED", "raster images exceed preparation budget")
            locator = json.loads(item.representation.locator_json) | {
                "modality": "image",
                "width": shape[2],
                "height": shape[1],
                "ranges": parameters["ranges"],
                "renderer": parameters["renderer"],
                "nodata": "black",
            }
            yield PreparedInput(
                Representation(
                    source,
                    recipe.id,
                    canonical(locator),
                    hashlib.sha256(value).hexdigest(),
                    recipe.output_schema,
                ),
                value,
                canonical(json.loads(item.execution_json) | {"renderer": parameters["renderer"]}),
            )
