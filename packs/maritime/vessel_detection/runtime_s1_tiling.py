# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded staging for the pinned native-grid CircleNet adapter.

The upstream adapter pads the whole float32 scene with OpenCV. Stage the identical
zero-padded VH/VV tensor on disk instead; keep its tile/merger/decoder implementation.
"""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
from rasterio.windows import Window

from .runtime_contract import RuntimeContractError


def normalized_image(vh, vv, path: Path, *, tile_size=2048):
    if (vh.width, vh.height) != (vv.width, vv.height):
        raise RuntimeContractError("calibrated S1 polarization grids differ")
    padded_height = ((vh.height + tile_size - 1) // tile_size) * tile_size
    padded_width = ((vh.width + tile_size - 1) // tile_size) * tile_size
    # New mmap files are zero-filled, matching top-left constant-zero padding.
    image = np.memmap(path, mode="w+", dtype="float32", shape=(padded_height, padded_width, 2))
    for row in range(0, vh.height, 512):
        count = min(512, vh.height - row)
        window = Window(0, row, vh.width, count)
        for channel, raster in enumerate((vh, vv)):
            values = raster.read(1, window=window, masked=True).astype("float32").filled(-100)
            values += 20
            values *= -0.18
            np.exp(values, out=values)
            values += 1
            np.reciprocal(values, out=values)
            image[row : row + count, : vh.width, channel] = values
    image.flush()
    return image


class _PrePadded:
    class PadIfNeeded:
        class PositionType:
            TOP_LEFT = "top_left"

        def __init__(self, *, pad_width_divisor, pad_height_divisor, position, value, **kwargs):
            if position != "top_left" or value != 0:
                raise RuntimeContractError("S1 padding semantics changed")
            self.width_divisor = pad_width_divisor
            self.height_divisor = pad_height_divisor

        def __call__(self, *, image):
            if image.shape[0] % self.height_divisor or image.shape[1] % self.width_divisor:
                raise RuntimeContractError("S1 staged image was not padded")
            return {"image": image}


def tiled_inference(torch, inference, model, image, **kwargs):
    # Give the reviewed function a private globals dictionary. This avoids a
    # mutable module patch and changes only its redundant full-scene padding.
    original = inference.multilabel_centernet_tiled_inference.__wrapped__
    namespace = {**original.__globals__, "A": _PrePadded}
    adapted = types.FunctionType(
        original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__
    )
    adapted.__kwdefaults__ = original.__kwdefaults__
    with torch.no_grad():
        return adapted(model, image, **kwargs)
