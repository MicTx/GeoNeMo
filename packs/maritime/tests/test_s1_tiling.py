# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.transform import from_origin

from geonemo.packs.maritime.vessel_detection.runtime_s1_tiling import (
    normalized_image,
    tiled_inference,
)


def test_disk_staging_preserves_vh_vv_sigmoid_and_zero_padding(tmp_path):
    paths = []
    for pol, db in (("vh", -25), ("vv", -10)):
        path = tmp_path / (pol + ".tif")
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=7,
            height=5,
            count=1,
            dtype="float32",
            nodata=-32768,
            crs="EPSG:4326",
            transform=from_origin(4, 52, 0.001, 0.001),
        ) as src:
            data = np.full((5, 7), db, dtype="float32")
            data[0, 0] = -32768
            src.write(data, 1)
        paths.append(path)
    with rasterio.open(paths[0]) as vh, rasterio.open(paths[1]) as vv:
        image = normalized_image(vh, vv, tmp_path / "image.f32", tile_size=4)
    assert isinstance(image, np.memmap)
    assert image.shape == (8, 8, 2)
    for channel, db in enumerate((-25, -10)):
        expected = np.float32(1 / (1 + np.exp(np.float32(-(db + 20) * 0.18))))
        assert np.all(image[1:5, :7, channel] == expected)
    assert image[0, 0, 0] > 0 and image[0, 0, 0] < 1e-5
    assert not image[5:, :, :].any() and not image[:, 7:, :].any()


def test_adapter_skips_copy_without_mutating_upstream_module_globals():
    # Exercise an actual Python function with a private global namespace.
    namespace = {
        "A": SimpleNamespace(PadIfNeeded=lambda **kw: (_ for _ in ()).throw(AssertionError("copy")))
    }
    exec(
        "def inference(model,image,**kw):\n"
        " return A.PadIfNeeded(pad_width_divisor=4,pad_height_divisor=4,"
        'position="top_left",value=0)(image=image)["image"]',
        namespace,
    )
    original = namespace["inference"]
    inference = SimpleNamespace(
        multilabel_centernet_tiled_inference=SimpleNamespace(__wrapped__=original)
    )
    image = np.zeros((8, 8, 2), dtype="float32")
    result = tiled_inference(SimpleNamespace(no_grad=nullcontext), inference, None, image)
    assert result is image
    assert original.__globals__["A"] is namespace["A"]
