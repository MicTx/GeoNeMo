#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline known-pixel qualification for the pinned native cuGeo TIFF preparer.

Run in an environment containing cugeo-raster, NumPy and tifffile, with
PYTHONPATH=.build/server-src (python3 ci/server_packages.py --link .build/server-src).
No GPU, model, service, source dataset or network is used.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    import cugeo.raster
    import numpy as np
    import tifffile

    from geonemo.knowledge.embedding_retrieval.contracts import Recipe, SourceRevision, canonical
    from geonemo.knowledge.embedding_retrieval.raster import CuGeoWindows
    from geonemo.packs.nemotron.raster_images import CuGeoNemotronImages, raster_image_recipe

    package = Path(cugeo.raster.__file__).parent
    digest = hashlib.sha256()
    for path in sorted([*package.rglob("*.py"), package / "libcugeo_raster.so"]):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    package_digest = "cugeo-raster@sha256:" + digest.hexdigest()
    pixels = np.arange(1, 8 * 8 * 3 + 1, dtype="uint16").reshape(8, 8, 3)
    pixels[1, 1, 2] = 0
    with TemporaryDirectory(prefix="geonemo-cugeo-qualification-") as directory:
        path = Path(directory) / "fixture.tif"
        tifffile.imwrite(
            path,
            pixels,
            photometric="rgb",
            compression=None,
            metadata=None,
            extratags=[
                (33550, "d", 3, (2.0, 2.0, 0.0), False),
                (33922, "d", 6, (0, 0, 0, 100, 200, 0), False),
                (
                    34735,
                    "H",
                    16,
                    (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32618),
                    False,
                ),
                (42113, "s", 0, "0", False),
            ],
        )
        content = path.read_bytes()
        single_pixels = np.arange(1, 4097, dtype="uint16").reshape(64, 64)
        single_pixels[5, 7] = 0
        single_path = Path(directory) / "one-band.tif"
        tifffile.imwrite(
            single_path,
            single_pixels,
            photometric="minisblack",
            compression=None,
            metadata=None,
            extratags=[
                (33550, "d", 3, (2.0, 2.0, 0.0), False),
                (33922, "d", 6, (0, 0, 0, 100, 200, 0), False),
                (
                    34735,
                    "H",
                    16,
                    (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32618),
                    False,
                ),
                (42113, "s", 0, "0", False),
            ],
        )
        single_content = single_path.read_bytes()
    source = SourceRevision("fixture", "geotiff", hashlib.sha256(content).hexdigest(), "image/tiff")
    recipe = Recipe(
        "cugeo-windows",
        package_digest,
        "image/tiff",
        "raster-chw-f32-v1",
        canonical(
            {
                "bands": [3, 1],
                "windows": [[1, 1, 3, 2]],
                "units": "digital_number",
                "nodata": "mask",
            }
        ),
    )
    preparer = CuGeoWindows(cugeo.raster, package_digest=package_digest)
    (prepared,) = preparer.prepare(source, content, recipe)
    size = struct.unpack("<I", prepared.value[:4])[0]
    header = json.loads(prepared.value[4 : 4 + size])
    offset = 4 + size
    tensor = np.frombuffer(prepared.value, dtype="<f4", count=12, offset=offset).reshape(2, 2, 3)
    mask = np.frombuffer(prepared.value, dtype="uint8", offset=offset + 48).reshape(2, 2, 3)
    expected = pixels[1:3, 1:4, :][:, :, [2, 0]].transpose(2, 0, 1)
    assert np.array_equal(tensor, expected.astype("float32"))
    assert np.array_equal(mask, expected != 0)
    locator = json.loads(prepared.representation.locator_json)
    assert locator["transform"] == [2, 0, 102, 0, -2, 198]
    assert locator["crs"] == "EPSG:32618"
    assert header["shape"] == [2, 2, 3]
    receipt = json.loads(prepared.execution_json)["cugeo"]
    assert receipt["fallback"] is False and receipt["output_residency"] == "host"
    (repeated,) = preparer.prepare(source, content, recipe)
    assert repeated.representation.id == prepared.representation.id
    image_recipe = raster_image_recipe(package_digest, [3], [[1, 1, 3, 2]], [[1, 192]])
    image_preparer = CuGeoNemotronImages(cugeo.raster, expected_digest=package_digest)
    (image,) = image_preparer.prepare(source, content, image_recipe)
    from PIL import Image

    rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(image.value.split(b",", 1)[1]))))
    values = expected[0].astype("float64")
    expected_gray = np.rint(np.clip((values - 1) / 191, 0, 1) * 255).astype("uint8")
    expected_gray[values == 0] = 0
    assert np.array_equal(rgb, np.stack([expected_gray] * 3, axis=-1))
    assert json.loads(image.representation.locator_json)["transform"] == locator["transform"]
    repeated_image = next(image_preparer.prepare(source, content, image_recipe))
    assert repeated_image.representation == image.representation
    assert repeated_image.value == image.value
    single_source = SourceRevision(
        "fixture", "one-band-geotiff", hashlib.sha256(single_content).hexdigest(), "image/tiff"
    )
    single_recipe = raster_image_recipe(package_digest, [1], [[0, 0, 64, 64]], [[1, 4096]])
    (single_image,) = image_preparer.prepare(single_source, single_content, single_recipe)
    single_rgb = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(single_image.value.split(b",", 1)[1])))
    )
    single_expected = np.rint(
        np.clip((single_pixels.astype("float64") - 1) / 4095, 0, 1) * 255
    ).astype("uint8")
    single_expected[single_pixels == 0] = 0
    assert np.array_equal(single_rgb, np.stack([single_expected] * 3, axis=-1))
    assert json.loads(single_image.representation.locator_json)["transform"] == [
        2,
        0,
        100,
        0,
        -2,
        200,
    ]
    print(
        json.dumps(
            {
                "status": "passed",
                "fixture": "independent known-pixel GeoTIFF",
                "package_digest": package_digest,
                "route": receipt["route"],
                "pixels": "exact",
                "band_order": "passed",
                "nodata_mask": "passed",
                "grid": "passed",
                "repeat_identity": "passed",
                "nemotron_display_pixels_mask_grid": "passed",
                "nemotron_display_repeat_identity": "passed",
                "single_band_native_tiff_display_pixels_mask_grid": "passed",
                "gpu_used": False,
                "model_used": False,
            }
        )
    )


if __name__ == "__main__":
    main()
