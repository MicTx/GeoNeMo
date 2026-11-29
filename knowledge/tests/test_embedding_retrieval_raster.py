# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raster preparation rejects incompatible science and budgets before native decode."""

import json
import struct
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import Recipe, SourceRevision, canonical
from geonemo.knowledge.embedding_retrieval.raster import CuGeoWindows


@pytest.mark.parametrize(
    "change",
    [
        {"units": "reflectance"},
        {"windows": [[0, 0, 100000, 100000]]},
        {"bands": [1, 1]},
        {"windows": [[-1, 0, 1, 1]]},
        {"nodata": "ignore"},
    ],
)
def test_unqualified_raster_requests_fail_before_decode(change):
    def forbidden(*args):
        pytest.fail("unqualified raster request reached decoder")

    preparer = CuGeoWindows(SimpleNamespace(open=forbidden), package_digest="pinned-package")
    source = SourceRevision("fixture", "raster", "revision", "image/tiff")
    recipe = Recipe(
        "cugeo-windows",
        "pinned-package",
        "image/tiff",
        "raster-chw-f32-v1",
        canonical(
            {"bands": [1], "windows": [[0, 0, 1, 1]], "units": "digital_number", "nodata": "mask"}
            | change
        ),
    )
    with pytest.raises((ValueError, RuntimeError)):
        list(preparer.prepare(source, b"fixture", recipe))
    with pytest.raises(RuntimeError, match="package contract"):
        list(preparer.prepare(source, b"fixture", replace(recipe, package_digest="changed")))


def test_one_band_uses_scalar_native_read_and_retains_explicit_chw_schema():
    import numpy as np
    from affine import Affine

    pixels = np.array([[0, 2], [3, 4]], dtype="uint16")
    calls = []

    @dataclass
    class Receipt:
        fallback: bool
        output_residency: str

    def read(**arguments):
        calls.append(arguments)
        assert type(arguments["indexes"]) is int and arguments["indexes"] == 1
        return pixels, Receipt(False, "host")

    dataset = SimpleNamespace(
        count=1,
        width=2,
        height=2,
        nodata=0,
        transform=Affine(2, 0, 100, 0, -2, 200),
        crs="EPSG:32618",
        read=read,
    )
    raster = SimpleNamespace(open=lambda _: nullcontext(dataset), Window=lambda *value: value)
    source = SourceRevision("fixture", "one-band", "revision", "image/tiff")
    recipe = Recipe(
        "cugeo-windows",
        "pinned-package",
        "image/tiff",
        "raster-chw-f32-v1",
        canonical(
            {"bands": [1], "windows": [[0, 0, 2, 2]], "units": "digital_number", "nodata": "mask"}
        ),
    )
    (item,) = CuGeoWindows(raster, package_digest="pinned-package").prepare(
        source, b"fixture", recipe
    )
    size = struct.unpack("<I", item.value[:4])[0]
    assert json.loads(item.value[4 : 4 + size])["shape"] == [1, 2, 2]
    actual = np.frombuffer(item.value, dtype="<f4", count=4, offset=4 + size).reshape(1, 2, 2)
    np.testing.assert_array_equal(actual, pixels[None])
    assert len(calls) == 1
    dataset.read = lambda **kwargs: (pixels[None], Receipt(False, "host"))
    with pytest.raises(ValueError, match="scalar band shape"):
        list(
            CuGeoWindows(raster, package_digest="pinned-package").prepare(
                source, b"fixture", recipe
            )
        )
