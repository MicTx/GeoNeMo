# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native TCI integration against input pixels and independent PROJ coordinates."""

import os

import numpy as np
import pytest
from safe_fixture import make_safe, require_gpu_raster, require_native_proj, tci_pixels

from cugeo.pipeline.chipper import ChipSpec
from cugeo.pipeline.rasterize import iter_raster_chips
from cugeo.pipeline.safe import SafeProduct


@pytest.mark.parametrize("level", ["L1C", "L2A"])
@pytest.mark.parametrize("stretch", [False, True])
@pytest.mark.parametrize("on_device", [False, True])
def test_native_tci_matches_reference_pixels_and_geometry(tmp_path, level, stretch, on_device):
    cp = require_gpu_raster(jpeg2000=True)
    require_native_proj()
    from affine import Affine
    from pyproj import Transformer

    product = SafeProduct.from_dir(make_safe(tmp_path, level=level, pixels=True))
    chips = list(iter_raster_chips(product, ChipSpec(size=4, stretch=stretch), on_device=on_device))
    pixels = tci_pixels()
    oracle = Transformer.from_crs("EPSG:32619", 4326, always_xy=True)
    valid = pixels[~np.all(pixels == 0, axis=-1)]
    low, high = np.percentile(valid, [2, 98], axis=0).astype("float32")
    expected_origins = [(r, c) for r in (0, 4, 8) for c in (0, 4, 8) if (r, c) != (0, 4)]
    assert [(chip.pixel_row, chip.pixel_col) for chip, _, _ in chips] == expected_origins
    for chip, actual, metadata in chips:
        r, c = chip.pixel_row, chip.pixel_col
        expected = pixels[r : r + 4, c : c + 4]
        if stretch:
            expected = np.clip((expected.astype("float32") - low) * 255 / (high - low), 0, 255).astype("uint8")
        if on_device:
            assert isinstance(actual, cp.ndarray)
            actual = cp.asnumpy(actual)
        np.testing.assert_array_equal(actual, expected)
        lon, lat = oracle.transform(*(Affine(10, 0, 300000, 0, -10, 4700040) * (c + 2, r + 2)))
        assert chip.center_lon == pytest.approx(lon, abs=1e-9)
        assert chip.center_lat == pytest.approx(lat, abs=1e-9)
        assert metadata["safe_level"] == level


def test_native_tci_closes_readers_on_limit_and_grid_error(tmp_path):
    from safe_fixture import write_jp2

    from cugeo import raster
    from cugeo.pipeline.rasterize import RasterBackendError

    require_gpu_raster(jpeg2000=True)
    require_native_proj()
    product = SafeProduct.from_dir(make_safe(tmp_path, pixels=True))
    opened = []

    def open_dataset(path):
        reader = raster.open(path)
        opened.append(reader)
        return reader

    chips = list(
        iter_raster_chips(
            product,
            ChipSpec(size=4, limit=1, stretch=False),
            open_product=open_dataset,
            open_raster=open_dataset,
        )
    )
    assert len(chips) == 1
    assert all(reader.closed for reader in opened)
    write_jp2(product.tci_path, np.ones((12, 12, 3), "uint8"), 20)
    with pytest.raises(RasterBackendError):
        list(iter_raster_chips(product, open_product=open_dataset, open_raster=open_dataset))
    assert all(reader.closed for reader in opened)


@pytest.mark.parametrize("on_device", [False, True])
def test_external_tci_window_matches_openjpeg(on_device):
    """On-demand external SAFE check against Pillow's independent OpenJPEG decoder."""
    from PIL import Image, features

    source = os.environ.get("CUGEO_PIPELINE_SAFE_PRODUCT")
    if not source:
        pytest.skip("CUGEO_PIPELINE_SAFE_PRODUCT must name an external SAFE product")
    cp = require_gpu_raster()
    if not features.check_codec("jpg_2000"):
        pytest.skip("Pillow requires OpenJPEG for the independent pixel oracle")
    product = SafeProduct.from_dir(source)
    iterator = iter_raster_chips(product, ChipSpec(size=128, limit=1, stretch=False), on_device=on_device)
    try:
        chip, actual, _ = next(iterator)
    finally:
        iterator.close()
    with Image.open(product.tci_path) as reference:
        expected = np.asarray(reference.crop((
            chip.pixel_col, chip.pixel_row, chip.pixel_col + 128, chip.pixel_row + 128,
        )))
    if on_device:
        assert isinstance(actual, cp.ndarray)
        actual = actual.get()
    np.testing.assert_array_equal(actual, expected)
