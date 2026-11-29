# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier SAFE identity and native catalog contracts using local inputs."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from safe_fixture import make_safe, require_native_raster

from cugeo.pipeline.safe import SafeProduct, SafeProductError


@pytest.mark.parametrize("level", ["L1C", "L2A"])
def test_identity_and_tci_selection(tmp_path, level):
    root = make_safe(tmp_path, level=level)
    product = SafeProduct.from_dir(root)
    assert product.product_type == f"S2MSI{level[1:]}"
    assert product.spacecraft == "Sentinel-2A"
    assert product.tile_id == "S2A_T19TCG_G"
    assert product.mgrs_tile == "T19TCG"
    assert product.sensing_time == "2026-09-12T15:41:43.139454Z"
    assert product.cloud_cover_pct == 4.5
    assert product.tci_path.is_file()
    assert SafeProduct.from_dir(product.metadata_path) == product


def test_discriminator_preserves_processing_time_and_granule_identity(tmp_path):
    from dataclasses import replace

    product = SafeProduct.from_dir(make_safe(tmp_path))
    copies = [
        replace(product, root=tmp_path / "elsewhere"),
        replace(product, processing_baseline="05.13"),
        replace(product, generation_time="2026-09-12T19:00:00Z"),
        replace(product, sensing_time="2026-09-12T16:00:00Z"),
        replace(product, tile_id="S2A_T19TCG_OTHER"),
        replace(product, granule_dir=product.granule_dir.with_name("OTHER")),
        replace(product, product_uri="OTHER.SAFE"),
    ]
    assert copies[0].discriminator == product.discriminator
    assert len({product.discriminator, *(p.discriminator for p in copies[1:])}) == 1 + len(copies[1:])


@pytest.mark.parametrize("target", ["product", "granule"])
def test_truncated_metadata_fails_with_typed_error(tmp_path, target):
    root = make_safe(tmp_path)
    metadata = root / "MTD_MSIL2A.xml" if target == "product" else root / "GRANULE/G/MTD_TL.xml"
    metadata.write_text("<root>")
    with pytest.raises(SafeProductError) as caught:
        SafeProduct.from_dir(root)
    assert caught.value.code == "invalid_product"


@pytest.mark.parametrize(
    "before,after",
    [
        ("4.5", "NaN"),
        ("4.5", "not-a-number"),
        ("4.5", "101"),
        ("2026-09-12T15:41:43.139454Z", ""),
        ("2026-09-12T15:41:43.139454Z", "invalid"),
        ("<SENSING_TIME>2026-09-12T15:41:43.139454Z</SENSING_TIME>", ""),
    ],
)
def test_invalid_cloud_or_sensing_time_fails_closed(tmp_path, before, after):
    root = make_safe(tmp_path)
    metadata = root / "GRANULE/G/MTD_TL.xml"
    metadata.write_text(metadata.read_text().replace(before, after))
    with pytest.raises(SafeProductError) as caught:
        SafeProduct.from_dir(root)
    assert caught.value.code == "invalid_product"


def test_missing_product_raises(tmp_path):
    with pytest.raises(SafeProductError):
        SafeProduct.from_dir(tmp_path)


@pytest.mark.parametrize("level", ["L1C", "L2A"])
def test_catalog_metadata_matches_fixture_grid(tmp_path, level):
    require_native_raster()
    product = SafeProduct.from_dir(make_safe(tmp_path, level=level, pixels=True))
    with product.open_catalog() as catalog:
        assert str(catalog.crs) == "EPSG:32619"
        assert {(b.name, b.resolution_metres) for b in catalog.bands} >= {("B02", 10), ("B05", 20), ("B01", 60)}
        for name, resolution in (("B02", 10), ("B05", 20), ("B01", 60)):
            with catalog.open_band(name, resolution_metres=resolution) as reader:
                assert reader.width == 120 // resolution
                assert reader.height == 120 // resolution
                assert str(reader.crs) == "EPSG:32619"
                actual = reader.transform
                assert (actual.a, actual.b, actual.c, actual.d, actual.e, actual.f) == (
                    resolution, 0, 300000, 0, -resolution, 4700040,
                )
                index = {"B02": 1, "B05": 4, "B01": 0}[name]
                assert reader.scales == (0.0001,)
                assert reader.offsets == ((-1000 - index) / 10000,)
                assert reader.nodata == 0


@pytest.mark.parametrize("rgb", [False, True])
def test_pixel_fixture_preserves_native_writer_inputs_and_failure(tmp_path, monkeypatch, rgb):
    import numpy as np
    from safe_fixture import tci_pixels, write_jp2

    from cugeo import raster

    monkeypatch.setattr(raster.diagnostics, "capabilities", lambda: {"cuda": True})
    pixels = tci_pixels() if rgb else np.full((6, 6), 1900, dtype=np.uint16)
    written = []

    class NativeWriteBoundary(Exception):
        pass

    @contextmanager
    def open_writer(path, mode, *, profile):
        assert mode == "w"

        def write(source):
            written.append((path, source.copy(), profile))
            raise NativeWriteBoundary

        yield SimpleNamespace(write=write)

    monkeypatch.setattr(raster, "open", open_writer)
    destination = tmp_path / "band.jp2"
    try:
        with pytest.raises(NativeWriteBoundary):
            write_jp2(destination, pixels, 20)
    except pytest.skip.Exception as exc:
        pytest.fail(f"Native fixture validation was skipped: {exc}")
    path, actual, profile = written[0]
    assert path == destination
    np.testing.assert_array_equal(actual, np.moveaxis(pixels, -1, 0) if rgb else pixels[None, ...])
    assert profile.driver == "nvJPEG2000"
    assert profile.compression == "auto"  # The native JP2 writer selects lossless compression.
    assert (profile.width, profile.height, profile.count) == (*pixels.shape[:2][::-1], 3 if rgb else 1)
    assert str(profile.crs) == "EPSG:32619"
    transform = profile.transform
    assert (transform.a, transform.b, transform.c, transform.d, transform.e, transform.f) == (
        20, 0, 300000, 0, -20, 4700040,
    )
