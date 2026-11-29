# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier native-reader admission and fail-closed product errors."""

import sys

import numpy as np
import pandas as pd
import pytest
from safe_fixture import make_safe

from cugeo.pipeline.chipper import ChipSpec
from cugeo.pipeline.rasterize import (
    RasterBackendError,
    Sentinel2RasterOperator,
    _cuda_out,
    iter_raster_chips,
    load_cugeo_raster,
    resolve_raster_backend,
)
from cugeo.pipeline.safe import SafeProduct, SafeProductError


@pytest.mark.parametrize("backend", ["pillow", "external", "gdal"])
def test_external_runtime_reader_is_rejected(backend):
    with pytest.raises(ValueError):
        resolve_raster_backend(backend)
    with pytest.raises(ValueError):
        Sentinel2RasterOperator(backend=backend)


def test_resolve_raster_backend(monkeypatch):
    monkeypatch.delenv("CUGEO_PIPELINE_RASTER_BACKEND", raising=False)
    monkeypatch.setattr("cugeo.pipeline.ingest.load_dotenv", lambda: None)
    assert resolve_raster_backend() == "cugeo_raster"


def test_missing_cugeo_raster_names_native_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "cugeo.raster", None)
    with pytest.raises(RasterBackendError):
        load_cugeo_raster()


def test_jpeg2000_read_requires_cupy(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(RasterBackendError):
        _cuda_out(4, 4, 3, np.uint8)


def test_raster_operator_propagates_corrupt_product(tmp_path):
    root = make_safe(tmp_path)
    (root / "GRANULE/G/MTD_TL.xml").write_text("<root>")
    with pytest.raises(SafeProductError) as caught:
        Sentinel2RasterOperator(ChipSpec()).run(pd.DataFrame([{"path": str(root)}]))
    assert caught.value.code == "invalid_product"


@pytest.mark.parametrize("code", [2, 3, 5, 6, 255])
def test_native_failure_is_not_downgraded_to_a_product_skip(tmp_path, code):
    from cugeo.raster import CugeoRasterError

    product = SafeProduct.from_dir(make_safe(tmp_path))
    failure = CugeoRasterError("injected native boundary failure")
    failure.code = code

    def unavailable(path):
        raise failure

    with pytest.raises(CugeoRasterError) as caught:
        list(iter_raster_chips(product, open_product=unavailable, open_raster=unavailable))
    assert caught.value is failure
