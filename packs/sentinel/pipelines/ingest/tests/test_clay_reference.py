# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
from affine import Affine
from safe_fixture import make_safe, require_gpu_raster

from cugeo.pipeline.clay_reference import cog_values, load_manifest, sample_band
from cugeo.pipeline.safe import SafeProduct, SafeProductError


def bilinear_edge_cases():
    path = Path(__file__).parent / "data/bilinear_edges.json"
    manifest = json.loads(path.read_text())
    assert manifest["gdal_release"] == "3.8.4"
    assert manifest["cases"]
    return manifest["cases"]


def test_reference_manifest_validates_acquisition_and_records(tmp_path):
    product = SafeProduct.from_dir(make_safe(tmp_path))
    manifest = tmp_path / "manifest.json"
    record = {"cell_id": "one", "bbox": {"xmin": -71, "ymin": 41, "xmax": -70.97, "ymax": 41.02}}
    manifest.write_text(json.dumps({"product_uri": "other.SAFE", "records": [record]}))
    with pytest.raises(SafeProductError):
        load_manifest(manifest, product.metadata_path)
    manifest.write_text(json.dumps({"product_uri": product.product_uri, "records": [record]}))
    assert load_manifest(manifest, product.metadata_path) == [record]
    manifest.write_text(json.dumps({"product_uri": product.product_uri, "records": [record, record]}))
    with pytest.raises(SafeProductError):
        load_manifest(manifest, product.metadata_path)


@pytest.mark.parametrize(
    "records",
    [
        [],
        [{"cell_id": "", "bbox": {}}],
        [{"cell_id": "one", "bbox": {"xmin": 0, "ymin": 0, "xmax": float("nan"), "ymax": 1}}],
    ],
)
def test_reference_manifest_fails_closed_on_invalid_records(tmp_path, records):
    product = SafeProduct.from_dir(make_safe(tmp_path))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"product_uri": product.product_uri, "records": records}))
    with pytest.raises(SafeProductError):
        load_manifest(manifest, product.metadata_path)


@pytest.fixture
def cuda_stream():
    cp = require_gpu_raster()
    with cp.cuda.Stream(non_blocking=True):
        yield


@pytest.mark.usefixtures("cuda_stream")
def test_native_radiometry_is_applied_before_bilinear_interpolation():
    cp = require_gpu_raster()
    raw = cp.array([[[0, 500, 1500], [2000, 500, 1500]]], dtype=cp.uint16)
    native = cog_values(raw, [-1000], 10000)
    np.testing.assert_array_equal(native.get(), [[[0, 1, 500], [1000, 1, 500]]])
    # Sample midway between native columns 1 and 2, with a valid row footprint.
    target = Affine(0.001, 0, 1.9995, 0, -0.001, -1.4995)
    sampled = sample_band(native[0], Affine(1, 0, 0, 0, -1, 0), target)
    assert float(sampled[0, 0].get()) == pytest.approx(250.5)
    # Clipping after interpolation would have produced 0/1, losing this signal.
    nodata_target = Affine(0.001, 0, 0.9995, 0, -0.001, -0.4995)
    invalid = sample_band(native[0], Affine(1, 0, 0, 0, -1, 0), nodata_target)
    assert float(invalid[0, 0].get()) == 0


@pytest.mark.usefixtures("cuda_stream")
@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
@pytest.mark.parametrize(
    "mapping",
    [Affine.translation(12.25, 8.75) * Affine.scale(0.9), Affine(0.75, 0.125, 12.25, -0.125, 0.75, 40.75)],
    ids=["scaled", "sheared"],
)
def test_bilinear_sampling_preserves_an_affine_plane(deferred, mapping):
    cp = require_gpu_raster()
    rows, cols = np.indices((300, 300), dtype=np.float32)
    source = 1 + 2 * rows + 3 * cols
    transform = Affine(20, 0, 500000, 0, -20, 4600000)
    target = transform * mapping
    target_rows, target_cols = np.indices((256, 256), dtype=np.float64)
    cols, rows = mapping * (target_cols + 0.5, target_rows + 0.5)
    expected = 1 + 2 * (rows - 0.5) + 3 * (cols - 0.5)
    with ExitStack() as pending:
        actual = sample_band(cp.asarray(source), transform, target, pending=pending if deferred else None)
    np.testing.assert_allclose(actual.get(), expected, atol=0.001, rtol=0)


@pytest.mark.usefixtures("cuda_stream")
@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
@pytest.mark.parametrize("case", bilinear_edge_cases(), ids=lambda case: case["name"])
def test_sampling_matches_gdal_physical_image_boundaries(case, deferred):
    """Merge tier: use raster's generated GDAL 3.8.4 values, including degenerate axes."""
    cp = require_gpu_raster()
    source = np.array(case["source"], dtype=np.float32).reshape(case["source_shape"])
    height, width = case["destination_shape"]
    expected = np.where(case["validity"], case["values"], 0).reshape(height, width)
    c, a, b, f, d, e = case["transform"]
    transform = Affine(20, 0, 500000, 0, -20, 4600000)
    target = transform * Affine(a, b, c, d, e, f)
    with ExitStack() as pending:
        actual = sample_band(
            cp.asarray(source), transform, target, max(height, width), pending=pending if deferred else None
        )
    # GDAL and native interpolation round float32 output; allow 1e-4 DN.
    np.testing.assert_allclose(actual.get()[:height, :width], expected, atol=1e-4, rtol=0)


@pytest.mark.usefixtures("cuda_stream")
@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
def test_sampling_keeps_strict_nodata_at_physical_edges(deferred):
    """Merge tier: nodata invalidates every positive-weight contributor, without renormalizing."""
    cp = require_gpu_raster()
    case = next(case for case in bilinear_edge_cases() if case["name"] == "upsample_2x2")
    source = np.array(case["source"], dtype=np.float32).reshape(case["source_shape"])
    source[0, 0] = 0
    expected = np.array(case["values"], dtype=np.float32).reshape(case["destination_shape"])
    # This source center contributes only where both mapped corner coordinates are below 1.5.
    rows, cols = np.indices(expected.shape)
    contributes = ((cols + 0.5) * 0.5 < 1.5) & ((rows + 0.5) * 0.5 < 1.5)
    expected[contributes] = 0
    with ExitStack() as pending:
        actual = sample_band(
            cp.asarray(source), Affine.identity(), Affine.scale(0.5), 4, pending=pending if deferred else None
        )
    np.testing.assert_array_equal(actual.get(), expected)


def test_reference_mode_requires_supported_encoder_and_chip_size():
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    with pytest.raises(ValueError, match="PyTorch"):
        SentinelCudaIoActor(reference_manifest="reference.json", clay_impl="tensorrt")
    with pytest.raises(ValueError, match="256px"):
        SentinelCudaIoActor(reference_manifest="reference.json", chip_size=384)


@pytest.mark.parametrize("precision", ["fp16-patch32", "bf16"])
def test_reference_mode_rejects_mixed_precision(precision):
    from cugeo.pipeline.clay_embed import ClayEncoder
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    with pytest.raises(ValueError):
        SentinelCudaIoActor(reference_manifest="reference.json", clay_precision=precision)
    with pytest.raises(ValueError):
        SentinelCudaIoActor(
            reference_manifest="reference.json", encoder=ClayEncoder(device="cuda", precision=precision)
        )


def test_reference_mode_selects_fp32():
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    actor = SentinelCudaIoActor(reference_manifest="reference.json")
    assert actor.encoder.precision == "fp32"


@pytest.mark.parametrize("device,impl", [("cpu", "pytorch"), ("cuda", "tensorrt")])
def test_selective_fp16_requires_cuda_pytorch(device, impl):
    from cugeo.pipeline.clay_embed import ClayEncoder

    with pytest.raises(ValueError):
        ClayEncoder(device=device, impl=impl, precision="fp16-patch32")


def test_fp32_rejects_engines_with_fixed_precision():
    from cugeo.pipeline.clay_embed import ClayEncoder

    with pytest.raises(ValueError, match="PyTorch"):
        ClayEncoder(impl="tensorrt", precision="fp32")


def test_reference_payload_preserves_identity_and_recipe(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    from cugeo.pipeline import sentinel_pipeline as pipeline
    from cugeo.pipeline.clay_reference import PROFILE

    class Encoder:
        precision = "fp32"
        impl = "pytorch"

        def prepare_cuda_batch(self, *args, **kwargs):
            return {}

        def encode_cuda_batch(self, cube):
            return torch.ones((1, 1024))

    class Store:
        def append_vectors(self, vectors, rows):
            self.rows = rows
            return {"written": len(rows)}

    store = Store()
    actor = pipeline.SentinelCudaIoActor(encoder=Encoder(), store=store, reference_manifest="reference.json")
    record = {"cell_id": "one", "bbox": {"xmin": -71, "ymin": 41, "xmax": -70.97, "ymax": 41.02}}
    product = SafeProduct.from_dir(make_safe(tmp_path))
    actor._embed_batch(
        [object()],
        [(0, 1, 0, 1)],
        [(0, 1, 0, 1)],
        [10],
        [(1, 2, 41.01, -70.985)],
        metadata_path=product.metadata_path,
        sensing_time="2024-06-25T15:00:00Z",
        page_start=0,
        reference_records=[record],
    )
    row = store.rows[0]
    content = json.loads(row["metadata_json"])
    assert row["cell_id"] == "one"
    assert row["preprocessing"] == PROFILE
    assert row["precision"] == "fp32"
    assert content["bbox"] == record["bbox"]
    assert content["vector_normalization"] == "l2"
    assert "chip_stride" not in content


@pytest.mark.parametrize("crs", ["EPSG:32619", "EPSG:32756"])
def test_reference_grid_matches_proj_densified_bounds(crs):
    """Use PROJ's own bounds transform as the independent projection oracle."""
    from pyproj import Transformer as ReferenceTransformer

    from cugeo.pipeline.clay_reference import reference_grid

    bbox = (
        {"xmin": -71.0, "ymin": 41.0, "xmax": -70.97, "ymax": 41.02}
        if crs == "EPSG:32619"
        else {"xmin": 151.0, "ymin": -34.0, "xmax": 151.03, "ymax": -33.98}
    )
    expected = ReferenceTransformer.from_crs(4326, crs, always_xy=True).transform_bounds(
        bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"], densify_pts=21
    )
    try:
        actual = reference_grid({"bbox": bbox}, crs)
    except ImportError as exc:
        pytest.skip(f"native cugeo-proj is unavailable: {exc}")
    left, bottom, right, top = expected
    # Same PROJ operation and double-precision coordinates; allow 1e-8 metres.
    np.testing.assert_allclose(
        (actual.c, actual.f + 256 * actual.e, actual.c + 256 * actual.a, actual.f),
        (left, bottom, right, top),
        atol=1e-8,
        rtol=0,
    )


@pytest.mark.usefixtures("cuda_stream")
def test_cog_values_preserves_native_nodata_per_band():
    cp = require_gpu_raster()
    raw = cp.array([[[17, 1500]], [[2000, 23]]], dtype=cp.uint16)
    actual = cog_values(raw, [-1000, -1200], 20000, nodata=[17, 23]).get()
    np.testing.assert_array_equal(actual, [[[0, 250]], [[400, 0]]])


def test_native_gpu_admission_uses_reported_cuda_capability(monkeypatch):
    import sys
    from types import SimpleNamespace

    from cugeo.raster import diagnostics

    module = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda: 1)))
    monkeypatch.setitem(sys.modules, "cupy", module)
    monkeypatch.setattr(diagnostics, "capabilities", lambda: {"cuda": True, "host_core": "rust"})
    try:
        admitted = require_gpu_raster()
    except pytest.skip.Exception as exc:
        pytest.fail(f"CUDA-capable raster report was rejected: {exc}")
    assert admitted is module
    monkeypatch.setattr(diagnostics, "capabilities", lambda: {"cuda": False})
    with pytest.raises(pytest.skip.Exception):
        require_gpu_raster()


@pytest.mark.parametrize("outcome", ["success", "unavailable", "corrupt"])
def test_jpeg2000_admission_probes_decoder_and_preserves_failures(monkeypatch, outcome):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    import safe_fixture

    from cugeo import raster

    output = SimpleNamespace(__cuda_array_interface__={})

    def allocate(shape, dtype):
        assert shape == (1, 16, 16)
        assert dtype == np.uint16
        return output
    module = SimpleNamespace(
        uint16=np.uint16, empty=allocate,
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(getDeviceCount=lambda: 1), Stream=lambda **kw: nullcontext(object()),
        ),
    )
    monkeypatch.setitem(sys.modules, "cupy", module)
    monkeypatch.setattr(raster.diagnostics, "capabilities", lambda: {"cuda": True})
    monkeypatch.setattr(safe_fixture, "write_jp2", lambda *args: None)
    calls = []

    def decode(*, out, **kwargs):
        calls.append("decode")
        assert out is output
        assert kwargs["backend"] == "nvjpeg2k"
        assert kwargs["stream"] is not None
        if outcome == "unavailable":
            error = raster.UnsupportedError("missing codec")
            error.code = 2
            raise error
        if outcome == "corrupt":
            raise RuntimeError("decode corruption")
        return output

    reader = SimpleNamespace(read=decode)
    monkeypatch.setattr(raster, "open", lambda path: nullcontext(reader))
    if outcome == "success":
        try:
            assert require_gpu_raster(jpeg2000=True) is module
        except pytest.skip.Exception as exc:
            pytest.fail(f"Compatible native JPEG2000 reader was rejected: {exc}")
    else:
        expected = pytest.skip.Exception if outcome == "unavailable" else RuntimeError
        try:
            with pytest.raises(expected):
                require_gpu_raster(jpeg2000=True)
        except pytest.skip.Exception as exc:
            pytest.fail(f"Unexpected codec prerequisite skip: {exc}")
    assert calls
