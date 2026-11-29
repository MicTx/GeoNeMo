# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check spectral ordering and normalization against upstream Clay transforms."""

import numpy as np
import pytest
from safe_fixture import make_safe, require_gpu_raster, require_native_proj

from cugeo.pipeline.clay_embed import ClayEncoder
from cugeo.pipeline.clay_reference import sample_groups


@pytest.fixture
def cp():
    module = require_gpu_raster()
    with module.cuda.Stream(non_blocking=True):
        yield module


def test_native_grid_bilinear_sampling_and_clay_order(cp):
    from affine import Affine

    ten = cp.stack([cp.full((4, 4), band, dtype=cp.float32) for band in (4, 3, 2, 8)])
    twenty = cp.stack([cp.array([[0, 4], [8, 12]], cp.float32) + 100 * band for band in (5, 6, 7, 18, 11, 12)])
    transform = Affine(10, 0, 500000, 0, -10, 4600000)
    actual = sample_groups(ten, twenty, transform, transform * Affine.scale(2), transform, size=4).get()
    for output, value in ((0, 2), (1, 3), (2, 4), (6, 8)):
        np.testing.assert_array_equal(actual[:, :, output], np.full((4, 4), value))
    for source, output in enumerate((3, 4, 5, 7, 8, 9)):
        expected = np.array([[0, 1, 3, 4], [2, 3, 5, 6], [6, 7, 9, 10], [8, 9, 11, 12]])
        expected += 100 * (5, 6, 7, 18, 11, 12)[source]
        np.testing.assert_array_equal(actual[:, :, output], expected)


def test_l2a_datacube_matches_published_normalization_without_rgb_scaling(cp):
    import torch
    from torchvision.transforms import v2

    encoder = ClayEncoder(sensor="sentinel-2-l2a", device="cuda", impl="pytorch")
    encoder._encoder = object()  # Test preprocessing without loading the 5GB checkpoint.
    encoder._load_sensor_stats()
    pixels = cp.arange(4 * 4 * 10, dtype=cp.uint16).reshape(4, 4, 10) * 100
    cube = encoder.prepare_cuda_batch([pixels], times=[(0, 1, 0, 1)], latlons=[(0, 1, 0, 1)], gsds=[10])
    means = [1105, 1355, 1552, 1887, 2422, 2630, 2743, 2785, 2388, 1835]
    stds = [1809, 1757, 1888, 1870, 1732, 1697, 1742, 1648, 1470, 1379]
    reference = torch.from_numpy(cp.asnumpy(pixels)).permute(2, 0, 1).float().unsqueeze(0)
    expected = v2.Normalize(mean=means, std=stds)(reference)
    torch.testing.assert_close(cube["pixels"].cpu(), expected)
    torch.testing.assert_close(
        cube["waves"].cpu(), torch.tensor([0.493, 0.56, 0.665, 0.704, 0.74, 0.783, 0.842, 0.865, 1.61, 2.19])
    )
    assert cube["pixels"].device.type == "cuda"


@pytest.mark.parametrize("fail", [False, True])
def test_fused_product_publication_is_atomic_at_loader_boundary(tmp_path, monkeypatch, fail):
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor
    from cugeo.pipeline.vectorstore.cuvs_store import CuvsVDB

    metadata = tmp_path / "MTD_MSIL2A.xml"
    metadata.write_text("<root/>")
    store = CuvsVDB(uri=str(tmp_path / "store"), vector_dim=1024)
    vector = np.ones((1, 1024), dtype=np.float32)
    store.append_vectors(vector, [{"chip_id": "existing"}])
    actor = SentinelCudaIoActor(store=store)

    def loader(received_actor, received_path):
        store.append_vectors(vector, [{"chip_id": "new"}])
        if fail:
            raise RuntimeError("simulated decode failure after the first batch")
        return {"embeddings": 1}

    monkeypatch.setattr("cugeo.pipeline.sentinel_l2a.read_l2a", loader)
    if fail:
        with pytest.raises(RuntimeError, match="simulated decode failure"):
            actor.read(metadata)
    else:
        assert actor.read(metadata)["embeddings"] == 1
    payload, vectors = store.snapshot()
    assert payload["chip_id"].tolist() == (["existing"] if fail else ["existing", "new"])
    assert len(vectors) == len(payload)


@pytest.mark.parametrize(
    "impl,env,expected,precision",
    [
        (None, None, "pytorch", "fp16-patch32"),
        ("pytorch", None, "pytorch", "fp16-patch32"),
        ("tensorrt", None, "tensorrt", "bf16"),
        (None, "tensorrt", "tensorrt", "bf16"),
    ],
)
def test_l2a_honors_requested_encoder_backend(monkeypatch, impl, env, expected, precision):
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    monkeypatch.delenv("CUGEO_PIPELINE_CLAY_IMPL", raising=False)
    if env:
        monkeypatch.setenv("CUGEO_PIPELINE_CLAY_IMPL", env)
    actor = SentinelCudaIoActor(clay_impl=impl)
    assert actor.encoder.sensor == "sentinel-2-l2a"
    assert actor.encoder.impl == expected
    assert actor.encoder.precision == precision


@pytest.mark.parametrize("explicit", [True, False])
def test_l2a_rejects_unknown_encoder_before_loading(monkeypatch, explicit):
    monkeypatch.setenv("CUGEO_PIPELINE_CLAY_IMPL", "unknown")
    with pytest.raises(ValueError, match="Unknown Clay implementation"):
        ClayEncoder(sensor="sentinel-2-l2a", device="cuda", impl="unknown" if explicit else None)


@pytest.mark.parametrize("explicit", [True, False])
def test_l2a_read_rejects_unknown_encoder_before_opening_rasters(tmp_path, monkeypatch, explicit):
    from cugeo.pipeline import sentinel_l2a

    monkeypatch.setenv("CUGEO_PIPELINE_CLAY_IMPL", "unknown")
    monkeypatch.setattr(sentinel_l2a, "_open_spectral_views", lambda *a: pytest.fail("opened rasters"))
    monkeypatch.setattr(ClayEncoder, "load", lambda *a: pytest.fail("loaded model"))
    metadata = tmp_path / "MTD_MSIL2A.xml"
    metadata.write_text("<root/>")
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    with pytest.raises(ValueError, match="Unknown Clay implementation"):
        SentinelCudaIoActor(clay_impl="unknown" if explicit else None)


@pytest.mark.parametrize("max_nodata_fraction", [0, 1 / 16, 0.1])
def test_native_spectral_ingestion_admits_valid_chips_and_preserves_centers(cp, tmp_path, max_nodata_fraction):
    require_gpu_raster(jpeg2000=True)
    import json

    torch = pytest.importorskip("torch", reason="Torch required for injectable encoder output")
    from pyproj import Transformer
    from safe_fixture import write_jp2

    from cugeo.pipeline.safe import SafeProduct
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    require_native_proj()
    product = SafeProduct.from_dir(make_safe(tmp_path, pixels=True))
    blue = product.granule_dir / "IMG_DATA/R10m/T19TCG_20260912T153711_B02_10m.jp2"
    raw = np.full((12, 12), 1600, "uint16")
    raw[:4, :4] = 0
    raw[4, 4] = 0
    write_jp2(blue, raw, 10)
    prepared = []

    class Encoder:
        impl, precision = "pytorch", "fp32"

        def load(self):
            pass

        def prepare_cuda_batch(self, chips, **kwargs):
            prepared.extend(cp.asnumpy(chip) for chip in chips)
            return {"count": len(chips)}

        def encode_cuda_batch(self, cube):
            return torch.ones((cube["count"], 1024))

    from cugeo.pipeline.vectorstore.cuvs_store import CuvsVDB

    store = CuvsVDB(uri=str(tmp_path / "store"), vector_dim=1024)
    actor = SentinelCudaIoActor(
        chip_size=4, clay_batch_size=3, encoder=Encoder(), store=store, max_nodata_fraction=max_nodata_fraction
    )
    result = actor.read(product.metadata_path)
    rows = store.snapshot()[0].to_dict("records")
    expected_origins = [(row, col) for row in (0, 4, 8) for col in (0, 4, 8) if (row, col) != (0, 0)]
    if max_nodata_fraction == 0:
        expected_origins.remove((4, 4))
    assert [(r["chip_row"], r["chip_col"]) for r in rows] == expected_origins
    assert result["chips"] == result["embeddings"] == len(expected_origins)
    oracle = Transformer.from_crs(32619, 4326, always_xy=True)
    expected_bands = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
    expected_values = np.array([1500 + i * 100 - 1000 - i for i in expected_bands])
    for row, pixels in zip(rows, prepared, strict=True):
        expected = np.broadcast_to(expected_values, (4, 4, len(expected_bands))).copy()
        r, c = row["chip_row"], row["chip_col"]
        expected[:, :, 0][raw[r : r + 4, c : c + 4] == 0] = 0
        np.testing.assert_array_equal(pixels, expected)
        lon, lat = oracle.transform(300000 + (row["chip_col"] + 2) * 10, 4700040 - (row["chip_row"] + 2) * 10)
        assert row["center_lon"] == pytest.approx(lon, abs=1e-9)
        assert row["center_lat"] == pytest.approx(lat, abs=1e-9)
        assert row["sensing_time"] == product.sensing_time
        content = json.loads(row["metadata_json"])
        assert content["encoder_impl"] == "pytorch"
        assert json.loads(row["embedding_contract"])["sensor"] == "sentinel-2-l2a"
        assert row["chip_id"].startswith(product.discriminator)


@pytest.mark.parametrize("backend", ["external", "pillow"])
def test_fused_actor_rejects_external_runtime_readers(backend):
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    with pytest.raises(ValueError):
        SentinelCudaIoActor(raster_backend=backend)


def test_fused_reader_rejects_corrupt_metadata_before_cuda_or_model_loading(tmp_path):
    from cugeo.pipeline.safe import SafeProductError
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    root = make_safe(tmp_path)
    (root / "GRANULE/G/MTD_TL.xml").write_text("<root>")
    actor = SentinelCudaIoActor()
    with pytest.raises(SafeProductError) as caught:
        actor.read(root / "MTD_MSIL2A.xml")
    assert caught.value.code == "invalid_product"


def test_bounding_box_keeps_only_chips_centered_inside_it(cp, tmp_path):
    require_gpu_raster(jpeg2000=True)
    torch = pytest.importorskip("torch", reason="Torch required for injectable encoder output")
    from pyproj import Transformer

    from cugeo.pipeline.safe import SafeProduct
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor
    from cugeo.pipeline.vectorstore.cuvs_store import CuvsVDB

    require_native_proj()
    product = SafeProduct.from_dir(make_safe(tmp_path, pixels=True))

    class Encoder:
        impl, precision = "pytorch", "fp32"

        def load(self):
            pass

        def prepare_cuda_batch(self, chips, **kwargs):
            return {"count": len(chips)}

        def encode_cuda_batch(self, cube):
            return torch.ones((cube["count"], 1024))

    # The 12 by 12 fixture gives nine 4-pixel chips. The box spans the centers of the
    # chips at (4, 4) and (4, 8) and no other center.
    to_lonlat = Transformer.from_crs(32619, 4326, always_xy=True)
    west, south = to_lonlat.transform(300000 + 50, 4700040 - 70)
    east, north = to_lonlat.transform(300000 + 110, 4700040 - 50)
    store = CuvsVDB(uri=str(tmp_path / "store"), vector_dim=1024)
    actor = SentinelCudaIoActor(
        chip_size=4, clay_batch_size=3, encoder=Encoder(), store=store, chip_bbox=(west, south, east, north)
    )
    result = actor.read(product.metadata_path)
    rows = store.snapshot()[0].to_dict("records")
    assert [(r["chip_row"], r["chip_col"]) for r in rows] == [(4, 4), (4, 8)]
    assert result["embeddings"] == 2
