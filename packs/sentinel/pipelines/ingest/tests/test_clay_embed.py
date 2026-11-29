# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from cugeo.pipeline.chipper import ChipSpec
from cugeo.pipeline.clay_embed import (
    latlon_encoding,
    local_clay_checkpoint,
    resolve_clay_impl,
    time_encoding,
)
from cugeo.pipeline.pipeline import GeoFusedActor, GeoPipelineConfig, build_geo_graph
from cugeo.pipeline.query import QueryError, _to_geo_hit, search


def test_time_and_latlon_encodings_are_unit_pairs() -> None:
    week_sin, week_cos, hour_sin, hour_cos = time_encoding("2026-09-12T15:37:11.000000Z")
    assert week_sin**2 + week_cos**2 == pytest.approx(1.0)
    assert hour_sin**2 + hour_cos**2 == pytest.approx(1.0)
    lat_s, lat_c, lon_s, lon_c = latlon_encoding(42.19, -71.03)
    assert lat_s**2 + lat_c**2 == pytest.approx(1.0)
    assert lon_s**2 + lon_c**2 == pytest.approx(1.0)


def test_local_clay_checkpoint_is_preferred(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cugeo.pipeline.clay_embed as clay_embed

    weights = tmp_path / "v1.5" / "clay-v1.5.ckpt"
    weights.parent.mkdir()
    weights.write_bytes(b"local")
    monkeypatch.setattr(clay_embed, "LOCAL_CLAY_DIR", tmp_path)
    assert local_clay_checkpoint() == weights
    monkeypatch.setattr(clay_embed, "LOCAL_CLAY_DIR", tmp_path / "missing")
    assert local_clay_checkpoint() is None


def test_clay_checkpoint_is_pinned_by_revision_and_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cugeo.pipeline.clay_embed as clay_embed

    huggingface_hub = pytest.importorskip("huggingface_hub")
    weights = tmp_path / "hub" / "clay-v1.5.ckpt"
    weights.parent.mkdir()
    weights.write_bytes(b"pinned")
    calls = []

    def download(repo_id, filename, *, revision=None, local_files_only=False):
        calls.append((repo_id, filename, revision, local_files_only))
        return str(weights)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(clay_embed, "LOCAL_CLAY_DIR", tmp_path / "missing")
    with pytest.raises(clay_embed.ClayUnavailableError, match="SHA-256"):
        clay_embed._checkpoint_path(clay_embed.CLAY_HF_REPO, clay_embed.CLAY_HF_FILE)
    assert calls == [(clay_embed.CLAY_HF_REPO, clay_embed.CLAY_HF_FILE, clay_embed.CLAY_HF_REVISION, True)]
    assert clay_embed.CLAY_HF_REVISION == "70200ebcccdf67bf2a0cb9984c77ddee26c10ed2"
    assert clay_embed.CLAY_CHECKPOINT_SHA256 == "21432069250b9b3f9a65ffd0071c5ad56b793247285ab0604edf7f531d4798d0"
    monkeypatch.setattr(clay_embed, "CLAY_CHECKPOINT_SHA256", hashlib.sha256(b"pinned").hexdigest())
    assert clay_embed._checkpoint_path(clay_embed.CLAY_HF_REPO, clay_embed.CLAY_HF_FILE) == str(weights)

    local = tmp_path / "v1.5" / "clay-v1.5.ckpt"
    local.parent.mkdir()
    local.write_bytes(b"other")
    monkeypatch.setattr(clay_embed, "LOCAL_CLAY_DIR", tmp_path)
    with pytest.raises(clay_embed.ClayUnavailableError, match="SHA-256"):
        clay_embed._checkpoint_path(clay_embed.CLAY_HF_REPO, clay_embed.CLAY_HF_FILE)


def test_tensorrt_is_a_supported_clay_implementation() -> None:
    assert resolve_clay_impl("tensorrt") == "tensorrt"


def test_nim_backend_keeps_2048d_vectors() -> None:
    config = GeoPipelineConfig(chip=ChipSpec(), embed_backend="nim")
    assert config.resolved_vector_dim == 2048


def test_fused_cuvs_hit_keeps_geo_metadata_without_chip_id() -> None:
    hit = _to_geo_hit(
        1,
        {
            "_score": 0.91,
            "source": {"source_id": "/data/tile.xml", "source_name": "tile.xml"},
            "metadata": {
                "center_lat": 42.1,
                "center_lon": -71.2,
                "chip_row": 256,
                "chip_col": 512,
                "chip_size": 256,
                "gsd": 10.0,
                "view": "10m",
                "sensing_time": "2026-09-12T15:37:11Z",
            },
        },
    )
    assert hit.score == pytest.approx(0.91)
    assert hit.source_name == "tile.xml"
    assert (hit.center_lat, hit.center_lon) == (42.1, -71.2)
    assert (hit.chip_row, hit.chip_col, hit.chip_size) == (256, 512, 256)
    assert hit.sensing_time == "2026-09-12T15:37:11Z"
    assert hit.map_url.endswith("/42.10000/-71.20000")


@pytest.mark.parametrize("failure", [None, "missing", "width", "nonfinite"])
def test_nim_path_hands_the_chip_png_to_nemotron(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure) -> None:
    partial = failure is not None
    page = {
        "path": "product#chip-1",
        "page_number": 1,
        "source_id": "chip-1",
        "text": "",
        "page_image": {"image_b64": "chip-png", "encoding": "png", "orig_shape_hw": (4, 4)},
        "images": [],
        "tables": [],
        "charts": [],
        "infographics": [],
        "metadata": {"content_metadata": {"type": "image"}, "custom_content": {}, "error": None},
    }
    seen: dict[str, object] = {}

    class ChipOperator:
        def __init__(self, spec, *, backend=None) -> None:
            del spec

        def run(self, data):
            del data
            return pd.DataFrame([page, {**page, "source_id": "chip-2"}] if partial else [page])

    class EmbedActor:
        def __init__(self, params) -> None:
            del params

        def run(self, frame):
            seen["image"] = frame.iloc[0]["_image_b64"]
            out = frame.copy()
            out["metadata"] = [{**dict(item), "embedding": [0.25, 0.5]} for item in out["metadata"]]
            if failure == "missing":
                out.at[out.index[-1], "metadata"] = {"error": "HTTP 503"}
            elif failure == "width":
                out.at[out.index[-1], "metadata"] = {"embedding": [0.25]}
            elif failure == "nonfinite":
                out.at[out.index[-1], "metadata"] = {"embedding": [float("nan"), 0.5]}
            return out

    class Store:
        def __init__(self, vdb) -> None:
            del vdb

        def run(self, data):
            return data

    monkeypatch.setattr("cugeo.pipeline.rasterize.Sentinel2RasterOperator", ChipOperator)
    monkeypatch.setattr("nemo_retriever.operators.embed.operators._BatchEmbedActor", EmbedActor)
    monkeypatch.setattr("nemo_retriever.operators.vdb.IngestVdbOperator", Store)
    actor = GeoFusedActor(
        GeoPipelineConfig(
            chip=ChipSpec(limit=1),
            embed_backend="nim",
            api_key="test-key",
            raster_backend="cugeo_raster",
            vector_dim=2,
            db_uri=str(tmp_path / "store"),
            table_name="chips",
            overwrite=False,
        )
    )
    monkeypatch.setattr(
        "cugeo.pipeline.vectorstore.build_vdb",
        lambda *args, **kwargs: pytest.fail("Bad batches must not open the store") if partial else object(),
    )
    if partial:
        with pytest.raises(RuntimeError, match="vector store was not modified"):
            actor.run(pd.DataFrame([{"path": str(tmp_path)}]))
        return

    frame = actor.run(pd.DataFrame([{"path": str(tmp_path)}]))

    assert seen["image"] == "chip-png"
    assert frame.iloc[0]["metadata"]["embedding"] == [0.25, 0.5]


def test_build_geo_graph_is_one_actor() -> None:
    from nemo_retriever.graph.graph_pipeline_registry import collect_nodes

    graph = build_geo_graph(GeoPipelineConfig(chip=ChipSpec(limit=1)))
    names = [node.name for node in collect_nodes(graph)]
    assert names == ["GeoFusedActor"]


def test_stored_chip_query_rejects_ambiguous_identity(tmp_path):
    import numpy as np

    from cugeo.pipeline.vectorstore.cuvs_store import CuvsVDB

    store = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=2)
    store.append_vectors(np.eye(2, dtype=np.float32), [{"chip_id": "same"}, {"chip_id": "same"}])
    with pytest.raises(QueryError, match="Ambiguous chip_id"):
        search(chip_id="same", db_uri=str(tmp_path), table_name="chips", vector_dim=2)


def test_clay_metadata_encodings_match_reference_angles():
    """Clay's datacube uses ISO week/52 and UTC hour/24; coordinates use radians."""
    import math

    import numpy as np

    # 12 September 2026 is in ISO week 37; 15:00 UTC is 5*pi/4.
    expected_time = (math.sin(37 * math.tau / 52), math.cos(37 * math.tau / 52), -math.sqrt(0.5), -math.sqrt(0.5))
    np.testing.assert_allclose(time_encoding("2026-09-12T15:00:00Z"), expected_time, atol=1e-15, rtol=0)
    np.testing.assert_allclose(latlon_encoding(30, -90), (0.5, math.sqrt(3) / 2, -1.0, 0.0), atol=1e-15, rtol=0)


def test_fixed_engine_chip_size_declines_to_pytorch_on_same_device():
    from cugeo.pipeline.clay_embed import ClayEncoder

    encoder = ClayEncoder(device="cuda:1", impl="tensorrt", chip_size=512)
    assert encoder.impl == "pytorch"
    assert encoder.device == "cuda:1"
    assert encoder.precision == "fp16-patch32"


def test_fixed_engine_batch_dispatch_preserves_all_rows(monkeypatch):
    torch = pytest.importorskip("torch")
    from cugeo.pipeline.clay_embed import ClayEncoder

    class EngineProvider:
        """Stand-in at the external TensorRT engine boundary; check its fixed-batch contract."""

        def __init__(self, **kwargs):
            pass

        def forward(self, pixels, time, latlon, gsd, waves):
            assert 1 <= len(pixels) <= 64
            assert tuple(pixels.shape[1:]) == (10, 256, 256)
            return time[:, :1].expand(-1, 1024).clone()

    monkeypatch.setattr("cugeo.pipeline.clay_tensorrt.ClayL2ATensorRTEngine", EngineProvider)
    encoder = ClayEncoder(device="cuda", impl="tensorrt")
    cube = {
        "pixels": torch.zeros((1, 10, 256, 256)).expand(129, -1, -1, -1),
        "time": torch.arange(129, dtype=torch.float32)[:, None].expand(-1, 4),
        "latlon": torch.zeros((129, 4)), "gsd": torch.tensor(10.0),
        "waves": torch.tensor([0.493, 0.56, 0.665, 0.704, 0.74, 0.783, 0.842, 0.865, 1.61, 2.19]),
    }
    actual = encoder.encode_cuda_batch(cube)
    assert actual.shape == (129, 1024)
    torch.testing.assert_close(actual[:, 0], torch.arange(129, dtype=torch.float32))
