# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest
from typer.exceptions import TyperException
from typer.testing import CliRunner

from cugeo.pipeline.clay_embed import ClayEncoder
from cugeo.pipeline.cli import app
from cugeo.pipeline.safe import ProductCapabilityError
from cugeo.pipeline.sentinel_ingestor import create_sentinel_ingestor
from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor


def test_public_pipeline_uses_l2a_ingestor(monkeypatch, tmp_path):
    selected = {}

    class Ingestor:
        def __init__(self, **kwargs):
            selected.update(kwargs)

        def products(self, product):
            selected["product"] = product
            return self

        def ingest(self):
            return pd.DataFrame([{"embeddings": 2}])

    monkeypatch.setattr("cugeo.pipeline.sentinel_ingestor.create_sentinel_ingestor", Ingestor)
    result = CliRunner().invoke(
        app, ["--no-log-file", "pipeline", str(tmp_path), "--run-mode", "inprocess", "--limit", "2"]
    )
    assert result.exit_code == 0, result.output
    assert "Ingested 2 L2A chips" in result.output
    assert selected["chip_size"] == 128
    assert selected["chip_limit"] == 2
    assert selected["clay_impl"] == "pytorch"
    assert selected["cuvs_uri"] == "./cuvs_store"


def test_pipeline_passes_a_bounding_box_and_rejects_a_malformed_one(monkeypatch, tmp_path):
    selected = {}

    class Ingestor:
        def __init__(self, **kwargs):
            selected.update(kwargs)

        def products(self, product):
            return self

        def ingest(self):
            return pd.DataFrame([{"embeddings": 1}])

    monkeypatch.setattr("cugeo.pipeline.sentinel_ingestor.create_sentinel_ingestor", Ingestor)
    base = ["--no-log-file", "pipeline", str(tmp_path), "--run-mode", "inprocess"]
    result = CliRunner().invoke(app, [*base, "--bbox=-118.29,33.63,-118.10,33.78"])
    assert result.exit_code == 0, result.output
    assert selected["chip_bbox"] == (-118.29, 33.63, -118.10, 33.78)

    for bad in ("", "1,2,3", "-118.10,33.63,-118.29,33.78", "a,b,c,d"):
        selected.clear()
        result = CliRunner().invoke(app, [*base, f"--bbox={bad}"])
        assert result.exit_code == 2, result.output
        assert "--bbox" in result.output
        assert not selected

    result = CliRunner().invoke(app, [*base, "--bbox=0,0,1,1", "--l1b-manifest", str(tmp_path / "l1b.json")])
    assert result.exit_code == 2, result.output


def test_bounding_box_reaches_the_reader_through_the_real_ingestor(monkeypatch, tmp_path):
    """The option passes through the ingestor, the graph and the operator to the reader."""
    seen = {}

    def read_l2a(actor, path):
        seen["chip_bbox"] = actor.chip_bbox
        return {"embeddings": 1}

    (tmp_path / "MTD_MSIL2A.xml").write_text("<root/>")
    monkeypatch.setattr("cugeo.pipeline.sentinel_l2a.read_l2a", read_l2a)
    result = CliRunner().invoke(
        app,
        [
            "--no-log-file",
            "pipeline",
            str(tmp_path),
            "--run-mode",
            "inprocess",
            "--db-uri",
            str(tmp_path / "store"),
            "--bbox=-118.29,33.63,-118.10,33.78",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["chip_bbox"] == (-118.29, 33.63, -118.10, 33.78)


@pytest.mark.parametrize("name", ["MTD_MSIL1C.xml", "S2A_OPER_MTD_L1B_GR_example.xml"])
def test_rgb_products_rejected_before_model_loading(tmp_path, monkeypatch, name):
    metadata = tmp_path / name
    metadata.write_text("<root/>")
    monkeypatch.setattr(ClayEncoder, "load", lambda *a: pytest.fail("loaded model"))
    with pytest.raises(ProductCapabilityError) as discovered:
        create_sentinel_ingestor().products(tmp_path)
    assert discovered.value.refusal_class == "unsupported_meaning"
    with pytest.raises(ProductCapabilityError) as loaded:
        SentinelCudaIoActor().read(metadata)
    assert loaded.value.refusal_class == "unsupported_meaning"
    result = CliRunner().invoke(app, ["--no-log-file", "pipeline", str(tmp_path)])
    assert result.exit_code == 2
    assert "only L2A" in result.output


def test_rgb_encoder_is_unavailable():
    with pytest.raises(ValueError, match="RGB/TCI Clay encoding has been removed"):
        ClayEncoder(sensor="sentinel-2-tci", device="cpu")


def test_search_requires_stored_chip_identity():
    from cugeo.pipeline.query import search

    with pytest.raises(TypeError):
        search()
    result = CliRunner().invoke(app, ["--no-log-file", "search"])
    assert result.exit_code == 2
    assert "--chip-id" in result.output


@pytest.mark.parametrize("option", ["query", "api_key", "embedding_endpoint", "embed_model", "embed_backend",
                                    "image", "clay_impl"])
def test_search_api_has_only_stored_vector_parameters(option):
    from cugeo.pipeline.query import search

    with pytest.raises(TypeError):
        search(chip_id="stored", **{option: "value"})


@pytest.mark.parametrize(
    "arguments",
    [
        ["query"],
        ["--image", "value"],
        ["--api-key", "value"],
        ["--endpoint", "value"],
        ["--embed-model", "value"],
        ["--embed-backend", "value"],
    ],
)
def test_search_cli_rejects_unrecognized_arguments(arguments):
    result = CliRunner().invoke(
        app, ["--no-log-file", "search", "--chip-id", "stored", *arguments], standalone_mode=False
    )
    assert isinstance(result.exception, TyperException)
    assert result.exception.exit_code == 2
    assert arguments[0] in result.exception.format_message()
