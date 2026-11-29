# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contract tests with bounded synthetic SAFE assets and Triton responses."""

from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import rasterio
from affine import Affine

from geonemo.packs.clay.adapter import ClayTritonAdapter
from geonemo.packs.clay.preparation import ChipGrid, center_grid, prepare_chip
from geonemo.packs.clay.profile import (
    BANDS,
    DIMENSION,
    SPACE_ID,
    encode_location,
    encode_time,
    validate_batch,
)


@pytest.fixture
def safe(tmp_path):
    assets = []
    transform = Affine(10, 0, 700000, 0, -10, 4200000)
    for index, band in enumerate((*BANDS, "SCL")):
        resolution = 10 if band in {"B02", "B03", "B04", "B08"} else 20
        size = 2560 // resolution
        path = tmp_path / f"{band}.tif"
        values = np.full((size, size), 500 + index * 100, dtype=np.uint16)
        if band == "SCL":
            values[:] = 4
            values[: size // 2, : size // 2] = 8
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=size,
            height=size,
            count=1,
            dtype="uint16",
            nodata=0,
            crs="EPSG:32610",
            transform=Affine(resolution, 0, 700000, 0, -resolution, 4200000),
        ) as dst:
            dst.write(values, 1)
        assets.append(
            SimpleNamespace(
                id=band,
                path=path,
                relative_path=f"IMG/{band}.tif",
                spectral_band=band,
                resolution_m=resolution,
                semantic_role="classification" if band == "SCL" else "measurement",
                sha256="a" * 64,
            )
        )
    offsets = "".join(f'<BOA_ADD_OFFSET band_id="{i}">-1000</BOA_ADD_OFFSET>' for i in range(13))
    for name, text in (
        (
            "MTD_MSIL2A.xml",
            "<root><PROCESSING_BASELINE>04.00</PROCESSING_BASELINE>"
            "<BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>" + offsets + "</root>",
        ),
        ("MTD_TL.xml", "<root><SENSING_TIME>2022-07-20T18:45:00Z</SENSING_TIME></root>"),
    ):
        path = tmp_path / name
        path.write_text(text)
        assets.append(
            SimpleNamespace(
                id=name,
                path=path,
                relative_path=name,
                spectral_band=None,
                resolution_m=None,
                semantic_role="metadata",
                sha256="b" * 64,
            )
        )
    manifest = SimpleNamespace(
        canonical_product_name="S2A_MSIL2A_20220720_TEST.SAFE",
        assets=tuple(assets),
        source=SimpleNamespace(collection="demo", record_id="exact-scene"),
        inventory_sha256="c" * 64,
        tree_sha256="d" * 64,
    )
    return manifest, ChipGrid("EPSG:32610", transform)


def test_center_grid_uses_native_pixel_alignment(safe):
    manifest, _ = safe
    band = next(asset for asset in manifest.assets if asset.spectral_band == "B02")
    with rasterio.open(
        band.path,
        "w",
        driver="GTiff",
        width=1025,
        height=769,
        count=1,
        dtype="uint16",
        crs="EPSG:32610",
        transform=Affine(10, 0, 700000, 0, -10, 4200000),
    ) as dataset:
        dataset.write(np.ones((769, 1025), dtype=np.uint16), 1)
    grid = center_grid(manifest)
    assert grid.crs == "EPSG:32610"
    assert grid.transform == Affine(10, 0, 703840, 0, -10, 4197440)


def test_radiometry_band_order_grid_and_provenance(safe):
    manifest, grid = safe
    chip = prepare_chip(manifest, grid)
    assert chip.pixels.shape == (10, 256, 256)
    assert chip.pixels.dtype == np.float32
    np.testing.assert_array_equal(chip.pixels[:, 0, 0], np.arange(10) * 100 - 500)
    assert chip.provenance["cloud_fraction"] == 0.25
    assert chip.provenance["record_id"] == "exact-scene"
    assert chip.provenance["space_id"] == SPACE_ID
    assert [a["band"] for a in chip.provenance["source_assets"]] == list(BANDS)
    validate_batch(chip.pixels[None], chip.time[None], chip.latlon[None])


@pytest.mark.parametrize("mutation", ["missing-band", "outside", "nodata", "offsets", "time"])
def test_reject_incomplete_chips(safe, mutation):
    manifest, grid = safe
    if mutation == "missing-band":
        manifest.assets = tuple(a for a in manifest.assets if a.id != "B8A")
    elif mutation == "outside":
        grid = ChipGrid(grid.crs, grid.transform * Affine.translation(250, 0))
    elif mutation == "nodata":
        with rasterio.open(manifest.assets[0].path, "r+") as dataset:
            data = dataset.read(1)
            data[10, 10] = 0
            dataset.write(data, 1)
    elif mutation == "offsets":
        path = next(a.path for a in manifest.assets if a.id == "MTD_MSIL2A.xml")
        path.write_text(path.read_text().replace('band_id="8"', 'band_id="99"'))
    else:
        path = next(a.path for a in manifest.assets if a.id == "MTD_TL.xml")
        path.write_text("<root/>")
    with pytest.raises(ValueError):
        prepare_chip(manifest, grid)


def test_metadata_reference_encoding():
    value = datetime(2022, 7, 20, 18, 45, tzinfo=UTC)
    np.testing.assert_array_equal(encode_time(value), encode_time(value.replace(minute=0)))
    np.testing.assert_array_equal(
        encode_time(value), encode_time(value.astimezone(timezone(timedelta(hours=-7))))
    )
    np.testing.assert_allclose(encode_location(0, 0), [0, 1, 0, 1])
    with pytest.raises(ValueError):
        encode_time(value.replace(tzinfo=None))


def test_triton_adapter_batches_without_normalizing(safe):
    chip = prepare_chip(*safe)
    count = 0
    batch_sizes = []

    def infer(request):
        import json

        nonlocal count
        body = json.loads(request.content)
        pixels = body["inputs"][0]
        batch = pixels["shape"][0]
        assert request.url.path == "/v2/models/clay_s2/infer"
        assert pixels["data"][0] == -500
        batch_sizes.append(batch)
        data = np.repeat(np.arange(count, count + batch)[:, None], DIMENSION, axis=1)
        count += batch
        return httpx.Response(
            200,
            json={
                "model_name": "clay_s2",
                "outputs": [
                    {
                        "name": "EMBEDDINGS",
                        "shape": [batch, DIMENSION],
                        "datatype": "FP32",
                        "data": data.ravel().tolist(),
                    }
                ],
            },
        )

    with httpx.Client(base_url="http://gateway", transport=httpx.MockTransport(infer)) as client:
        result = ClayTritonAdapter(client=client).embed_chips([chip] * 5)
    assert batch_sizes == [4, 1]
    assert [row[0] for row in result] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("bad", ["model", "shape", "nonfinite"])
def test_adapter_rejects_invalid_outputs(safe, bad):
    chip = prepare_chip(*safe)
    body = {
        "model_name": "clay_s2",
        "outputs": [
            {
                "name": "EMBEDDINGS",
                "shape": [1, DIMENSION],
                "datatype": "FP32",
                "data": [0] * DIMENSION,
            }
        ],
    }
    if bad == "model":
        body["model_name"] = "other"
    elif bad == "shape":
        body["outputs"][0]["shape"] = [1, 256]
    else:
        body["outputs"][0]["data"][0] = "nan"
    with httpx.Client(
        base_url="http://gateway",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)),
    ) as client:
        with pytest.raises(RuntimeError):
            ClayTritonAdapter(client=client).embed_chips([chip])


def test_retrieval_reports_nodata_as_invalid_source(safe):
    from geonemo.knowledge.embedding_retrieval.catalog import SAFE_MEDIA_TYPE
    from geonemo.knowledge.embedding_retrieval.contracts import (
        Recipe,
        RetrievalError,
        SourceRevision,
    )
    from geonemo.packs.clay.retrieval import CLAY_SCHEMA, ClaySafeInputs

    manifest, _ = safe
    band = next(asset for asset in manifest.assets if asset.spectral_band == "B08")
    with rasterio.open(band.path, "r+") as dataset:
        values = dataset.read(1)
        values[10, 10] = 0
        dataset.write(values, 1)
    source = SourceRevision("catalog", "scene", "revision", SAFE_MEDIA_TYPE)
    recipe = Recipe("clay-safe", SPACE_ID, SAFE_MEDIA_TYPE, CLAY_SCHEMA)
    with pytest.raises(RetrievalError) as error:
        list(ClaySafeInputs(lambda *_: manifest).prepare(source, b"inventory", recipe))
    assert error.value.code == "INVALID_SOURCE"
    assert str(band.path) not in str(error.value)


def test_clay_invalid_generic_input_directs_to_shared_retrieval():
    from fastapi import HTTPException

    from geonemo.packs.clay.adapter import ClayEmbeddingAdapter

    with pytest.raises(HTTPException) as error:
        ClayEmbeddingAdapter.body(None, [], is_query=False, images=False)
    assert "/v1/retrieval" in error.value.detail
    assert "/v1/embeddings/clay" not in error.value.detail
