# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Known-pixel display semantics and opt-in cuGeo/Nemotron contract boundaries."""

import base64
import hashlib
import io
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from affine import Affine
from PIL import Image

from geonemo.client.retrieval import CorpusCreate, PreparedImportCreate, RetrievalJobCreate
from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD
from geonemo.knowledge.embedding_models import load_profiles
from geonemo.knowledge.embedding_retrieval.contracts import SourceRevision
from geonemo.knowledge.embedding_retrieval.deployment import DeploymentConfig
from geonemo.knowledge.embedding_service import EmbeddingService
from geonemo.knowledge.embedding_setups import EmbeddingSetups
from geonemo.packs.nemotron.raster_images import (
    CuGeoNemotronImages,
    package_digest,
    raster_image_recipe,
)
from geonemo.packs.nemotron.retrieval_settings import RasterImageConfig
from test_embedding_profiles import connection
from test_embedding_profiles import system as provider_system
from test_embedding_retrieval_catalog import catalog_product as product_fixture

system = provider_system
catalog_product = product_fixture

DIGEST = "cugeo-raster@sha256:" + "a" * 64


@dataclass
class Receipt:
    fallback: bool = False
    output_residency: str = "host"


@pytest.fixture
def native(monkeypatch):
    pixels = np.array([[[0, 10, 20], [5, 15, 25]]], dtype="uint16")
    dataset = SimpleNamespace(
        count=1,
        width=3,
        height=2,
        nodata=0,
        transform=Affine(2, 0, 100, 0, -2, 200),
        crs="EPSG:32618",
        read=lambda **kwargs: (
            pixels[0] if type(kwargs["indexes"]) is int else pixels,
            Receipt(),
        ),
    )
    raster = SimpleNamespace(open=lambda _: nullcontext(dataset), Window=lambda *args: args)
    monkeypatch.setattr(
        "geonemo.packs.nemotron.raster_images.package_digest", lambda _: DIGEST
    )
    return raster, pixels, dataset


def recipe(**changes):
    values = {"package": DIGEST, "bands": [1], "windows": [[0, 0, 3, 2]], "ranges": [[5, 15]]}
    return raster_image_recipe(**(values | changes))


def test_explicit_display_preserves_grid_masks_clips_and_repeats_gray(native):
    raster, _, _ = native
    source = SourceRevision("fixture", "native-tiff", "revision", "image/tiff")
    preparer = CuGeoNemotronImages(raster, expected_digest=DIGEST)
    (item,) = preparer.prepare(source, b"fixture", recipe())
    png = base64.b64decode(item.value.split(b",", 1)[1])
    expected = np.array([[0, 128, 255], [0, 255, 255]], dtype="uint8")
    np.testing.assert_array_equal(
        np.asarray(Image.open(io.BytesIO(png))), np.stack([expected] * 3, -1)
    )
    locator = json.loads(item.representation.locator_json)
    assert locator["transform"] == [2, 0, 100, 0, -2, 200]
    assert locator["crs"] == "EPSG:32618" and locator["nodata"] == "black"
    assert locator["ranges"] == [[5, 15]] and locator["window"] == [0, 0, 3, 2]
    assert item.representation.content_digest == hashlib.sha256(item.value).hexdigest()
    assert item.representation.source == source
    assert item.representation.recipe_id == recipe().id
    assert next(preparer.prepare(source, b"fixture", recipe())) == item
    assert recipe(ranges=[[0, 25]]).id != recipe().id
    assert recipe(windows=[[0, 0, 1, 1]]).id != recipe().id


def test_raster_text_queries_do_not_decode_and_images_cannot_query(native):
    raster, _, _ = native
    raster.open = lambda _: pytest.fail("query decoded a raster")
    preparer = CuGeoNemotronImages(raster, expected_digest=DIGEST)
    source = SourceRevision("query", "text", "revision", "text/plain")
    assert next(preparer.prepare(source, b"coastline", recipe())).value == b"coastline"
    with pytest.raises(RuntimeError, match="document role"):
        list(preparer.prepare(replace(source, media_type="image/tiff"), b"fixture", recipe()))
    with pytest.raises(ValueError):
        list(preparer.prepare(source, b"coastline", replace(recipe(), parameters_json="{}")))


def test_three_band_order_display_ranges_and_any_invalid_channel_make_black(native):
    raster, _, dataset = native
    dataset.count = 3
    selected = np.array(
        [[[0, 10, 20], [10, 10, 10]], [[10, 10, 10], [20, 20, 20]], [[20, 20, 20], [5, 10, 15]]],
        dtype="uint16",
    )
    dataset.read = lambda **kwargs: (selected, Receipt())
    source = SourceRevision("fixture", "native-tiff", "revision", "image/tiff")
    contract = recipe(bands=[3, 1, 2], ranges=[[0, 20], [0, 40], [0, 20]])
    (item,) = CuGeoNemotronImages(raster, expected_digest=DIGEST).prepare(
        source, b"fixture", contract
    )
    decoded = Image.open(io.BytesIO(base64.b64decode(item.value.split(b",", 1)[1])))
    assert decoded.getpixel((0, 0)) == (0, 0, 0)
    assert decoded.getpixel((1, 0)) == (128, 64, 255)
    assert decoded.getpixel((2, 1)) == (128, 128, 191)
    assert json.loads(item.representation.locator_json)["bands"] == [3, 1, 2]


def test_native_and_encoded_output_budgets_and_unqualified_receipts_reject(native):
    raster, pixels, dataset = native
    source = SourceRevision("fixture", "native-tiff", "revision", "image/tiff")
    with pytest.raises(RuntimeError, match="budget"):
        list(
            CuGeoNemotronImages(raster, expected_digest=DIGEST, max_bytes=10).prepare(
                source, b"fixture", recipe()
            )
        )
    with pytest.raises(RuntimeError, match="raster images exceed preparation budget"):
        list(
            CuGeoNemotronImages(raster, expected_digest=DIGEST, max_bytes=120).prepare(
                source, b"fixture", recipe()
            )
        )
    dataset.read = lambda **kwargs: (pixels, Receipt(fallback=True))
    with pytest.raises(RuntimeError, match="route differs"):
        list(
            CuGeoNemotronImages(raster, expected_digest=DIGEST).prepare(
                source, b"fixture", recipe()
            )
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"bands": [1, 2]},
        {"bands": [True]},
        {"bands": [1, 1, 2]},
        {"windows": [[0, 0, 0, 2]]},
        {"windows": [[0, 0, 100000, 100000]]},
        {"ranges": [[1, 1]]},
        {"ranges": [[0, float("inf")]]},
        {"ranges": []},
        {"package": "unverified"},
    ],
)
def test_unqualified_rendering_never_reaches_native_decode(changes):
    with pytest.raises(ValueError):
        recipe(**changes)


def test_package_binding_hashes_installed_code_and_native_library(tmp_path, native):
    (tmp_path / "__init__.py").write_text("package")
    library = tmp_path / "libcugeo_raster.so"
    library.write_bytes(b"library")
    module = SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
    original = package_digest(module)
    library.write_bytes(b"changed")
    assert package_digest(module) != original
    with pytest.raises(ValueError, match="configured digest"):
        CuGeoNemotronImages(native[0], expected_digest="cugeo-raster@sha256:" + "b" * 64)


def test_raster_configuration_is_opt_in_and_requires_enabled_encoder(tmp_path):
    raster = RasterImageConfig(
        package_digest=DIGEST, bands=[1], windows=[[0, 0, 3, 2]], ranges=[[5.0, 15.0]]
    )
    assert raster.contract().id == recipe(ranges=[[5.0, 15.0]]).id
    settings = {
        "milvus_uri": "http://offline.invalid:19530",
        "artifact_root": tmp_path,
        "collections": ["imagery"],
        "clay_profile_id": "clay-s2",
    }
    assert DeploymentConfig(**settings).nemotron_raster is None
    with pytest.raises(ValueError, match="raster images require"):
        DeploymentConfig(**settings, nemotron_raster=raster)
    with pytest.raises(ValueError):
        RasterImageConfig(
            package_digest=DIGEST, bands=[True], windows=[[0, 0, 3, 2]], ranges=[[5.0, 15.0]]
        )


def test_second_imagery_preparer_and_prepared_producer_share_normal_composition(
    system, catalog_product, native, tmp_path, monkeypatch
):
    """Transport/DB/decoder fixtures; real configured host, grant and job composition."""
    from geonemo.knowledge.embedding_retrieval import deployment
    from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
    from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry

    products, record, original, _ = catalog_product
    path = original.with_name("native-sar-display.tiff")
    Image.fromarray(native[1][0]).save(path, format="TIFF")
    content = path.read_bytes()
    record.payload = {
        "sensor": "synthetic-single-band-fixture",
        "modality": "sar-display",
        MEDIA_ASSETS_FIELD: {
            "contract_version": "2.1",
            "product_root": str(path.parent.relative_to(tmp_path)),
            "default_inspection_asset_id": "native",
            "assets": [
                {
                    "id": "native",
                    "label": "Native raster",
                    "roles": ["inspection"],
                    "relative_path": path.name,
                    "media_type": "image/tiff",
                    "byte_size": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            ],
        },
    }
    requests = []

    def response(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * 2048}]})

    profiles = load_profiles(
        Path(__file__).resolve().parents[3] / "deploy/configs/embedding-models.yaml"
    )
    profile = next(p for p in profiles if p.id == "nemotron-vl").model_copy(
        update={"gateway_id": "remote"}
    )
    embedding = EmbeddingService(
        system.inference, [profile], client=httpx.Client(transport=httpx.MockTransport(response))
    )
    runtime = products.runtime
    runtime.repository = SimpleNamespace(get=lambda _: None)
    runtime.embedding_service = embedding
    runtime.gpu_control = None
    runtime.settings.auth_enabled = True
    runtime.settings.resolve_tools_database_url = lambda: "postgresql://offline/tools"
    monkeypatch.setattr(deployment, "PostgresRegistry", lambda _: MemoryRegistry())
    monkeypatch.setattr(deployment, "MilvusBatchIndex", lambda *args, **kwargs: ExactIndex())
    monkeypatch.setitem(
        sys.modules, "pymilvus", SimpleNamespace(MilvusClient=lambda **kwargs: SimpleNamespace())
    )
    monkeypatch.setitem(sys.modules, "cugeo", SimpleNamespace(raster=native[0]))
    monkeypatch.setitem(sys.modules, "cugeo.raster", native[0])
    config = DeploymentConfig(
        milvus_uri="http://offline.invalid:19530",
        artifact_root=tmp_path / "vectors",
        collections=["images"],
        nemotron_profile_id=profile.id,
        nemotron_raster=RasterImageConfig(
            package_digest=DIGEST, bands=[1], windows=[[0, 0, 3, 2]], ranges=[[5.0, 15.0]]
        ),
        allow_prepared_inputs=True,
    )
    try:
        original_host, _ = deployment.create_configured_host(
            runtime, config.model_copy(update={"nemotron_raster": None})
        )
        host, _ = deployment.create_configured_host(runtime, config)
        assert set(original_host.spaces) < set(host.spaces)
        space = next(s for s in host.spaces.values() if s.id not in original_host.spaces)
        adapter = host.worker.pipeline.preparers["cugeo-nemotron-images"]
        contract = config.nemotron_raster.contract()
        source = host.service.reader.sources["catalog"].source("images", record.id)
        assert source.media_type == "image/tiff"
        (prepared,) = adapter.prepare(source, content, contract)
        setup = EmbeddingSetups(embedding).save(
            system.alice,
            {
                "name": "Raster fixture",
                "embedding": {"profile_id": profile.id, "connection_id": connection(system)},
            },
        )
        host.service.create_corpus(
            system.alice, CorpusCreate(id="rasters", sources=[asdict(source)])
        )
        regular = host.service.submit(
            system.alice,
            "rasters",
            RetrievalJobCreate(
                source_key=source.key,
                space_id=space.id,
                execution_setup_id=setup["id"],
                idempotency_key="ordinary-raster",
            ),
        )
        host.run_once()
        regular = host.service.job(system.alice, "rasters", regular["id"])
        assert regular["state"] == "completed", regular
        canonical = host.service.artifact(system.alice, "rasters", regular["artifact_ids"][0])
        request = PreparedImportCreate(
            source_key=source.key,
            space_id=space.id,
            recipe_id=contract.id,
            execution_setup_id=setup["id"],
            idempotency_key="producer-raster",
            producer="native-raster-reference",
            producer_revision="a" * 40,
            items=[
                {
                    "locator_json": prepared.representation.locator_json,
                    "content_digest": prepared.representation.content_digest,
                    "schema_id": prepared.representation.schema,
                    "content_base64": base64.b64encode(prepared.value).decode(),
                }
            ],
        )
        imported = host.service.submit_prepared(system.alice, "rasters", request)
        adapter.prepare = lambda *a: pytest.fail("producer inputs were prepared twice")
        host.run_once()
        imported = host.service.job(system.alice, "rasters", imported["id"])
        assert imported["state"] == "completed", imported
        retained = host.service.artifact(system.alice, "rasters", imported["artifact_ids"][0])
        assert retained["values"] == canonical["values"] == (1.0,) * 2048
        assert retained["representation_id"] == canonical["representation_id"]
        assert retained["source"] == canonical["source"] == asdict(source)
        assert requests[0]["input"] == requests[1]["input"] == [prepared.value.decode()]
        assert requests[0]["modality"] == requests[1]["modality"] == "image"
        assert requests[0]["input_type"] == requests[1]["input_type"] == "passage"
        adapter.prepare = CuGeoNemotronImages(native[0], expected_digest=DIGEST).prepare
        grant = host.service.execution_grant(system.alice, setup["id"], space)
        assert host.service.query_encoder.text("coastal water", space, grant) == (1.0,) * 2048
        assert requests[-1]["modality"] == "text" and requests[-1]["input_type"] == "query"
        assert path.read_bytes() == content
    finally:
        embedding.close()
