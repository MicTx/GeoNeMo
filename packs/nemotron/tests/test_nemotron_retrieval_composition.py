# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron model composition retains explicit authority and existing provider admission.

Moved from the toolkit's retrieval composition tests.
"""

import hashlib
import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from geonemo.client.retrieval import CorpusCreate, RetrievalJobCreate
from geonemo.core.config import Settings
from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.composition import create_model_host
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.deployment import (
    DeploymentConfig,
    create_configured_host,
)
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.knowledge.embedding_service import EmbeddingService
from geonemo.knowledge.embedding_setups import EmbeddingSetups
from geonemo.packs.nemotron.text import text_chunk_recipe
from nemotron_profiles import configured_profile
from test_embedding_profiles import connection
from test_embedding_profiles import system as provider_system
from test_embedding_retrieval_catalog import catalog_product as product_fixture

system = provider_system
catalog_product = product_fixture


def test_configured_image_path_uses_manifest_bytes_and_common_storage(
    system, catalog_product, tmp_path
):
    products, record, original_path, _ = catalog_product
    path = original_path.with_name("new.png")
    Image.new("RGB", (8, 8), (30, 60, 90)).save(path)
    content = path.read_bytes()
    record.payload[MEDIA_ASSETS_FIELD] = {
        "contract_version": "2.1",
        "product_root": str(path.parent.relative_to(tmp_path)),
        "default_inspection_asset_id": "image",
        "assets": [
            {
                "id": "image",
                "label": "Image",
                "roles": ["inspection"],
                "relative_path": path.name,
                "media_type": "image/png",
                "byte_size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        ],
    }
    # A product's historical checksum must not replace the selected asset checksum.
    record.payload["source_checksum"] = "0" * 64
    requests = []

    def response(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "data": [{"index": i, "embedding": [1.0] * 2048} for i in range(len(body["input"]))]
            },
        )

    profile = configured_profile("nemotron-vl").model_copy(update={"gateway_id": "remote"})
    runtime = products.runtime
    runtime.repository = SimpleNamespace(get=lambda _: None)
    runtime.embedding_service = EmbeddingService(
        system.inference, [profile], client=httpx.Client(transport=httpx.MockTransport(response))
    )
    registry, artifacts, index = (
        MemoryRegistry(),
        FilesystemArtifacts(tmp_path / "vectors"),
        ExactIndex(),
    )
    host = create_model_host(
        runtime,
        registry,
        artifacts,
        index,
        authorize=lambda principal, *_: principal.require("tools:execute"),
        catalog_allowed=lambda collection, _: collection == "images",
        gkb_allowed=lambda _: False,
        nemotron_profile_id=profile.id,
    )
    source = host.service.reader.sources["catalog"].source("images", record.id)
    assert source.revision == hashlib.sha256(content).hexdigest()
    assert json.loads(source.metadata_json)["asset_id"] == "image"
    setup = EmbeddingSetups(runtime.embedding_service).save(
        system.alice,
        {
            "name": "Remote",
            "embedding": {"profile_id": profile.id, "connection_id": connection(system)},
        },
    )
    host.service.create_corpus(system.alice, CorpusCreate(id="images", sources=[asdict(source)]))
    space = next(iter(host.spaces.values()))
    job = host.service.submit(
        system.alice,
        "images",
        RetrievalJobCreate(
            source_key=source.key,
            space_id=space.id,
            execution_setup_id=setup["id"],
            idempotency_key="new-image",
        ),
    )
    host.run_once()
    result = host.service.job(system.alice, "images", job["id"])
    assert result["state"] == "completed"
    assert (
        host.service.artifact(system.alice, "images", result["artifact_ids"][0])["values"]
        == (1.0,) * 2048
    )
    assert requests[0]["modality"] == "image" and requests[0]["input_type"] == "passage"
    assert requests[0]["model"] == profile.model_id
    assert host.lifecycle.registry is registry and host.index is index
    assert host.service.artifacts is artifacts
    path.write_bytes(b"x" * len(content))
    with pytest.raises(RetrievalError, match="checksum"):
        host.service.reader.sources["catalog"].read(source, max_bytes=1024)
    runtime.embedding_service.close()


def test_composition_rejects_unqualified_model_contract(system, tmp_path):
    runtime = SimpleNamespace(
        embedding_service=system.embedding,
        repository=None,
        catalog_for_collection=lambda _: None,
    )
    with pytest.raises(ValueError, match="scientific contract"):
        create_model_host(
            runtime,
            MemoryRegistry(),
            FilesystemArtifacts(tmp_path),
            ExactIndex(),
            authorize=lambda *_: None,
            catalog_allowed=lambda *_: False,
            gkb_allowed=lambda _: False,
            nemotron_profile_id="demo",
        )


def test_enabled_text_extension_uses_configured_host_and_admitted_model_lifecycle(
    system, tmp_path, monkeypatch
):
    """Offline transport/backend substitutes; normal deployment and model composition."""
    from geonemo.knowledge.embedding_retrieval import deployment

    requests = []

    def response(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "data": [{"index": i, "embedding": [1.0] * 2048} for i in range(len(body["input"]))]
            },
        )

    profile = configured_profile("nemotron-vl").model_copy(update={"gateway_id": "remote"})
    embedding = EmbeddingService(
        system.inference, [profile], client=httpx.Client(transport=httpx.MockTransport(response))
    )
    content = (
        "# Canonical coastal observation\n" + "🌊 varied shoreline with exact provenance. " * 4
    )
    artifact = SimpleNamespace(
        artifact_id="canonical-chunk-fixture",
        markdown=content,
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
        metadata={"project_id": "coast"},
    )
    runtime = SimpleNamespace(
        settings=Settings(
            _env_file=None,
            auth_enabled=True,
            gkb_enabled=True,
            tools_database_url="postgresql://offline/tools",
        ),
        gpu_control=None,
        repository=SimpleNamespace(
            get=lambda key: artifact if key == artifact.artifact_id else None
        ),
        embedding_service=embedding,
        catalog_for_collection=lambda _: None,
    )
    monkeypatch.setattr(deployment, "PostgresRegistry", lambda _: MemoryRegistry())
    monkeypatch.setattr(deployment, "MilvusBatchIndex", lambda *args, **kwargs: ExactIndex())
    monkeypatch.setitem(
        sys.modules, "pymilvus", SimpleNamespace(MilvusClient=lambda **kwargs: SimpleNamespace())
    )
    config = DeploymentConfig(
        milvus_uri="http://offline.invalid:19530",
        artifact_root=tmp_path / "vectors",
        gkb_projects=["coast"],
        nemotron_profile_id=profile.id,
        nemotron_text_chunk_chars=64,
    )
    try:
        original, _ = create_configured_host(
            runtime, config.model_copy(update={"nemotron_text_chunk_chars": None})
        )
        host, _ = create_configured_host(runtime, config)
        changed, _ = create_configured_host(
            runtime, config.model_copy(update={"nemotron_text_chunk_chars": 128})
        )
        assert set(original.spaces) < set(host.spaces)
        assert set(host.spaces) & set(changed.spaces) == set(original.spaces)
        fused = [
            value
            for value in host.service.contracts(system.alice)["profiles"]
            if len(value["spaces"]) > 1
        ]
        assert len(fused) == 1
        assert set(fused[0]["spaces"]) == set(host.spaces)
        assert fused[0]["group_by"] == "source"
        assert not any(
            len(value["spaces"]) > 1
            for value in original.service.contracts(system.alice)["profiles"]
        )
        space = next(s for s in host.spaces.values() if s.id not in original.spaces)
        assert space.preparation_id == text_chunk_recipe(64).id
        assert host.service.execution_profiles[space.id] == profile.id
        source = host.service.reader.sources["gkb"].source(artifact.artifact_id)
        setup = EmbeddingSetups(embedding).save(
            system.alice,
            {
                "name": "Chunk fixture",
                "embedding": {"profile_id": profile.id, "connection_id": connection(system)},
            },
        )
        host.service.create_corpus(
            system.alice, CorpusCreate(id="chunks", sources=[asdict(source)])
        )
        job = host.service.submit(
            system.alice,
            "chunks",
            RetrievalJobCreate(
                source_key=source.key,
                space_id=space.id,
                execution_setup_id=setup["id"],
                idempotency_key="chunk-source",
            ),
        )
        host.run_once()
        result = host.service.job(system.alice, "chunks", job["id"])
        assert result["state"] == "completed", result
        assert len(result["artifact_ids"]) == (len(content) + 63) // 64
        for artifact_id in result["artifact_ids"]:
            retained = host.service.artifact(system.alice, "chunks", artifact_id)
            assert retained["values"] == (1.0,) * 2048
            assert retained["source"] == asdict(source)
        assert requests[0]["input_type"] == "passage" and requests[0]["modality"] == "text"
        assert requests[0]["input"] == [
            content[start : start + 64] for start in range(0, len(content), 64)
        ]
        grant = host.service.execution_grant(system.alice, setup["id"], space)
        query = "a whole query longer than the configured document window; " * 2
        assert host.service.query_encoder.text(query, space, grant) == (1.0,) * 2048
        assert requests[-1]["input_type"] == "query" and requests[-1]["input"] == [query]
    finally:
        embedding.close()
