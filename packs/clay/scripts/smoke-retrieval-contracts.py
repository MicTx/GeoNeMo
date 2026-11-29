#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiny MR contract fixture; synthetic computation is never model/GPU qualification."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx

from geonemo.client import GeoNeMoClient
from geonemo.client.errors import ServicesClientError, ServicesNotFoundError
from geonemo.client.retrieval import CorpusCreate, RetrievalJobCreate, SourceResolve
from geonemo.core.access.security import AccessService
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.knowledge.embedding_models import EmbeddingProfile
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import (
    EmbeddingSpace,
    PreparedInput,
    Recipe,
    Representation,
    canonical,
)
from geonemo.knowledge.embedding_retrieval.deployment import BuildAdmission, DeploymentConfig
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.host import RetrievalHost
from geonemo.knowledge.embedding_retrieval.providers import ProviderBindings
from geonemo.knowledge.embedding_retrieval.registry import PostgresRegistry
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile
from geonemo.knowledge.embedding_retrieval.sources import CatalogSources
from geonemo.knowledge.embedding_service import EmbeddingService
from geonemo.knowledge.inference_gateways import Gateway, InferenceGateways
from geonemo.knowledge.spatial_catalog.base import SpatialRecord
from geonemo.knowledge.spatial_catalog.postgres import PostgresSpatialCatalog

# Beside this script in packs/clay/scripts/, and in the server image's /app/scripts/.
_CANARY = Path(__file__).with_name("canary-production-clay.py")
SPEC = importlib.util.spec_from_file_location("production_clay_canary", _CANARY)
canary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(canary)
COLLECTION = "ci-retrieval-contracts"
CONTENT = b"synthetic contract bytes; never scientific input"
ACQUIRED = datetime(2026, 11, 3, 12, 30, 0, 123456, tzinfo=UTC)


def records():
    return [
        SpatialRecord(
            source_id=key,
            collection=COLLECTION,
            source_checksum=hashlib.sha256(CONTENT).hexdigest(),
            acquired_start=ACQUIRED if key == "scene" else None,
            acquired_end=ACQUIRED if key == "scene" else None,
            source_locator="/private/fixture",
            sensor="sentinel-2",
            payload={
                "media_type": "application/octet-stream",
                "provider_token": "private-fixture-token",
                "nested": {"null": None, "values": [1, True]},
            },
        )
        for key in ("scene", "index")
    ]


class SyntheticPreparation:
    def prepare(self, source, content, recipe):
        collection, record = json.loads(source.source_id)
        for number in range(10 if record == "index" else 1):
            yield PreparedInput(
                Representation(
                    source,
                    recipe.id,
                    canonical(
                        {
                            "collection": collection,
                            "record_id": record,
                            "source_assets": list(range(10)),
                            "synthetic_member": number,
                        }
                    ),
                    hashlib.sha256(content).hexdigest(),
                    recipe.output_schema,
                ),
                content,
            )


class SyntheticEncoder:
    def __init__(self):
        self.calls = 0

    def encode(self, inputs, space, *, role):
        self.calls += 1
        return [[float(i + 1)] * space.dimension for i, _ in enumerate(inputs)]


def fixture(registry, catalog, root):
    """Real services, authorization, API, SDK and worker; only computation is synthetic."""
    settings = Settings(_env_file=None, auth_enabled=True)
    access = AccessService(settings, MemoryAccessStore())
    inference = InferenceGateways(
        access,
        [
            Gateway(
                id="ci-contract",
                name="Synthetic offline only",
                base_url="http://unused.invalid",
                authentication="none",
            )
        ],
    )
    profile = EmbeddingProfile(
        id="ci-clay",
        name="Synthetic contract only",
        model_id="synthetic",
        model_identity="clay-v1.5",
        model_revision=canary.CHECKPOINT,
        preprocessing_revision="synthetic",
        dimension=1024,
        input_types=["text"],
        adapter="openai-text",
        gateway_id="ci-contract",
    )
    embedding = EmbeddingService(inference, [profile])
    recipe = Recipe(
        "synthetic",
        "fixture",
        "application/octet-stream",
        "fixture",
        parameters_json='{"grids": []}',
    )
    space = EmbeddingSpace("clay-v1.5", canary.CHECKPOINT, recipe.id, 1024)
    bindings = ProviderBindings(embedding, {space.id: profile.id})
    adapter = CatalogSources(
        lambda _: catalog,
        allowed=lambda *_: True,
        read_content=lambda *a, **kw: CONTENT,
        scopes=[COLLECTION],
    )
    # Offline ExactIndex needs a bounded authority certificate. Use the real
    # catalog watermark; no production index adapter is substituted here.
    adapter.serving_watermark = lambda: adapter.watermark(COLLECTION)
    encoder = SyntheticEncoder()
    build = BuildAdmission(
        SimpleNamespace(gpu_control=None),
        DeploymentConfig(
            milvus_uri="http://unused.invalid",
            artifact_root=root,
            clay_profile_id="ci-clay",
            collections=[COLLECTION],
        ),
    )
    mode = {"index_enabled": True}

    def admit(job, stage):
        if stage == "index" and not mode["index_enabled"]:
            return build.admit(space, stage)
        return bindings.job_admit(job, stage)

    host = RetrievalHost(
        registry,
        FilesystemArtifacts(root),
        ExactIndex(),
        {"catalog": adapter},
        [recipe],
        [space],
        [RetrievalProfile((space.id,), group_by="representation")],
        {recipe.preparer: SyntheticPreparation()},
        {space.id: encoder},
        authorize=lambda p, c, op: p.require("services:read" if op == "read" else "tools:execute"),
        execution_grant=bindings.grant,
        admit=admit,
        query_admit=bindings.query_admit,
        maintenance_admit=lambda *a: nullcontext(),
        execution_profiles={space.id: profile.id},
    )
    bindings.validate_job = host.validate_job
    runtime = SimpleNamespace(
        settings=settings,
        access=access,
        embedding_service=embedding,
        retrieval_service=host.service,
    )
    app = create_app(runtime=runtime)
    app.state.runtime = runtime
    token, _ = access.issue("ci-contract", ["services:read", "tools:execute"], access.api_resource)

    async def request(value):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://fixture"
        ) as client:
            return await client.request(
                value.method, str(value.url), content=value.content, headers=dict(value.headers)
            )

    def dispatch(value):
        response = asyncio.run(request(value))
        # Advance one real worker step at the transport boundary, avoiding sleeps
        # and background threads while retaining the actual queued response.
        if (
            value.method == "POST"
            and value.url.path.endswith("/jobs")
            and response.status_code < 300
        ):
            host.worker.run_once(limit=1)
        return httpx.Response(
            response.status_code, content=response.content, headers=response.headers
        )

    client = GeoNeMoClient(
        "http://fixture", token=token, client=httpx.Client(transport=httpx.MockTransport(dispatch))
    )
    return SimpleNamespace(client=client, host=host, mode=mode, encoder=encoder, space=space)


def check(f):
    client, host = f.client, f.host
    source = client.retrieval.resolve_source(
        SourceResolve(authority="catalog", collection=COLLECTION, source_id="scene")
    )
    metadata = json.loads(source.source.metadata_json)
    assert datetime.fromisoformat(metadata["acquired_start"]) == ACQUIRED
    assert datetime.fromisoformat(metadata["acquired_end"]) == ACQUIRED
    assert (
        "/private/" not in source.model_dump_json()
        and "provider_token" not in source.model_dump_json()
    )
    with_error = False
    try:
        client.retrieval.corpus("ci-missing")
    except ServicesNotFoundError:
        with_error = True
    assert with_error, "missing corpus must return 404 through the SDK"
    host.lifecycle.create_corpus("ci-legacy")
    with host.lifecycle.registry.transaction("ci-legacy") as tx:
        tx.delete("ci-legacy", "dataset", "visibility")
    try:
        client.retrieval.corpus("ci-legacy")
    except ServicesClientError as exc:
        assert exc.status_code == 403
    else:
        raise AssertionError("legacy corpus must retain authorization denial")
    setup = client.embeddings.save_setup(
        {"name": "Production Clay canary", "embedding": {"profile_id": "ci-clay"}}
    )
    index_source = client.retrieval.resolve_source(
        SourceResolve(authority="catalog", collection=COLLECTION, source_id="index")
    )
    client.retrieval.create_corpus(CorpusCreate(id="ci-published", sources=[index_source.source]))
    job = client.retrieval.submit(
        "ci-published",
        RetrievalJobCreate(
            source_key=index_source.source_key,
            space_id=f.space.id,
            execution_setup_id=setup.id,
            idempotency_key="index",
        ),
    )
    assert client.retrieval.job("ci-published", job.id).state == "completed"
    # The published-index canary requires an independently known inventory.
    # This fixture has exactly ten synthetic representations.
    with host.lifecycle.registry.transaction("ci-published") as tx:
        corpus = tx.get("ci-published", "corpus", "ci-published")
        corpus["counts"]["expected_vectors"] = 10
        tx.put("ci-published", "corpus", "ci-published", corpus)
    f.mode["index_enabled"] = False
    # Real canary orchestration and both search modes. Replacing only its wait
    # clock is done by the caller, never by production canary code.
    report = canary.verify(client, COLLECTION, "scene", search_corpus="ci-published", timeout=10)
    original = report["model_original"]
    assert original["job_state"] == "completed" and original["job_stage"] == "persisted"
    calls = f.encoder.calls
    assert (
        canary.verify_model(client, COLLECTION, "scene", client.retrieval.contracts(), timeout=10)
        == original
    )
    assert f.encoder.calls == calls, "replay must not encode twice"
    assert host.lifecycle.corpus(original["corpus_id"])["manifest_id"] is None
    # Ordinary jobs still require index admission: never silently treat paused
    # work as completion or convert every job into an originals-only job.
    ordinary = client.retrieval.submit(
        original["corpus_id"],
        RetrievalJobCreate(
            source_key=source.source_key,
            space_id=f.space.id,
            execution_setup_id=setup.id,
            idempotency_key="index-disabled",
        ),
    )
    paused = client.retrieval.job(original["corpus_id"], ordinary.id)
    assert (
        paused.state == "paused" and paused.error == "DISABLED_CAPABILITY" and paused.artifact_ids
    )
    try:
        canary.wait_originals(client, original["corpus_id"], paused, 0)
    except RuntimeError as exc:
        assert str(exc) == "model_job_failed"
    else:
        raise AssertionError("canary hid a failed job behind retained originals")
    return {
        "status": "passed",
        "database_api_sdk": True,
        "canary_orchestration": True,
        "model_gpu_qualified": False,
        "synthetic_records": 2,
    }


def main():
    if os.environ.get("GEONEMO_ENVIRONMENT_IDENTITY") != "isolated-development":
        raise RuntimeError("contract fixture requires isolated development identity")
    settings = Settings()
    catalog = PostgresSpatialCatalog(settings.resolve_catalog_database_url(), collection=COLLECTION)
    catalog.upsert_many(records())  # Existing smoke migrations; missing DB/schema is a failure.
    row = catalog.get_records(["scene"])[0]
    assert isinstance(row.payload["acquired_start"], datetime)
    assert row.payload["nested"] == {"null": None, "values": [1, True]}
    registry = PostgresRegistry(settings.resolve_tools_database_url())
    with TemporaryDirectory(prefix="retrieval-contract-") as directory:
        f = fixture(registry, catalog, Path(directory))
        try:
            # Dispatch advances a bounded worker step; polling needs no wall-clock wait.
            canary.time = SimpleNamespace(monotonic=iter(range(100)).__next__, sleep=lambda _: None)
            print(json.dumps(check(f)))
        finally:
            f.client.close()


if __name__ == "__main__":
    main()
