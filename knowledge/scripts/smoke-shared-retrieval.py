#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disposable CI API/SDK + PostgreSQL recovery; Exact is an offline oracle only."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict

import httpx

from geonemo.client import GeoNeMoClient
from geonemo.client.retrieval import CorpusCreate, RetrievalJobCreate, RetrievalSearch
from geonemo.core.api.app import create_app
from geonemo.core.runtime import ServiceRuntime
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import EmbeddingSpace, Recipe
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.host import RetrievalHost
from geonemo.knowledge.embedding_retrieval.pipeline import artifact_ref
from geonemo.knowledge.embedding_retrieval.providers import ProviderBindings
from geonemo.knowledge.embedding_retrieval.reference import MemorySources, TextChunks
from geonemo.knowledge.embedding_retrieval.registry import PostgresRegistry
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile

CORPUS = "ci-shared-retrieval"


def compose(runtime, *, no_provider=False):
    profile = runtime.embedding_service.profile("local-fixture")
    assert (
        profile.dimension == 8 and profile.model_identity == "geonemo/synthetic-embedding-fixture"
    )
    recipe = Recipe("text-chunks", "ci-offline-v1", "text/plain", "text/utf8-v1")
    space = EmbeddingSpace(profile.model_identity, profile.model_revision, recipe.id, 8)
    bindings = ProviderBindings(runtime.embedding_service, {space.id: profile.id})

    class TransportFixture:
        def encode(self, inputs, selected, *, role):
            assert not no_provider, "retained recovery repeated model transport"
            return bindings.bound(selected).embed_text(
                [item.value.decode("utf-8") for item in inputs], is_query=role == "query"
            )

    sources = MemorySources()
    source = sources.add("gkb", "ci-synthetic", b"Synthetic CI shared retrieval source.")
    registry = PostgresRegistry(runtime.settings.resolve_tools_database_url())
    artifacts = FilesystemArtifacts(runtime.settings.state_root / "ci-shared-retrieval-originals")
    host = RetrievalHost(
        registry,
        artifacts,
        ExactIndex(),
        {"gkb": sources},
        [recipe],
        [space],
        [RetrievalProfile((space.id,))],
        {recipe.preparer: TextChunks()},
        {space.id: TransportFixture()},
        authorize=lambda *args: None,
        execution_grant=bindings.grant,
        admit=bindings.job_admit,
        query_admit=bindings.query_admit,
        maintenance_admit=bindings.maintenance_admit,
    )
    bindings.validate_job = host.validate_job
    runtime.retrieval_service = host.service
    return host, source, space


def sdk(runtime):
    app = create_app(runtime=runtime)
    app.state.runtime = runtime

    async def request(value):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://fixture"
        ) as client:
            return await client.request(
                value.method, str(value.url), content=value.content, headers=dict(value.headers)
            )

    def dispatch(value):
        response = asyncio.run(request(value))
        return httpx.Response(
            response.status_code, content=response.content, headers=response.headers
        )

    return GeoNeMoClient(
        "http://fixture", client=httpx.Client(transport=httpx.MockTransport(dispatch))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    # This fixture is never accepted on the production identity or outside the
    # isolated CI Compose plane. It does not qualify a model or GPU index.
    assert os.environ.get("GEONEMO_ENVIRONMENT_IDENTITY") == "isolated-development"
    if args.prepare:
        PostgresRegistry(os.environ["GEONEMO_TOOLS_MIGRATION_DATABASE_URL"]).migrate()
        print(json.dumps({"prepared": True, "backend": "postgres-registry"}))
        return
    runtime = ServiceRuntime.from_environment()
    try:
        assert not runtime.settings.auth_enabled
        host, source, space = compose(runtime, no_provider=args.verify_existing)
        client = sdk(runtime)
        if args.verify_existing:
            previous = json.load(sys.stdin)
            job = client.retrieval.job(CORPUS, previous["job_id"])
            assert job.state == "completed" and job.artifact_ids == previous["artifact_ids"]
            generation_id = host.lifecycle.job(CORPUS, job.id)["receipts"]["generation_id"]
            with host.lifecycle.registry.transaction(CORPUS) as tx:
                raw = tx.get(CORPUS, "generation", generation_id)
                refs = [
                    artifact_ref(tx.get(CORPUS, "artifact", key)) for key in raw["artifact_ids"]
                ]
            host.index.build(
                CORPUS, raw["membership_revision"], space, refs, host.service.artifacts
            )
        else:
            setup = client.embeddings.save_setup(
                {"name": "CI shared fixture", "embedding": {"profile_id": "local-fixture"}}
            )
            client.retrieval.create_corpus(CorpusCreate(id=CORPUS, sources=[asdict(source)]))
            body = RetrievalJobCreate(
                source_key=source.key,
                space_id=space.id,
                execution_setup_id=setup.id,
                idempotency_key="ci-shared-request",
            )
            job = client.retrieval.submit(CORPUS, body)
            assert client.retrieval.submit(CORPUS, body).id == job.id
            host.index.ready = lambda generation: False
            host.run_once(build_indexes=False)
            persisted = host.lifecycle.job(CORPUS, job.id)
            assert persisted["state"] == "queued" and persisted["stage"] == "persisted"
            assert client.retrieval.artifact(
                CORPUS, persisted["receipts"]["artifacts"][0]["id"]
            ).values
            host, _, space = compose(runtime, no_provider=True)
            host.run_once()
            job = client.retrieval.job(CORPUS, job.id)
            assert job.state == "completed"
        original = client.retrieval.artifact(CORPUS, job.artifact_ids[0], require_current=True)
        assert len(original.values) == 8
        profile = next(iter(host.service.profiles))
        found = client.retrieval.search(
            RetrievalSearch(
                corpus_id=CORPUS,
                profile_id=profile,
                queries={space.id: {"kind": "artifact", "artifact_id": job.artifact_ids[0]}},
                require_current=True,
                limit=1,
            )
        )
        assert found.items and not found.partial and found.coverage["missing_source_spaces"] == 0
        print(
            json.dumps(
                {
                    "status": "passed",
                    "backend": "exact-offline-oracle",
                    "gpu_index_qualified": False,
                    "model": "synthetic-local-transport",
                    "postgres_recovery": True,
                    "job_id": job.id,
                    "artifact_ids": job.artifact_ids,
                    "vector_digest": original.vector_digest,
                }
            )
        )
        client.close()
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
