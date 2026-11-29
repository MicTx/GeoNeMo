# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hosted agents reach shared retrieval with workload credentials this part checks.

Moved from the toolkit's retrieval workload and resolution tests: the toolkit refuses
workload (deployment) credentials unless a part checks them, and this part checks them
against the deployment in the agent store.
"""

import asyncio
from dataclasses import asdict
from types import SimpleNamespace

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from geonemo.client import GeoNeMoClient
from geonemo.knowledge.embedding_retrieval.sources import GkbSources
from geonemo.knowledge.embedding_retrieval.workload import TOOLS
from geonemo.mcp.retrieval import TOOL_NAMES
from geonemo.mcp.scope import ToolScope
from geonemo.mcp.server import create_server
from mcp_fixtures import catalog as skills_fixture
from test_embedding_profiles import system as system_fixture
from test_embedding_retrieval_api import api as api_fixture
from test_embedding_retrieval_api import setup as setup_fixture
from test_embedding_retrieval_catalog import catalog_product as product_fixture
from test_embedding_retrieval_models import configured
from test_embedding_retrieval_resolution import sdk_for
from test_embedding_retrieval_workload import deployment

api, setup, catalog_product, catalog = api_fixture, setup_fixture, product_fixture, skills_fixture
system = system_fixture


def _admitted_by_this_service(runtime, deployed):
    """The toolkit asks this service about the deployment, in process (decision P212)."""
    from geonemo.reference.orchestration.agent_service.orchestration import StoreOrchestration

    runtime.agent_store = SimpleNamespace(
        get_deployment=lambda _: deployed, instance_for_deployment=lambda _: None
    )
    runtime.orchestration = StoreOrchestration(runtime)


def test_scoped_mcp_uses_sdk_api_and_deployments_cannot_control_each_others_jobs(
    api, setup, catalog
):
    assert TOOL_NAMES == TOOLS
    client, runtime, profile, _, _ = api
    _, source, recipe, space, _, _, _, _, _, pipeline = setup
    _admitted_by_this_service(runtime, deployment())
    grant = {"project_id": "default", "collections": [], "tools": sorted(TOOLS)}
    tokens = [
        runtime.access.issue(
            "alice",
            ["services:read", "tools:execute"],
            runtime.access.api_resource,
            deployment_id=name,
            grant=grant,
        )[0]
        for name in ("hosted-a", "hosted-b")
    ]
    observed = []

    def factory():
        def dispatch(request):
            observed.append((request.method, request.url.path))
            response = client.request(
                request.method,
                str(request.url),
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(
                response.status_code, content=response.content, headers=dict(response.headers)
            )

        return GeoNeMoClient(
            "http://testserver",
            token=tokens[0],
            client=httpx.Client(transport=httpx.MockTransport(dispatch)),
        )

    scope = ToolScope(
        services_endpoint="http://testserver", instance_id="hosted-a", allowed_tools=TOOLS
    )
    server = create_server(
        catalog=catalog, scope=scope, client_factory=factory, thread_client_calls=False
    )

    async def call(name, arguments):
        result = await server.call_tool(name, arguments)
        assert not result.is_error, result
        return result.structured_content

    async def exercise():
        await call("retrieval_contracts", {})
        await call("retrieval_create_corpus", {"corpus_id": "fixed", "sources": [asdict(source)]})
        await call("retrieval_corpus", {"corpus_id": "fixed"})
        corpora = await call("retrieval_list_corpora", {"limit": 50})
        assert "fixed" in {item["id"] for item in corpora["items"]}
        sources_page = await call("retrieval_list_sources", {"corpus_id": "fixed"})
        assert sources_page["items"][0]["source_key"] == source.key
        job = await call(
            "retrieval_submit",
            {
                "corpus_id": "fixed",
                "source_key": source.key,
                "space_id": space.id,
                "request_id": "image-1",
            },
        )
        await call(
            "retrieval_job_action",
            {
                "corpus_id": "fixed",
                "job_id": job["id"],
                "request": {"action": "pause"},
            },
        )
        await call(
            "retrieval_job_action",
            {
                "corpus_id": "fixed",
                "job_id": job["id"],
                "request": {"action": "resume"},
            },
        )
        assert pipeline.run("fixed", job["id"], recipe, space)["state"] == "completed"
        assert (await call("retrieval_job", {"corpus_id": "fixed", "job_id": job["id"]}))[
            "state"
        ] == "completed"
        mine = await call("retrieval_list_jobs", {"corpus_id": "fixed"})
        assert [item["id"] for item in mine["items"]] == [job["id"]]
        artifacts_page = await call(
            "retrieval_list_artifacts", {"corpus_id": "fixed", "source_key": source.key}
        )
        assert artifacts_page["items"] and "values" not in artifacts_page["items"][0]
        denied = client.get(
            f"/v1/retrieval/corpora/fixed/jobs/{job['id']}",
            headers={"Authorization": "Bearer " + tokens[1]},
        )
        assert denied.status_code == 404
        query = {
            "corpus_id": "fixed",
            "profile_id": profile.id,
            "queries": {space.id: {"kind": "vector", "values": [1.0] + [0.0] * 7}},
        }
        found = await call("retrieval_search", {"request": query})
        artifact_id = found["items"][0]["matches"][0]["artifact_id"]
        artifact = await call(
            "retrieval_artifact", {"corpus_id": "fixed", "artifact_id": artifact_id}
        )
        assert artifact["space_id"] == space.id
        await call("retrieval_snapshot", {"corpus_id": "fixed", "profile_id": profile.id})
        with pytest.raises(ToolError, match="fixed at deployment"):
            await server.call_tool(
                "retrieval_search", {"request": query | {"execution_setup_id": "another-setup"}}
            )

    asyncio.run(exercise())
    assert ("POST", "/v1/retrieval/search") in observed


def test_hosted_resolution_obeys_tool_collection_and_canonical_project_scope(
    api, catalog_product, catalog
):
    client, runtime, _, _, _ = api
    products, record, _, _ = catalog_product
    runtime.retrieval_service.reader.sources["catalog"] = products
    artifact = SimpleNamespace(
        artifact_id="document", content_hash="a" * 64, metadata={"project_id": "default"}
    )
    runtime.retrieval_service.reader.sources["gkb"] = GkbSources(
        SimpleNamespace(get=lambda _: artifact), allowed=lambda _: True
    )
    _admitted_by_this_service(runtime, deployment())
    grant = {"project_id": "default", "collections": ["images"], "tools": sorted(TOOL_NAMES)}
    token, _ = runtime.access.issue(
        "alice",
        ["services:read", "tools:execute"],
        runtime.access.api_resource,
        deployment_id="hosted",
        grant=grant,
    )
    server = create_server(
        catalog=catalog,
        scope=ToolScope(
            services_endpoint="http://testserver",
            instance_id="hosted",
            allowed_collections=("images",),
            allowed_tools=TOOL_NAMES,
        ),
        client_factory=lambda: sdk_for(client, token),
        thread_client_calls=False,
    )

    async def exercise():
        resolved = await server.call_tool(
            "retrieval_resolve_source",
            {
                "request": {
                    "authority": "catalog",
                    "collection": "images",
                    "source_id": record.id,
                }
            },
        )
        assert not resolved.is_error
        source = resolved.structured_content
        assert source["source_key"] == products.source("images", record.id).key
        corpus = await server.call_tool(
            "retrieval_create_corpus",
            {
                "corpus_id": "from-mcp",
                "sources": [source["source"]],
            },
        )
        assert not corpus.is_error
        with pytest.raises(ToolError, match="outside the deployment scope"):
            await server.call_tool(
                "retrieval_resolve_source",
                {
                    "request": {
                        "authority": "catalog",
                        "collection": "other",
                        "source_id": record.id,
                    }
                },
            )

    asyncio.run(exercise())
    headers = {"Authorization": "Bearer " + token}
    url = "/v1/retrieval/sources/resolve"
    original = products.source
    products.source = lambda *_: pytest.fail("out-of-scope lookup accessed catalog")
    assert (
        client.post(
            url,
            headers=headers,
            json={
                "authority": "catalog",
                "collection": "other",
                "source_id": record.id,
            },
        ).status_code
        == 403
    )
    products.source = original
    assert (
        client.post(
            url,
            headers=headers,
            json={
                "authority": "gkb",
                "source_id": "document",
            },
        ).status_code
        == 200
    )
    artifact.metadata["project_id"] = "other"
    denied = client.post(url, headers=headers, json={"authority": "gkb", "source_id": "document"})
    assert denied.status_code == 403 and "content_hash" not in denied.text
    no_tool, _ = runtime.access.issue(
        "alice",
        ["services:read"],
        runtime.access.api_resource,
        deployment_id="hosted",
        grant=grant | {"tools": ["retrieval_contracts"]},
    )
    assert (
        client.post(
            url,
            headers={"Authorization": "Bearer " + no_tool},
            json={
                "authority": "gkb",
                "source_id": "document",
            },
        ).status_code
        == 403
    )


def test_runtime_admits_remote_workload_without_local_gpu_pool(system, monkeypatch):
    from pathlib import Path

    from geonemo.core import parts
    from geonemo.core.access.security import Principal
    from geonemo.knowledge.embedding_retrieval.providers import ProviderBindings
    from geonemo.knowledge.embedding_service import EmbeddingService

    _, space, _, _, connection_id = configured(system)
    binding = system.embedding.snapshot(
        system.alice, {"profile_id": "demo", "connection_id": connection_id}
    )
    runtime = SimpleNamespace(
        # The deployment names its profile file (rule R3); from_file is replaced below.
        settings=system.settings.model_copy(
            update={"gpu_pool_uuids": "", "embedding_models_file": Path("profiles.yaml")}
        ),
        inference_gateways=system.inference,
        knowledge_sink=SimpleNamespace(),
        knowledge_reader=SimpleNamespace(),
    )
    _admitted_by_this_service(runtime, deployment(binding))
    monkeypatch.setattr(EmbeddingService, "from_file", lambda *_: system.embedding)
    # Knowledge attaches embedding hosting with the deployment bindings from the
    # orchestration port, and tools its GPU control, at the "embeddings" stage (P131, P214).
    parts.load_parts(("geonemo.reference.orchestration.agent_service.part",)).attach(
        runtime, "embeddings"
    )
    bindings = ProviderBindings(runtime.embedding_service, {space.id: "demo"})
    principal = Principal("alice", frozenset({"tools:execute"}), "remote-deployment")
    grant = bindings.grant(principal, "deployment", space)
    with bindings.admission(grant, space.id, "encode"):
        assert bindings.bound(space).embed_text(["remote query"], is_query=True) == [[1, 2, 3]]
    assert not getattr(runtime.embedding_service, "gpu_control", None)
