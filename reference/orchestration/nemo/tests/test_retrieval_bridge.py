# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The native MCP bridge delegates retrieval to the pinned portable client."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from conftest import TEST_COMMIT
from geonemo_services_client import GeoNemoServicesClient
from geonemo_services_client.retrieval import RetrievalJobAction, RetrievalSearch, SourceResolve

from geonemo_agents.bridge import BridgeScope, GeoNemoBridge
from geonemo_agents.mcp_server import create_mcp_server
from geonemo_agents.retrieval import TOOLS, functions
from geonemo_agents.services import ServicesAdapter
from geonemo_agents.skills import SkillCatalog


def test_native_retrieval_uses_sdk_and_creation_time_scope(skills_root, monkeypatch):
    calls = []
    monkeypatch.setenv("GEONEMO_SERVICES_TOKEN", "workload-fixture-token")
    source = {
        "authority": "catalog",
        "source_id": '["allowed","record"]',
        "revision": "a" * 64,
        "media_type": "image/png",
        "metadata_json": "{}",
    }
    corpus = {
        "id": "images",
        "maintained": False,
        "automatic": False,
        "revision": 1,
        "source_watermark": None,
        "manifest_id": None,
        "counts": {"sources": 1},
    }
    job = {
        "id": "job",
        "corpus_id": "images",
        "state": "queued",
        "stage": "persisted",
        "artifact_ids": ["vector"],
    }

    def request(request):
        body = json.loads(request.content) if request.content else None
        calls.append((request.url.path, body))
        assert request.headers["X-GeoNemo-Project-ID"] == "fixed-project"
        assert request.headers["Authorization"] == "Bearer workload-fixture-token"
        path = request.url.path
        if path.endswith("/contracts"):
            response = {"spaces": [], "recipes": [], "profiles": []}
        elif path.endswith("/sources/resolve"):
            response = {
                "source_key": "source",
                "source": source
                | {
                    "authority": body["authority"],
                    "source_id": json.dumps([body["collection"], body["source_id"]]),
                },
            }
        elif path.endswith("/search"):
            assert body["execution_setup_id"] == "deployment"
            response = {
                "items": [],
                "profile_id": "profile",
                "manifest_id": None,
                "snapshot_id": None,
                "historical": False,
                "membership_revision": 1,
                "source_watermark": None,
                "coverage": {},
                "partial": True,
                "truncated": False,
                "fusion": "reciprocal_rank_fusion",
            }
        elif "/artifacts/" in path:
            response = {
                "artifact_id": "vector",
                "representation_id": "representation",
                "source": source,
                "recipe_id": "recipe",
                "space_id": "space",
                "locator": {},
                "vector_digest": "b" * 64,
                "dtype": "float32",
                "values": [1.0, 2.0],
            }
        elif path.endswith("/snapshots"):
            response = {"snapshot_id": "snapshot"}
        elif request.method == "GET" and path.endswith("/corpora"):
            assert dict(request.url.params) == {"limit": "1", "after": "cursor"}
            response = {"items": [corpus], "next_after": "next"}
        elif path.endswith("/sources"):
            response = {"items": [{"source_key": "source", "source": source}]}
        elif path.endswith("/artifacts"):
            assert request.url.params["source_key"] == "source"
            response = {
                "items": [
                    {
                        "artifact_id": "vector",
                        "representation_id": "representation",
                        "source": source,
                        "recipe_id": "recipe",
                        "space_id": "space",
                        "locator": {},
                        "vector_digest": "b" * 64,
                        "dtype": "float32",
                    }
                ]
            }
        elif request.method == "GET" and path.endswith("/jobs"):
            response = {"items": [job]}
        elif "/jobs" in path:
            response = job
        else:
            response = corpus
        return httpx.Response(200, json=response)

    def client_factory(url, **kwargs):
        return GeoNemoServicesClient(
            url, **kwargs, client=httpx.Client(transport=httpx.MockTransport(request))
        )

    services = ServicesAdapter(
        "http://fixture", timeout_seconds=10, client_factory=client_factory
    )
    bridge = GeoNemoBridge(
        scope=BridgeScope(
            project_id="fixed-project",
            collections=("allowed",),
            datasets=("allowed-dataset",),
            allowed_tools=tuple(sorted(TOOLS)),
            skills=("geonemo-imagery-discovery",),
            run_id="run",
            skills_commit=TEST_COMMIT,
            agent_name="retrieval",
            agent_revision="revision",
        ),
        catalog=SkillCatalog(skills_root, TEST_COMMIT),
        scripts=SimpleNamespace(),
        services=services,
        provider=None,
        max_media_bytes=1024,
    )

    async def exercise():
        server = create_mcp_server(bridge)
        schemas = await server.list_tools()
        assert {tool.name for tool in schemas} == TOOLS
        assert (
            "execution_setup_id"
            not in next(t for t in schemas if t.name == "retrieval_submit").inputSchema[
                "properties"
            ]
        )
        result = await server.call_tool("retrieval_contracts", {})
        assert result is not None
        f = functions(bridge)
        page = await f["retrieval_list_corpora"](after="cursor", limit=1)
        assert page["items"][0]["id"] == "images" and page["next_after"] == "next"
        assert (await f["retrieval_list_sources"]("images"))["items"][0][
            "source_key"
        ] == "source"
        summary = (await f["retrieval_list_artifacts"]("images", source_key="source"))["items"][
            0
        ]
        assert summary["artifact_id"] == "vector" and "values" not in summary
        assert (await f["retrieval_list_jobs"]("images"))["items"][0]["id"] == "job"
        resolved = await f["retrieval_resolve_source"](
            SourceResolve(authority="catalog", collection="allowed", source_id="record")
        )
        assert resolved["source_key"] == "source"
        await f["retrieval_create_corpus"]("images", [resolved["source"]])
        dataset = await f["retrieval_resolve_source"](
            SourceResolve(
                authority="dataset", collection="allowed-dataset", source_id="part.parquet"
            )
        )
        await f["retrieval_create_corpus"]("dataset-images", [dataset["source"]])
        assert (await f["retrieval_corpus"]("images"))["revision"] == 1
        await f["retrieval_submit"]("images", "source", "space", "request")
        first = calls[-1][1]
        await f["retrieval_submit"]("images", "source", "space", "request")
        assert calls[-1][1] == first and first["execution_setup_id"] == "deployment"
        assert (await f["retrieval_job"]("images", "job"))["artifact_ids"] == ["vector"]
        await f["retrieval_job_action"]("images", "job", RetrievalJobAction(action="pause"))
        query = RetrievalSearch(
            corpus_id="images",
            profile_id="profile",
            queries={"space": {"kind": "text", "text": "forest"}},
        )
        assert (await f["retrieval_search"](query))["partial"]
        assert (await f["retrieval_artifact"]("images", "vector"))["values"] == [1.0, 2.0]
        assert (await f["retrieval_snapshot"]("images", "profile"))["snapshot_id"] == "snapshot"
        count = len(calls)
        with pytest.raises(PermissionError, match="dataset"):
            await f["retrieval_resolve_source"](
                SourceResolve(
                    authority="dataset", collection="allowed", source_id="part.parquet"
                )
            )
        with pytest.raises(PermissionError, match="dataset"):
            await f["retrieval_create_corpus"](
                "outside", [dataset["source"] | {"source_id": '["allowed","part.parquet"]'}]
            )
        with pytest.raises(ValueError, match="immutable server scope"):
            await f["retrieval_resolve_source"](
                SourceResolve(authority="catalog", collection="other", source_id="record")
            )
        with pytest.raises(ValueError, match="immutable server scope"):
            await f["retrieval_create_corpus"](
                "outside", [source | {"source_id": '["other","record"]'}]
            )
        with pytest.raises(PermissionError):
            await f["retrieval_search"](
                query.model_copy(update={"execution_setup_id": "other"})
            )
        with pytest.raises(ValueError):
            await services.retrieval("fixed-project", "delete_database")
        assert len(calls) == count
        bridge.tools = frozenset({"retrieval_contracts"})
        with pytest.raises(PermissionError):
            await f["retrieval_corpus"]("images")

    asyncio.run(exercise())
