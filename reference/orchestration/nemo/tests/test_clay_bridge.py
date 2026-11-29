# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only named, role-approved shared retrieval tools expose embedding artifacts."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import TEST_COMMIT

from geonemo_agents.bridge import BridgeScope, GeoNemoBridge
from geonemo_agents.mcp_server import create_mcp_server
from geonemo_agents.native import SUPPORTED_TOOLS, load_native_agent
from geonemo_agents.retrieval import functions
from geonemo_agents.services import ServicesAdapter
from geonemo_agents.skills import SkillCatalog


@pytest.mark.parametrize("name", ["clay_embed_sentinel2", "clay_get_embeddings", "clay_search"])
def test_retired_clay_tools_cannot_be_added_to_native_scope(name):
    assert name not in SUPPORTED_TOOLS
    with pytest.raises(ValueError):
        BridgeScope(
            project_id="fixed-project",
            collections=("allowed",),
            allowed_tools=(name,),
            skills=("geonemo-imagery-discovery",),
            run_id="run",
            skills_commit=TEST_COMMIT,
            agent_name="fixture",
            agent_revision="revision",
        )
    assert not hasattr(GeoNemoBridge, name)
    assert not hasattr(ServicesAdapter, "clay_embed")
    assert not hasattr(ServicesAdapter, "clay_get")


def test_role_approved_artifact_read_preserves_originals_and_fixed_project(skills_root):
    calls = []
    original = {"artifact_id": "original", "values": [1.0] * 1024, "space_id": "clay-space"}

    async def retrieval(project_id, operation, *args, **kwargs):
        calls.append((project_id, operation, args, kwargs))
        return original

    bridge = GeoNemoBridge(
        scope=BridgeScope(
            project_id="fixed-project",
            collections=("allowed",),
            allowed_tools=("retrieval_artifact",),
            skills=("geonemo-imagery-discovery",),
            run_id="run",
            skills_commit=TEST_COMMIT,
            agent_name="retrieval-fixture",
            agent_revision="revision",
        ),
        catalog=SkillCatalog(skills_root, TEST_COMMIT),
        scripts=SimpleNamespace(),
        services=SimpleNamespace(retrieval=retrieval),
        provider=None,
        max_media_bytes=1024,
    )

    async def exercise():
        tools = await create_mcp_server(bridge).list_tools()
        assert {tool.name for tool in tools} == {"retrieval_artifact"}
        approved = functions(bridge)
        assert await approved["retrieval_artifact"]("corpus", "original") is original
        with pytest.raises(PermissionError):
            await approved["retrieval_contracts"]()
        assert calls == [
            ("fixed-project", "artifact", ("corpus", "original"), {"require_current": False})
        ]

    asyncio.run(exercise())


def test_clay_encoder_example_uses_only_narrow_shared_retrieval_tools():
    root = Path(__file__).parents[2] / "templates/examples/clay-embedding-demo"
    spec = load_native_agent(root)
    assert set(spec.allowed_tools) == {
        "retrieval_contracts",
        "retrieval_resolve_source",
        "retrieval_create_corpus",
        "retrieval_submit",
        "retrieval_job",
        "retrieval_artifact",
    }
