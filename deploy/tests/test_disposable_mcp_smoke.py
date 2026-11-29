# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The disposable stack's external MCP smoke matches the MCP server it checks."""

from __future__ import annotations

import asyncio
import runpy
from pathlib import Path
from types import SimpleNamespace

from deploy_parts import listed, needs
from geonemo.mcp.catalog import EXPECTED_SKILLS
from geonemo.mcp.server import TOOL_NAMES

SMOKE = Path(__file__).resolve().parents[1] / "disposable/smoke-mcp.py"


# The smoke checks the disposable stack's MCP server, with its parts' tools and skills.
@needs(*listed("disposable"))
def test_external_smoke_inventory_matches_catalog() -> None:
    smoke = runpy.run_path(str(SMOKE))

    assert smoke["EXPECTED_SKILLS"] == EXPECTED_SKILLS
    assert smoke["EXPECTED_TOOLS"] == TOOL_NAMES


def test_external_smoke_exercises_catalog_pagination_and_exact_identity() -> None:
    smoke = runpy.run_path(str(SMOKE))

    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, object]]] = []

        async def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            if name == "catalog_list_collections":
                payload = {
                    "items": [
                        {
                            "name": "preview-imagery",
                            "record_count": 3,
                        }
                    ]
                }
            elif name == "catalog_search":
                offset = arguments.get("cursor")
                record_id = "preview-coast-002" if offset else "preview-coast-001"
                payload = {
                    "items": [
                        {
                            "id": record_id,
                            "collection": "preview-imagery",
                        }
                    ],
                    "next_cursor": None if offset else "second-page",
                    "total": 2,
                }
            else:
                payload = {
                    "id": arguments["record_id"],
                    "collection": "preview-imagery",
                    "metadata": {"platform": "fixture-sat"},
                }
            return SimpleNamespace(
                is_error=False,
                structured_content=payload,
                content=[],
            )

    client = FakeClient()
    asyncio.run(smoke["_exercise_catalog"](client))

    assert [name for name, _ in client.calls] == [
        "catalog_list_collections",
        "catalog_search",
        "catalog_search",
        "catalog_get_record",
    ]
    assert client.calls[1][1] == {
        "collection": "preview-imagery",
        "filters": {"platform": "fixture-sat"},
        "limit": 1,
    }
    assert client.calls[2][1]["cursor"] == "second-page"
    assert client.calls[3][1]["record_id"] == "preview-coast-001"
