# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make the MCP calls an agent makes for one question, and print each call and result.

Run it against the local stack (docs/deploy/local-stack.md) from the repository root:

    .venv/bin/python docs/examples/mcp_tour.py

The question: which seeded satellite scene near San Francisco has the least cloud? Record
the answer as a finding. The tutorial page (docs/get-started/tutorial.md) shows the
output.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from geonemo.client import ArtifactDraft, EvidenceRef, Source

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8201/mcp"
# The local stack runs without sign-in, but the MCP endpoint still expects a bearer token;
# any value is accepted there. Use a real MCP token against any other server.
TOKEN = sys.argv[2] if len(sys.argv) > 2 else "local"
COLLECTION = "preview-imagery"


async def call(session: ClientSession, name: str, arguments: dict) -> dict:
    print(f"\n> {name} {json.dumps(arguments)}")
    result = await session.call_tool(name, arguments)
    if result.is_error:
        raise SystemExit(f"{name} failed: {result.content}")
    print(json.dumps(result.structured_content, indent=2, default=str))
    return result.structured_content


async def main() -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=60) as http,
        streamable_http_client(URL, http_client=http) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tools = await session.list_tools()
        print(f"{len(tools.tools)} tools")

        await call(session, "catalog_list_collections", {})
        found = await call(
            session,
            "catalog_search",
            {
                "collection": COLLECTION,
                "bbox": [-122.6, 37.6, -122.0, 37.9],
                "filters": {"platform": "fixture-sat"},
                "limit": 5,
            },
        )
        # The agent's own step: pick the scene with the least cloud.
        best = min(found["items"], key=lambda hit: hit["metadata"]["cloud_cover"])["id"]
        record = await call(
            session, "catalog_get_record", {"collection": COLLECTION, "record_id": best}
        )

        # A fixed ID and time make the draft identical on every run, so a rerun with the
        # same idempotency key returns the first receipt with "duplicate": true.
        draft = ArtifactDraft(
            artifact_id="gkb_01JMCPT0RS0000000000000001",
            created_at=datetime(2026, 8, 3, tzinfo=UTC),
            kind="observation",
            title=f"Clear scene {best}",
            summary="The clearest seeded scene near San Francisco.",
            source=Source(name="mcp-tour", version="1"),
            confidence=0.9,
            finding=(
                f"{best} has {record['metadata']['cloud_cover']}% cloud cover, "
                "the lowest of the scenes inside the search box."
            ),
            evidence=[EvidenceRef(uri=f"catalog://{COLLECTION}/{best}")],
            limitations=["Synthetic development fixture."],
            project_id="default",
        )
        published = await call(
            session,
            "gkb_publish",
            {
                "markdown": draft.render(),
                "idempotency_key": f"mcp-tour-v1-{best}",
                "publication_requested": True,
            },
        )
        artifact_id = published["receipt"]["artifact_id"]
        await call(session, "gkb_get_artifact", {"artifact_id": artifact_id})


if __name__ == "__main__":
    asyncio.run(main())
