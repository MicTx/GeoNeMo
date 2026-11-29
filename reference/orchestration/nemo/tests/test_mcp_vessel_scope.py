# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The advertised vessel call shape must match the creation-time work mode."""

import asyncio
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from geonemo_agents.mcp_server import create_mcp_server


class VesselBridge:
    def __init__(self, managed):
        self.scope = SimpleNamespace(
            collections=("scenes",),
            agent_name="observer",
            workflow_id="workflow" if managed else None,
        )
        self.tools = {
            "sentinel_1_vessel_detection_start",
            "sentinel_2_vessel_detection_start",
            "ship_finding_publish",
        }
        self.calls = []

    async def sentinel_1_vessel_detection_start(
        self,
        collection: str,
        record_id: str,
        work_id: str | None = None,
        assignment_token: str | None = None,
    ) -> dict:
        self.calls.append(("sentinel-1", collection, record_id, work_id, assignment_token))
        return {"id": "detector-run"}

    async def sentinel_2_vessel_detection_start(
        self,
        collection: str,
        record_id: str,
        work_id: str | None = None,
        assignment_token: str | None = None,
    ) -> dict:
        self.calls.append(("sentinel-2", collection, record_id, work_id, assignment_token))
        return {"id": "detector-run"}

    async def ship_finding_publish(
        self,
        run_id: str,
        publication_requested: bool = False,
        work_id: str | None = None,
        assignment_token: str | None = None,
    ) -> dict:
        self.calls.append(("publish", run_id, publication_requested, work_id, assignment_token))
        if not publication_requested:
            raise PermissionError("explicit publication required")
        return {"artifact_id": "saved-finding"}


@pytest.mark.parametrize("managed", [False, True])
def test_vessel_schemas_advertise_only_applicable_scope_arguments(managed):
    bridge = VesselBridge(managed)

    async def exercise():
        server = create_mcp_server(bridge)
        tools = {tool.name: tool for tool in await server.list_tools()}
        assert set(tools) == bridge.tools
        managed_fields = {"work_id", "assignment_token"} if managed else set()
        for name in bridge.tools:
            ordinary = (
                {"run_id", "publication_requested"}
                if name == "ship_finding_publish"
                else {"collection", "record_id"}
            )
            assert set(tools[name].inputSchema["properties"]) == ordinary | managed_fields
        for sensor in ("sentinel_1", "sentinel_2"):
            arguments = {"collection": "scenes", "record_id": "opaque-record"}
            if managed:
                arguments.update(work_id="work", assignment_token="assigned-token")
            await server.call_tool(sensor + "_vessel_detection_start", arguments)
        arguments = {"run_id": "detector-run", "publication_requested": True}
        if managed:
            arguments.update(work_id="work", assignment_token="assigned-token")
        await server.call_tool("ship_finding_publish", arguments)

    asyncio.run(exercise())
    work, token = ("work", "assigned-token") if managed else (None, None)
    assert bridge.calls == [
        ("sentinel-1", "scenes", "opaque-record", work, token),
        ("sentinel-2", "scenes", "opaque-record", work, token),
        ("publish", "detector-run", True, work, token),
    ]


def test_interactive_schema_keeps_publication_opt_in():
    bridge = VesselBridge(False)

    async def exercise():
        server = create_mcp_server(bridge)
        with pytest.raises(ToolError, match="explicit publication required"):
            await server.call_tool("ship_finding_publish", {"run_id": "detector-run"})

    asyncio.run(exercise())
    assert bridge.calls == [("publish", "detector-run", False, None, None)]


def test_regional_tools_derive_source_and_run_from_durable_work():
    class RegionalBridge(VesselBridge):
        def __init__(self):
            super().__init__(True)
            self.tools = {
                "regional_discover",
                "sentinel_2_vessel_detection_start",
                "ship_finding_publish",
            }

        async def regional_discover(self, assignment_token: str) -> dict:
            return {"status": "page_admitted"}

        async def _managed_work(self, work_id, stage):
            assert work_id == "work" and stage in {"start_detection", "publish_finding"}
            return {
                "collection": "scenes",
                "record_id": "authoritative-source",
                "run_id": "authoritative-run",
            }

    bridge = RegionalBridge()

    async def exercise():
        server = create_mcp_server(bridge)
        tools = {tool.name: tool for tool in await server.list_tools()}
        assert set(tools["regional_discover"].inputSchema["properties"]) == {"assignment_token"}
        for name in ("sentinel_2_vessel_detection_start", "ship_finding_publish"):
            assert set(tools[name].inputSchema["properties"]) == {"work_id", "assignment_token"}
            await server.call_tool(name, {"work_id": "work", "assignment_token": "token"})

    asyncio.run(exercise())
    assert bridge.calls == [
        ("sentinel-2", "scenes", "authoritative-source", "work", "token"),
        ("publish", "authoritative-run", True, "work", "token"),
    ]
