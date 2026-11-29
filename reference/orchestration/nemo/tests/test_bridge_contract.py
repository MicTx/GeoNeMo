# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent bridge's MCP tools match the catalog pinned in contracts/."""

import asyncio
import json
import os
from pathlib import Path

from test_bridge import AGENTS, _bridge

from geonemo_agents.mcp_server import create_mcp_server

CONTRACT = Path(__file__).parents[1] / "contracts" / "bridge-tools-v1.json"
UPDATE = "GEONEMO_UPDATE_BRIDGE_CONTRACT"


def _catalog(skills_root: Path) -> dict:
    roles = {}
    for name in sorted(AGENTS):
        bridge, _ = _bridge(skills_root, name)
        tools = asyncio.run(create_mcp_server(bridge).list_tools())
        roles[name] = {tool.name: tool.inputSchema for tool in tools}
    return {"schema_version": "geonemo-agent-bridge-tools/v1", "roles": roles}


def test_bridge_tools_match_the_pinned_contract(skills_root) -> None:
    current = _catalog(skills_root)
    if os.environ.get(UPDATE) == "1":
        CONTRACT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    pinned = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert current == pinned, f"bridge tools changed; if intended, rerun with {UPDATE}=1"
