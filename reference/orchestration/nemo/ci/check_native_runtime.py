#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks of the actual native module entrypoint and stateful MCP transport."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

from nemo_fabric_adapters.deepagents import adapter

from geonemo_agents import mcp_sessions

ENTRYPOINT_PROBE = """
import asyncio, importlib.util, os, runpy
from pathlib import Path
from types import SimpleNamespace
package = Path(importlib.util.find_spec("geonemo_agents").origin).parent
runpy.run_path(str(package.parent / "sitecustomize.py"))
from nemo_fabric_adapters.deepagents import adapter

def probe_main():
    assert adapter.DeepAgentsRuntime.invoke._geonemo_trace_context
    from nemo_relay import scope, llm, tools
    assert scope._native_push_scope._geonemo_trace_context
    assert llm._native_llm_call._geonemo_trace_context
    assert tools._native_tool_call._geonemo_trace_context
    spec = adapter.AgentMcpServerConfig(transport="stdio", url="geonemo-tools", env={})
    connection = adapter._mcp_connection("geonemo", spec)
    assert connection["env"]["GEONEMO_SERVICES_TOKEN"] == "offline-workload"
    assert connection["env"]["NVIDIA_API_KEY"] == "offline-provider"
    assert spec.env == {}
    model, name, destination = adapter.build_chat_model(SimpleNamespace(
        provider="openai-compatible", model="Exact/fixture", temperature=0.3,
        base_url="https://gateway.invalid/v1", api_key_env="NVIDIA_API_KEY",
    ))
    assert name == "Exact/fixture" and destination == "https://gateway.invalid/v1"
    assert model.request_timeout == 120 and model.max_retries == 2
    assert not model.http_client.follow_redirects
    assert not model.http_async_client.follow_redirects
    model.http_client.close()
    asyncio.run(model.http_async_client.aclose())
    print("native-entrypoint-verified")

adapter.main = probe_main
"""
STATE_SERVER = """
from mcp.server.fastmcp import FastMCP
server = FastMCP("offline-state-fixture")
state = {}

@server.tool()
def remember(value: str) -> str:
    state["fixture-id"] = value
    return "fixture-id"

@server.tool()
def recall(identity: str) -> str:
    return state.get(identity, "missing-state")

@server.tool()
def reject() -> str:
    raise ValueError("offline invalid filter")

server.run(transport="stdio")
"""


async def check_state(root: Path) -> None:
    command = root / "geonemo-tools"
    command.write_text(f"#!{sys.executable}\n" + STATE_SERVER)
    command.chmod(0o700)
    os.environ["PATH"] = f"{root}:{os.environ['PATH']}"
    spec = adapter.AgentMcpServerConfig(
        transport="stdio", url="geonemo-tools", env={"PATH": f"{root}:{os.environ['PATH']}"}
    )
    async with AsyncExitStack() as stack:
        token = mcp_sessions._STACK.set(stack)
        try:
            loaded = await adapter._mcp_tools(
                SimpleNamespace(mcp=SimpleNamespace(servers={"geonemo": spec}))
            )
        finally:
            mcp_sessions._STACK.reset(token)
        tools = {tool.name: tool for tool in loaded}
        rejected = await tools["reject"].ainvoke({})
        assert "offline invalid filter" in str(rejected)
        await tools["remember"].ainvoke({"value": "retained-analysis"})
        result = await tools["recall"].ainvoke({"identity": "fixture-id"})
        assert "retained-analysis" in str(result), "bridge lost state between tool calls"


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="geonemo-native-check-") as directory:
        root = Path(directory)
        (root / "sitecustomize.py").write_text(ENTRYPOINT_PROBE)
        env = {
            **os.environ,
            "PYTHONPATH": str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "GEONEMO_SERVICES_TOKEN": "offline-workload",
            "NVIDIA_API_KEY": "offline-provider",
            "GEONEMO_MODEL_TIMEOUT_SECONDS": "120",
            "GEONEMO_MODEL_MAX_RETRIES": "2",
        }
        result = subprocess.run(
            [sys.executable, "-m", "nemo_fabric_adapters.deepagents.adapter"],
            input="",
            text=True,
            capture_output=True,
            env=env,
            timeout=30,
            check=True,
        )
        assert "native-entrypoint-verified" in result.stdout, result.stderr
        asyncio.run(check_state(root))
    print("Native entrypoint, private transport policy and MCP state verified offline")


if __name__ == "__main__":
    main()
