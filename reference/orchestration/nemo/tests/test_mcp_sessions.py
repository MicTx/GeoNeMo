# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opaque bridge state survives successive tool calls and stays session-private."""

import asyncio
import sys
from contextlib import asynccontextmanager
from types import ModuleType, SimpleNamespace

import pytest

from geonemo_agents.mcp_sessions import install


def test_bridge_state_survives_tool_calls_and_closes_on_stop_and_failure(monkeypatch):
    opened, closed = [], []
    adapter = SimpleNamespace()

    class Runtime:
        _started = False

        async def start(self, payload):
            self.tools = await adapter._mcp_tools(payload)
            if getattr(payload, "fail", False):
                raise ValueError("startup failed")
            self._started = True

        async def stop(self):
            self._started = False

    adapter.DeepAgentsRuntime = Runtime
    adapter._mcp_connection = lambda name, spec: spec

    async def original_tools(config):
        raise AssertionError("unexpected stateless tool loading")

    adapter._mcp_tools = original_tools
    package = ModuleType("nemo_fabric_adapters.deepagents")
    package.adapter = adapter
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters", ModuleType("nemo_fabric_adapters"))
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters.deepagents", package)
    client_module = ModuleType("langchain_mcp_adapters.client")
    tools_module = ModuleType("langchain_mcp_adapters.tools")

    class Client:
        def __init__(self, connections):
            pass

        @asynccontextmanager
        async def session(self, name):
            state = {}
            opened.append(state)
            try:
                yield state
            finally:
                closed.append(state)

    async def load_tools(session, **kwargs):
        assert session is not None
        return [SimpleNamespace(state=session, handle_tool_error="existing-recovery-hook")]

    client_module.MultiServerMCPClient = Client
    tools_module.load_mcp_tools = load_tools
    monkeypatch.setitem(sys.modules, "langchain_mcp_adapters.client", client_module)
    monkeypatch.setitem(sys.modules, "langchain_mcp_adapters.tools", tools_module)
    install()
    install()
    config = SimpleNamespace(
        mcp=SimpleNamespace(
            servers={"geonemo": {"transport": "stdio", "command": "geonemo-tools"}}
        )
    )

    async def exercise():
        first, second = Runtime(), Runtime()
        await first.start(config)
        first.tools[0].state["detector-run"] = "retained-analysis"
        assert first.tools[0].state["detector-run"] == "retained-analysis"
        assert closed == []
        assert first.tools[0].handle_tool_error == "existing-recovery-hook"
        await second.start(config)
        assert "detector-run" not in second.tools[0].state
        await first.stop()
        assert len(closed) == 1
        await second.stop()
        assert len(closed) == 2
        config.fail = True
        with pytest.raises(ValueError, match="startup failed"):
            await Runtime().start(config)
        assert len(opened) == len(closed) == 3

    asyncio.run(exercise())
