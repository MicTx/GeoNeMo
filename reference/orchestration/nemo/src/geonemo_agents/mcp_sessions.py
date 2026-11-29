# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retain the scoped stdio bridge for the lifetime of one native agent session."""

from __future__ import annotations

from contextlib import AsyncExitStack
from contextvars import ContextVar
from typing import Any

_STACK: ContextVar[AsyncExitStack | None] = ContextVar("geonemo_mcp_stack", default=None)


def install() -> None:
    try:
        from nemo_fabric_adapters.deepagents import adapter
    except ImportError:
        return
    if getattr(adapter, "_geonemo_mcp_sessions", False):
        return
    original_tools = adapter._mcp_tools
    original_start = adapter.DeepAgentsRuntime.start
    original_stop = adapter.DeepAgentsRuntime.stop

    async def tools(config: Any) -> list[Any]:
        stack = _STACK.get()
        if stack is None:
            return await original_tools(config)
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from langchain_mcp_adapters.tools import load_mcp_tools

        servers = config.mcp.servers if config.mcp is not None else {}
        connections = {
            name: adapter._mcp_connection(name, spec) for name, spec in servers.items()
        }
        client = MultiServerMCPClient(connections)
        result = []
        for name, connection in connections.items():
            if (
                connection.get("transport") == "stdio"
                and connection.get("command") == "geonemo-tools"
            ):
                session = await stack.enter_async_context(client.session(name))
                scoped_tools = await load_mcp_tools(session, server_name=name)
                result.extend(scoped_tools)
            else:
                result.extend(
                    await load_mcp_tools(None, connection=connection, server_name=name)
                )
        return result

    async def start(self: Any, payload: Any) -> None:
        if self._started:
            return await original_start(self, payload)
        stack = AsyncExitStack()
        self._geonemo_mcp_stack = stack
        token = _STACK.set(stack)
        try:
            await original_start(self, payload)
        except BaseException:
            await stack.aclose()
            raise
        finally:
            _STACK.reset(token)

    async def stop(self: Any) -> None:
        try:
            await original_stop(self)
        finally:
            stack = getattr(self, "_geonemo_mcp_stack", None)
            self._geonemo_mcp_stack = None
            if stack is not None:
                await stack.aclose()

    # The locked native lifecycle dispatches start/invoke/stop serially on one
    # event-loop task, which also owns the MCP transport's cancellation scope.
    adapter._mcp_tools = tools
    adapter.DeepAgentsRuntime.start = start
    adapter.DeepAgentsRuntime.stop = stop
    adapter._geonemo_mcp_sessions = True
