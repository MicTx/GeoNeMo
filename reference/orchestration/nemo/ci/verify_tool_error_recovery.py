#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise tool recovery offline inside the packaged Fabric/DeepAgents runtime."""

from __future__ import annotations

import asyncio
from typing import Any

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import ToolException
from langchain_mcp_adapters import tools as mcp_tools
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session


class CorrectingModel(BaseChatModel):
    """Deterministically correct the observed date argument after error feedback."""

    @property
    def _llm_type(self) -> str:
        return "offline-tool-recovery-fixture"

    def bind_tools(self, tools: Any, **kwargs: Any) -> CorrectingModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        results = [message for message in messages if isinstance(message, ToolMessage)]
        if len(results) >= 2:
            message = AIMessage(content="Catalog lookup recovered.")
        else:
            text = 20260807 if not results else "20260807"
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "catalog_search",
                        "args": {"collection": "allowed", "text": text, "limit": 20},
                        "id": f"catalog-call-{len(results)}",
                        "type": "tool_call",
                    }
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=message)])


async def verify() -> None:
    # Test startup installation, not just an explicit test-only patch call.
    assert getattr(
        mcp_tools.convert_mcp_tool_to_langchain_tool, "_geonemo_tool_error_recovery", False
    ), "packaged startup did not install tool recovery"

    server = FastMCP(name="offline-geonemo-fixture", log_level="CRITICAL")
    calls = []

    @server.tool()
    async def catalog_search(
        collection: str, text: str | None = None, limit: int = 20
    ) -> dict[str, Any]:
        calls.append((collection, text, limit))
        if collection != "allowed":
            raise ValueError("collection is outside the immutable scope")
        return {"items": [{"id": "exact-record"}], "next_cursor": None}

    async with create_connected_server_and_client_session(server) as session:
        tools = await mcp_tools.load_mcp_tools(session, server_name="geonemo")
        assert len(tools) == 1
        graph = create_deep_agent(model=CorrectingModel(), tools=tools, subagents=[])
        result = await graph.ainvoke(
            {"messages": [{"role": "user", "content": "Find image acquired on 20260807."}]},
            config={"recursion_limit": 12},
        )
        messages = result["messages"]
        responses = [message for message in messages if isinstance(message, ToolMessage)]
        assert [message.status for message in responses] == ["error", "success"]
        assert "text" in str(responses[0].content)
        assert "valid string" in str(responses[0].content)
        assert "correct invalid arguments" in str(responses[0].content)
        assert "exact-record" in str(responses[1].content)
        assert messages[-1].content == "Catalog lookup recovered."
        # Invalid input never reached the tool body; no implicit coercion occurred.
        assert calls == [("allowed", "20260807", 20)]

        denied = await tools[0].ainvoke(
            {
                "name": "catalog_search",
                "args": {"collection": "denied", "text": "20260807"},
                "id": "denied-call",
                "type": "tool_call",
            }
        )
        assert denied.status == "error"
        assert "outside the immutable scope" in str(denied.content)
        assert "exact-record" not in str(denied.content)

        other = await mcp_tools.load_mcp_tools(session, server_name="other")
        try:
            await other[0].ainvoke({"collection": "allowed", "text": 20260807})
        except ToolException:
            pass
        else:
            raise AssertionError("unrelated MCP server behavior changed")

        class BrokenSession:
            async def call_tool(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("transport fixture failed")

        definition = (await session.list_tools()).tools[0]
        broken = mcp_tools.convert_mcp_tool_to_langchain_tool(
            BrokenSession(), definition, server_name="geonemo"
        )
        try:
            await broken.ainvoke({"collection": "allowed", "text": "20260807"})
        except RuntimeError as exc:
            assert str(exc) == "transport fixture failed"
        else:
            raise AssertionError("unexpected runtime exception was swallowed")


if __name__ == "__main__":
    asyncio.run(verify())
    print("Offline DeepAgents tool-error recovery passed.")
