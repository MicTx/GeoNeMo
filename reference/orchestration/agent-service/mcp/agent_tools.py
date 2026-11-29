# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference orchestration's agent task tools, a tool family of the MCP server.

Durable agent sessions read their assigned task and commit its outcome through these.
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

from geonemo.mcp.families import Identifier, ToolContext
from geonemo.reference.orchestration.agent_service.client.agent_execution import (
    AgentExecutionClient,
    TaskAssignment,
    TaskCommit,
)

ORDER = 10
TOOL_NAMES = frozenset({"agent_task_get", "agent_task_commit"})
# Tools that durable executions use, rather than deployment-scoped analysis tools.
EXECUTION_TOOL_NAMES = TOOL_NAMES
# The skill these tools come with, in the complete skills catalog (geonemo.mcp.catalog).
EXECUTION_SKILLS = frozenset({"geonemo-agent-execution"})


def attach(client: Any) -> None:
    client.execution = AgentExecutionClient(transport=client.transport)


def register(context: ToolContext) -> None:
    server, scope = context.server, context.scope

    @server.tool(
        name="agent_task_get",
        description=(
            "Read the durable task assigned to this session (task_id, assignment_token, "
            "lease_epoch): its context and instructions. Never print or log the token."
        ),
        annotations=context.annotations["read"],
        structured_output=True,
    )
    async def task_get(
        task_id: Identifier, assignment_token: str, lease_epoch: int
    ) -> dict[str, Any]:
        context.require_tool(scope, "agent_task_get")
        if scope is None or scope.instance_id is None:
            raise ToolError("lifecycle tools require an instance scope")
        assignment = TaskAssignment(assignment_token=assignment_token, lease_epoch=lease_epoch)
        task = await context.invoke(
            context.factory,
            lambda client: client.execution.context(scope.instance_id, task_id, assignment),
        )
        context.task_headers.update(
            {
                "x-geonemo-task-id": task_id,
                "x-geonemo-assignment-token": assignment_token,
                "x-geonemo-lease-epoch": str(lease_epoch),
            }
        )
        return task.model_dump(mode="json")

    @server.tool(
        name="agent_task_commit",
        description=(
            "Commit the outcome of the assigned task in one atomic step. `result` is the "
            "checkpoint, ending in continue, wait, complete or needs_attention; takes the "
            "task_id, assignment_token and lease_epoch used with agent_task_get."
        ),
        annotations=context.annotations["start"],
        structured_output=True,
    )
    async def task_commit(
        task_id: Identifier, assignment_token: str, lease_epoch: int, result: dict[str, Any]
    ) -> dict[str, Any]:
        context.require_tool(scope, "agent_task_commit")
        if scope is None or scope.instance_id is None:
            raise ToolError("lifecycle tools require an instance scope")
        commit = TaskCommit(**result, assignment_token=assignment_token, lease_epoch=lease_epoch)
        task = await context.invoke(
            context.factory,
            lambda client: client.execution.commit(scope.instance_id, task_id, commit),
        )
        return task.model_dump(mode="json")
