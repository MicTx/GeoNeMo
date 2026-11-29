# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public, payload-free identities for agent execution history."""

from datetime import datetime
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from geonemo.client.agent_runs import AgentTraceContext, AgentTraceRelation


class AgentTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    context: AgentTraceContext | None = None
    status: str
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    trace_id: str | None = None
    trace_available: bool = Field(
        default=False,
        description=(
            "A verified public trace receipt link is known; Phoenix may currently be offline."
        ),
    )
    phoenix_url: str | None = None
    phoenix_project_url: str | None = None
    phoenix_session_url: str | None = None
    phoenix_filter: str | None = None
    relations: list[AgentTraceRelation] = Field(default_factory=list)


class AgentTracePage(BaseModel):
    items: list[AgentTrace]
    total: int
    limit: int
    offset: int


class AgentTraceRelations(BaseModel):
    run: AgentTrace | None = None
    run_id: str
    relations: list[AgentTraceRelation]
    related_runs: list[AgentTrace]
    total: int
    limit: int
    offset: int


class AgentTracesClient:
    def __init__(self, transport):
        self.transport = transport

    def list(self, **filters) -> AgentTracePage:
        return self.transport.request_json(
            "GET",
            "/v1/agent-traces",
            AgentTracePage,
            operation="agent execution history",
            params={k: v for k, v in filters.items() if v is not None},
        )

    def relations(self, run_id: str, *, limit=100, offset=0) -> AgentTraceRelations:
        return self.transport.request_json(
            "GET",
            f"/v1/agent-traces/{quote(run_id, safe='')}/relations",
            AgentTraceRelations,
            operation="related agent executions",
            params={"limit": limit, "offset": offset},
        )
