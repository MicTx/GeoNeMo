# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned internal event and wake contracts.

The toolkit records catalog and GKB changes as source events, and the agent service keeps
the events it acts on, and its own wake requests, in the same shape. They moved here from
core's ``events/models.py`` so the agent service need not import core for them;
core re-exports them there.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from .agent_runs import AgentTraceRelation


def now():
    """Return the current time in UTC."""
    return datetime.now(UTC)


class Origin(BaseModel):
    """Who caused an event: the trace relations, agent instance, run and wake, and the chain of
    ancestors.
    """

    trace_relations: list[AgentTraceRelation] = Field(default_factory=list)
    instance_id: str | None = None
    run_id: str | None = None
    wake_id: str | None = None
    ancestry: list[str] = Field(default_factory=list)


class SourceEvent(BaseModel):
    """A catalog, GKB or agent-wake event that can wake an agent."""

    id: str
    type: Literal["catalog.record.changed.v1", "gkb.project.changed.v1", "agent.wake.requested.v1"]
    occurred_at: datetime = Field(default_factory=now)
    collection: str | None = None
    revision: int | None = None
    record_id: str | None = None
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
    project_id: str | None = None
    artifact_id: str | None = None
    content_hash: str | None = None
    origin: Origin = Field(default_factory=Origin)


__all__ = ["Origin", "SourceEvent", "now"]
