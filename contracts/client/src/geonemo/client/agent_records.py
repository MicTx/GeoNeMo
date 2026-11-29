# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent records and monitoring observations that both reference parts return.

These are the agent service API's run models that monitoring needs (restructure design
section 6.2): the agent service returns them, and monitoring reads and returns them, so
both import them from here rather than from each other. Their schemas are in the agent
service contract (``contracts/openapi/agent-service-v1.json``) and in ``v1.json``. Like
the run identities in ``agent_runs``, they are a module of the client package but not an
area the toolkit client attaches. Fields marked ``exclude=True`` are the agent service's
own and are never serialized. Contracts tier: this module imports nothing from the server.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .agent_runs import AgentTraceContext

# Agent service records.


class AgentModel(BaseModel):
    """Base for agent records: models that reject unknown fields."""

    model_config = ConfigDict(extra="forbid")


class DeploymentStatus(StrEnum):
    """Lifecycle of a deployment: ``pending``, ``deploying``, ``healthy``, ``failed``, ``stopping``,
    ``stopped`` or ``expired``.
    """

    PENDING = "pending"
    DEPLOYING = "deploying"
    HEALTHY = "healthy"
    FAILED = "failed"
    STOPPING = "stopping"
    STOPPED = "stopped"
    EXPIRED = "expired"


class RunStatus(StrEnum):
    """State of a run: ``queued``, ``running``, ``succeeded``, ``failed`` or ``cancelled``."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentLifecycle(StrEnum):
    """Lifecycle of an agent definition: ``active``, ``deprecated`` or ``archived``."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


class Agent(AgentModel):
    """An agent definition: its channels, skills, allowed tools and source revision."""

    id: str
    name: str
    description: str
    created_at: datetime
    channels: dict[str, str] = Field(default_factory=dict)
    latest_release_id: str | None = None
    skill_paths: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    lifecycle: AgentLifecycle = AgentLifecycle.ACTIVE
    interaction_modes: list[str] = Field(default_factory=lambda: ["chat"])
    source_revision: str | None = None
    source_synchronized_at: datetime | None = None


class DeploymentLog(AgentModel):
    """One log line of a deployment, in sequence order."""

    sequence: int = Field(ge=1)
    timestamp: datetime
    level: str = Field(pattern=r"^(debug|info|warning|error)$")
    message: str = Field(max_length=16_384)


class AgentDeployment(AgentModel):
    """A release of an agent deployed to a channel and project, with its collections, datasets and
    status.
    """

    trace_environment: str | None = Field(default=None, exclude=True)
    trace_phoenix_project: str | None = Field(default=None, exclude=True)
    owner_id: str | None = Field(default=None, exclude=True)
    inference_binding: dict[str, Any] = Field(default_factory=dict, exclude=True)
    id: str
    agent_id: str
    release_id: str
    channel: str
    project_id: str
    collections: list[str]
    datasets: list[str] = Field(default_factory=list)
    managed_instance_id: str | None = Field(default=None, exclude=True)
    managed_workflow_id: str | None = Field(default=None, exclude=True)
    status: DeploymentStatus
    expires_at: datetime | None = Field(
        description="Expiration time, or null for an unlimited deployment that runs until stopped."
    )
    platform_deployment_id: str | None = None
    platform_deployment_name: str | None = None
    error: str | None = None
    canary_succeeded_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class Run(AgentModel):
    """One run of an agent in a conversation, with its status, trace links and timestamps."""

    trace_context: AgentTraceContext | None = None
    trace_root_span_id: str | None = None
    id: str
    conversation_id: str
    deployment_id: str
    status: RunStatus
    input_message_id: str
    input_sequence: int = Field(ge=1)
    idempotency_key: str | None = None
    output_message_id: str | None = None
    platform_session_id: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    error: str | None = None
    cancel_requested: bool = False
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


# Monitoring observations.


class MonitoringModel(BaseModel):
    """Base for monitoring observations."""

    model_config = ConfigDict(extra="forbid")


class ActivityKind(StrEnum):
    """What an activity measures: ``agent``, ``model`` or ``tool``."""

    AGENT = "agent"
    MODEL = "model"
    TOOL = "tool"


class ActivityStatus(StrEnum):
    """State of an activity: ``running``, ``succeeded``, ``failed`` or ``cancelled``."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentResourceSample(MonitoringModel):
    """A CPU, memory, network and GPU sample for one agent deployment at ``observed_at``."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str = Field(min_length=1, max_length=128)
    deployment_id: str = Field(min_length=1, max_length=128)
    run_id: str | None = Field(default=None, max_length=128)
    observed_at: datetime
    cpu_cores: float | None = Field(default=None, ge=0)
    rss_bytes: int | None = Field(default=None, ge=0)
    network_rx_bytes: int | None = Field(default=None, ge=0)
    network_tx_bytes: int | None = Field(default=None, ge=0)
    gpu_utilization_percent: float | None = Field(default=None, ge=0, le=100)
    gpu_memory_bytes: int | None = Field(default=None, ge=0)
    gpu_power_watts: float | None = Field(default=None, ge=0)
    gpu_temperature_celsius: float | None = Field(default=None, ge=-100, le=250)
    gpu_error_count: int | None = Field(default=None, ge=0)

    @field_validator("observed_at")
    @classmethod
    def utc_timestamp(cls, value: datetime) -> datetime:
        """Convert ``observed_at`` to UTC; it must include a timezone."""
        if value.tzinfo is None:
            raise ValueError("observed_at must include a timezone")
        return value.astimezone(UTC)


class AgentActivity(MonitoringModel):
    """One agent, model or tool step of a run, with duration, tokens and cost."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str = Field(min_length=1, max_length=128)
    deployment_id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=128)
    trace_id: str | None = Field(default=None, max_length=128)
    span_id: str | None = Field(default=None, max_length=128)
    kind: ActivityKind
    name: str = Field(min_length=1, max_length=256)
    status: ActivityStatus
    started_at: datetime
    ended_at: datetime | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    model: str | None = Field(default=None, max_length=256)
    tool: str | None = Field(default=None, max_length=256)
    provider: str | None = Field(default=None, max_length=128)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    summary: str | None = Field(default=None, max_length=2_048)

    @field_validator("started_at", "ended_at")
    @classmethod
    def utc_timestamps(cls, value: datetime | None) -> datetime | None:
        """Convert activity timestamps to UTC; they must include a timezone."""
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("activity timestamps must include a timezone")
        return value.astimezone(UTC)


class _ViewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class ResourceAvailability(_ViewModel):
    """Whether a recent resource sample exists, with the sample when it is fresh."""

    available: bool
    reason: str | None = None
    sampled_at: datetime | None = None
    age_seconds: float | None = Field(default=None, ge=0)
    sample: AgentResourceSample | None = None

    @classmethod
    def from_sample(
        cls,
        sample: AgentResourceSample | None,
        *,
        stale_after_seconds: float,
        now: datetime | None = None,
    ) -> ResourceAvailability:
        """Whether a recent resource sample exists, and the sample when it is fresh."""
        if sample is None:
            return cls(available=False, reason="not_sampled")
        now = now or datetime.now(UTC)
        age = max(0.0, (now - sample.observed_at).total_seconds())
        if age > stale_after_seconds:
            return cls(
                available=False,
                reason="stale",
                sampled_at=sample.observed_at,
                age_seconds=age,
            )
        return cls(available=True, sampled_at=sample.observed_at, age_seconds=age, sample=sample)
