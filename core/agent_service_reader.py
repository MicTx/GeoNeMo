# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service API's reads that monitoring uses (design section 6.2, phase 6, #89).

Monitoring reads agents, deployments and runs only through this port. Each method is one
operation of the agent service API (``contracts/openapi/agent-service-v1.json``) and returns
that operation's models from the agent service contract, ``geonemo.client.agent_records``.
Where the agent service runs in the same process (the combined ``all`` role), the reference
orchestration's part attaches an in-process implementation as
``runtime.agent_service_reader``. Where it runs in another process, monitoring attaches an
HTTP implementation instead (#96).

``list_runs`` reads ``GET /v1/run-traces``, which takes ``GET /v1/runs``'s filters and
returns each run's trace identity and relations; ``run_trace_relations`` reads
``GET /v1/run-traces/{run_id}``.

Contracts tier: this module imports nothing else from the server.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from geonemo.client.agent_records import (
    Agent,
    AgentDeployment,
    DeploymentLog,
    DeploymentStatus,
    Run,
    RunStatus,
)
from geonemo.client.agent_runs import AgentTraceRelation


class AgentServiceUnavailableError(RuntimeError):
    """The agent service is not running in this deployment."""


class AgentServiceReader(Protocol):
    """Read agents, deployments and runs, as the agent service API serves them."""

    @property
    def available(self) -> bool:
        """Whether the agent service is running, so the reads can succeed."""
        ...

    def list_agents(self) -> list[Agent]:
        """``GET /v1/agents``."""
        ...

    def get_agent(self, agent_id: str) -> Agent:
        """``GET /v1/agents/{agent_id}``."""
        ...

    def list_deployments(self, agent_id: str) -> list[AgentDeployment]:
        """``GET /v1/agents/{agent_id}/deployments``."""
        ...

    def list_all_deployments(
        self,
        *,
        agent_id: str | None = None,
        project_id: str | None = None,
        status: DeploymentStatus | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AgentDeployment], int]:
        """``GET /v1/deployments``: the page, and the total that matches."""
        ...

    def deployment_logs(
        self, deployment_id: str, *, after_sequence: int = 0
    ) -> list[DeploymentLog]:
        """``GET /v1/deployments/{deployment_id}/logs``."""
        ...

    def list_runs(
        self,
        *,
        agent_id: str | None = None,
        agent_instance_id: str | None = None,
        release_id: str | None = None,
        conversation_id: str | None = None,
        workflow_execution_id: str | None = None,
        related_to_run_id: str | None = None,
        deployment_id: str | None = None,
        project_id: str | None = None,
        status: RunStatus | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[Run], int]:
        """``GET /v1/run-traces`` (``GET /v1/runs`` with trace identities): the page, and
        the total."""
        ...

    def get_run(self, run_id: str) -> Run:
        """``GET /v1/run-traces/{run_id}`` (``GET /v1/runs/{run_id}`` with its trace
        identity)."""
        ...

    def run_trace_relations(self, run_id: str) -> list[AgentTraceRelation]:
        """The run's trace relations: ``GET /v1/run-traces/{run_id}``."""
        ...


__all__ = ["AgentServiceReader", "AgentServiceUnavailableError"]
