# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's in-process reads for monitoring (``AgentServiceReader``, phase 6).

Monitoring reads agents, deployments and runs through this, not through the agent store.
Each read has the agent service API's semantics and models. These are calls over the
shared agents database rather than HTTP requests, also in monitoring's own process since
phase 7 (decision P85); reading over HTTP is issue #96. The store is looked up on the
runtime at each call, so a runtime whose store is replaced or absent is read as it is now.
"""

from __future__ import annotations

from typing import Any

from geonemo.core.agent_service_reader import AgentServiceUnavailableError


class RuntimeAgentServiceReader:
    """``AgentServiceReader`` over the runtime's agent store."""

    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime

    def _store(self) -> Any:
        store = getattr(self._runtime, "agent_store", None)
        if store is None:
            raise AgentServiceUnavailableError("agent hosting is unavailable")
        return store

    @property
    def available(self) -> bool:
        return getattr(self._runtime, "agent_store", None) is not None

    def list_agents(self):
        return self._store().list_agents()

    def get_agent(self, agent_id):
        return self._store().get_agent(agent_id)

    def list_deployments(self, agent_id):
        return self._store().list_deployments(agent_id)

    def list_all_deployments(self, **filters):
        return self._store().list_all_deployments(**filters)

    def deployment_logs(self, deployment_id, *, after_sequence=0):
        return self._store().deployment_logs(deployment_id, after_sequence=after_sequence)

    def list_runs(self, **filters):
        return self._store().list_runs(**filters)

    def get_run(self, run_id):
        return self._store().get_run(run_id)

    def run_trace_relations(self, run_id):
        return self._store().run_trace_relations(run_id)


def attach(runtime: Any) -> None:
    """Attach the reader as ``runtime.agent_service_reader`` (the services stage)."""
    runtime.agent_service_reader = RuntimeAgentServiceReader(runtime)
