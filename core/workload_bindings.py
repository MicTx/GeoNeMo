# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The port through which embeddings find a workload's admitted embedding binding (#95).

Knowledge attaches an implementation to the embedding service as
``embedding_service.workload_bindings`` and asks it, never the orchestration's store,
whether a workload credential's deployment is active and which embedding connection it was
admitted with (decision P139). ``OrchestrationWorkloadBindings`` answers through the
orchestration port (``orchestration.py``, P214), in process or over HTTP; without an
orchestration, workload embeddings are unavailable.

``workload_agent`` names the agent a workload credential's deployment runs, for GPU
admissions (P48, P214): from the admission of the request being served, or by asking the
orchestration for work outside a request, such as a retrieval job.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from .orchestration import OrchestrationUnavailableError, current_workload, orchestration

WorkloadState = Literal["unavailable", "inactive", "active"]


class WorkloadBindings(Protocol):
    def embedding_binding(self, principal: Any) -> tuple[WorkloadState, dict | None]:
        """The state of ``principal``'s deployment and its admitted embedding binding.

        "unavailable" when the deployment is unknown; "inactive" when it is not the
        principal's or not running; "active" with the binding the principal owns, or None
        when it was admitted without one.
        """
        ...


class OrchestrationWorkloadBindings:
    """Workload bindings from the orchestration's record of the deployment."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def embedding_binding(self, principal: Any) -> tuple[WorkloadState, dict | None]:
        port = orchestration(self.runtime)
        if port is None:
            return "unavailable", None
        try:
            state = port.workload(principal.deployment_id)
        except OrchestrationUnavailableError:
            return "unavailable", None
        if state is None:
            return "unavailable", None
        if state.owner_id != principal.user_id or not state.active:
            return "inactive", None
        binding = state.embedding_binding
        if not binding or binding.get("owner_id") != principal.user_id:
            return "active", None
        return "active", binding


def workload_agent(runtime: Any, deployment_id: str) -> dict[str, str]:
    """``{"agent_id": <instance>}`` for an active deployment's agent instance, else {}."""
    admission = current_workload.get()
    if admission is not None and admission.deployment_id == deployment_id:
        state = admission
    else:
        port = orchestration(runtime)
        try:
            state = port.workload(deployment_id) if port is not None else None
        except OrchestrationUnavailableError:
            state = None
    instance = state.instance if state is not None and state.active else None
    return {"agent_id": instance.id} if instance is not None else {}


__all__ = ["OrchestrationWorkloadBindings", "WorkloadBindings", "workload_agent"]
