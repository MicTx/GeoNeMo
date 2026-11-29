# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit's port to the agent orchestration that runs its workloads (#95, P210).

An orchestration issues workload credentials, runs durable tasks and owns users' inference
connections. The toolkit asks it, only through this port, whether a workload may make a
request (P212), to record the calls a durable task makes (P213), which agent a workload is
(P214) and for a user's connection (P215). Each method is one operation of the
orchestration's API (``geonemo.client.orchestration``).

Where the orchestration's part is loaded in this process, it attaches an in-process
implementation as ``runtime.orchestration``. Where it is not, and the process names the
agent service's endpoint, core attaches the HTTP implementation
(``orchestration_http.HttpOrchestration``). Without either, the toolkit refuses workload
credentials and runs durable calls directly.

Methods raise ``OrchestrationUnavailableError`` when the orchestration cannot answer, and
``conflicts.ConflictError`` when it refuses a durable call's record. Connection
resolution raises ``fastapi.HTTPException`` with the connection service's own status and
message, which embeddings already handle.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Protocol

from geonemo.client.orchestration import (
    ConnectionResolution,
    ConnectionResolutionRequest,
    FreezePublicationRequest,
    FrozenPublication,
    OrchestrationUnavailableError,
    OrderedCapability,
    RecordCallRequest,
    ReplayedPage,
    WorkloadAdmission,
    WorkloadAssignment,
    WorkloadState,
)

# The admission of the workload request being served (P212). Core's request authorization
# sets it; the toolkit's routes and their durable calls read it.
current_workload: ContextVar[WorkloadAdmission | None] = ContextVar(
    "current_workload", default=None
)


class Orchestration(Protocol):
    def admit(self, deployment_id: str, assignment: WorkloadAssignment) -> WorkloadAdmission | None:
        """The admission of one workload request, or None for an unknown deployment."""
        ...

    def workload(self, deployment_id: str) -> WorkloadState | None:
        """The deployment's state, or None when it is unknown."""
        ...

    def record_call(self, deployment_id: str, call: RecordCallRequest) -> str | None:
        """Register work a durable task waits on; None when the instance is not durable."""
        ...

    def publication(self, deployment_id: str, key: str) -> FrozenPublication | None:
        """The publication frozen for ``key`` (a SHA-256 in hex), or None."""
        ...

    def freeze_publication(
        self, deployment_id: str, key: str, publication: FreezePublicationRequest
    ) -> FrozenPublication:
        """Store ``publication`` unless one is stored for ``key``; return the stored one."""
        ...

    def publication_committed(
        self, deployment_id: str, key: str, receipt: dict[str, Any]
    ) -> FrozenPublication:
        """Record the commit receipt; a different receipt already recorded is a conflict."""
        ...

    def page(
        self, deployment_id: str, kind: str, activation_id: str, key: str
    ) -> ReplayedPage | None:
        """The page saved for a task activation's request, or None."""
        ...

    def save_page(
        self, deployment_id: str, kind: str, activation_id: str, key: str, page: Any
    ) -> ReplayedPage:
        """Save ``page`` unless one is saved; return the saved one."""
        ...

    def resolve_connection(
        self, connection_id: str, request: ConnectionResolutionRequest
    ) -> ConnectionResolution:
        """A user's connection, checked against ``request``, with its secret when asked."""
        ...

    def capabilities(self) -> list[OrderedCapability]:
        """The orchestration's capabilities for API discovery, with their order."""
        ...


def orchestration(runtime: Any) -> Orchestration | None:
    return getattr(runtime, "orchestration", None)


def workload_for(principal: Any) -> WorkloadAdmission | None:
    """The admission of ``principal``'s request being served, if it is a workload's."""
    deployment_id = getattr(principal, "deployment_id", None)
    admission = current_workload.get()
    if deployment_id and admission is not None and admission.deployment_id == deployment_id:
        return admission
    return None


def granted_tools(principal: Any) -> frozenset[str]:
    """The tools ``principal``'s workload credential grants, with those its route grants name.

    A route rule that must know before core does whether the request's tool is granted,
    such as retrieval's before it reads the sources, asks this.
    """
    granted = (getattr(principal, "grant", None) or {}).get("tools", [])
    admission = workload_for(principal)
    return admission.tools(granted) if admission is not None else frozenset(granted)


__all__ = [
    "Orchestration",
    "OrchestrationUnavailableError",
    "current_workload",
    "granted_tools",
    "orchestration",
    "workload_for",
]
