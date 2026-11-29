# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the toolkit asks an agent orchestration, under ``/v1/orchestration/`` (#95).

The toolkit's API serves requests that agent workloads make with their workload
credentials, records the calls their durable tasks make, and uses users' inference
connections. Those records belong to the orchestration that runs the agents, so the toolkit
asks it through these operations (decisions P210 to P216). Only the toolkit calls them,
with its own service credential, which carries the ``toolkit:delegate`` scope.

| Operation | Model |
| --- | --- |
| ``POST /v1/orchestration/workloads/{deployment_id}/admission`` | ``WorkloadAdmission`` |
| ``GET /v1/orchestration/workloads/{deployment_id}`` | ``WorkloadState`` |
| ``POST /v1/orchestration/workloads/{deployment_id}/calls`` | ``RecordedCall`` |
| ``GET``, ``PUT .../workloads/{deployment_id}/publications/{key}`` | ``FrozenPublication`` |
| ``POST .../workloads/{deployment_id}/publications/{key}/receipt`` | ``FrozenPublication`` |
| ``POST .../workloads/{deployment_id}/pages/lookup``, ``POST .../pages`` | ``ReplayedPage`` |
| ``POST /v1/orchestration/connections/{connection_id}/resolution`` | ``ConnectionResolution`` |
| ``GET /v1/orchestration/capabilities`` | ``OrchestrationCapabilities`` |
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from ._models import WireModel, path_identifier
from .discovery import ServiceCapability
from .events import EventOrigin

# The scope of the toolkit's own credential for these operations (decision P211).
DELEGATE_SCOPE = "toolkit:delegate"
_KEY = r"^[0-9a-f]{64}$"


class OrchestrationUnavailableError(RuntimeError):
    """The orchestration cannot answer: it is absent, unreachable or failing."""


class WorkloadInstance(WireModel):
    """The agent instance a deployment runs, with the scope the owner gave it."""

    id: str
    # Whether its tasks run under the durable execution contract (leases and replays).
    durable: bool = False
    project_id: str
    collections: list[str] = Field(default_factory=list)
    publication_requested: bool = False


class WorkloadState(WireModel):
    """A deployment's state, for work that runs outside a request, such as retrieval jobs."""

    deployment_id: str
    owner_id: str
    # Deploying or healthy, and not expired.
    active: bool
    instance: WorkloadInstance | None = None
    # The embedding connection the deployment was admitted with (decision P139).
    embedding_binding: dict[str, Any] | None = None


class WorkloadAssignment(WireModel):
    """A durable task's assignment, as its request headers carried it, unvalidated."""

    task_id: str = Field(default="", max_length=256)
    assignment_token: str = Field(default="", max_length=256)
    lease_epoch: str = Field(default="0", max_length=32)


class WorkloadAdmission(WorkloadState):
    """What the toolkit needs to check one request made with a workload credential."""

    # "none" when the instance is not durable; otherwise whether the request's task holds
    # its live execution lease.
    lease: Literal["none", "held", "refused"] = "none"
    # The leased task's activation, which keys its replayed pages.
    activation_id: str | None = None
    # Who publishes, for the GKB events of a publication made in this request.
    origin: EventOrigin | None = None
    # Each admitted tool that may call the routes of service tools: the service tools.
    route_grants: dict[str, list[str]] = Field(default_factory=dict)
    # GKB extension namespaces (without their version) whose durable publication a loaded
    # part must check; one that no part checks is refused (decision P213).
    evidence_extensions: list[str] = Field(default_factory=list)

    def tools(self, granted: list[str] | tuple[str, ...] | set[str]) -> frozenset[str]:
        """The granted tools and the service tools whose routes they may call."""
        tools = set(granted)
        for tool in list(tools):
            tools.update(self.route_grants.get(tool, ()))
        return frozenset(tools)


class RecordCallRequest(WireModel):
    """Request to record a durable call (kind, resource ID and optional receipt)."""

    kind: str = Field(min_length=1, max_length=64)
    resource_id: str = Field(min_length=1, max_length=512)
    receipt: dict[str, Any] | None = None


class RecordedCall(WireModel):
    """The operation's identifier, or None when the deployment runs no durable instance."""

    identifier: str | None = None


class FreezePublicationRequest(WireModel):
    """Request to freeze the artifact ID and Markdown of a first publication attempt."""

    artifact_id: str = Field(min_length=1, max_length=512)
    markdown: str = Field(min_length=1, max_length=8 * 1024 * 1024)


class PublicationReceiptRequest(WireModel):
    """Request to store the receipt of a frozen publication."""

    receipt: dict[str, Any]


class FrozenPublication(WireModel):
    """The artifact a durable task's first publication attempt froze, and its receipt."""

    key: str = Field(pattern=_KEY)
    artifact_id: str
    markdown: str
    receipt: dict[str, Any] | None = None


class PageKey(WireModel):
    """A durable task's page request: its kind, its task's activation and its digest.

    In the body, not the path, because an activation may hold any characters (a user turn's
    is ``user:<idempotency key>``).
    """

    kind: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    activation_id: str = Field(min_length=1, max_length=512)
    key: str = Field(pattern=_KEY)


class SavePageRequest(PageKey):
    """Request to save the page given to a durable task's first request."""

    page: Any


class ReplayedPage(WireModel):
    """The page a durable task's first request was given."""

    page: Any


class ConnectionResolutionRequest(WireModel):
    """Request to resolve an owner's connection; ``credential`` asks for its secret."""

    owner_id: str = Field(min_length=1, max_length=256)
    # The binding captured when the work was admitted; a changed connection refuses it.
    binding: dict[str, Any] | None = None
    # Refuse a disabled connection or one whose gateway changed.
    active: bool = True
    # Return the connection's current secret.
    credential: bool = False


class ConnectionResolution(WireModel):
    """A user's connection, its gateway, its binding and, when asked, its secret."""

    connection: dict[str, Any]
    gateway: dict[str, Any]
    binding: dict[str, Any]
    credential: str | None = None


class OrderedCapability(WireModel):
    """A capability with its position in the orchestration's list."""

    order: int
    capability: ServiceCapability


class OrchestrationCapabilities(WireModel):
    """Capabilities the orchestration offers, in order."""

    items: list[OrderedCapability] = Field(default_factory=list)


def publication_key(key: str) -> str:
    """The path key of a durable call's publication ``key``: its SHA-256, in hex."""
    import hashlib

    return hashlib.sha256(key.encode()).hexdigest()


def page_kind(value: str) -> str:
    """Return ``value`` if it is a safe page kind.

    Raises:
        ValueError: If ``value`` is not a safe identifier.
    """
    return path_identifier(value, field_name="page kind")


__all__ = [
    "DELEGATE_SCOPE",
    "ConnectionResolution",
    "ConnectionResolutionRequest",
    "FreezePublicationRequest",
    "FrozenPublication",
    "OrchestrationCapabilities",
    "OrchestrationUnavailableError",
    "OrderedCapability",
    "PageKey",
    "PublicationReceiptRequest",
    "RecordCallRequest",
    "RecordedCall",
    "ReplayedPage",
    "SavePageRequest",
    "WorkloadAdmission",
    "WorkloadAssignment",
    "WorkloadInstance",
    "WorkloadState",
    "page_kind",
    "publication_key",
]
