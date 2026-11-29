# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's side of the toolkit's orchestration port (#95, decisions P210 to P215).

``StoreOrchestration`` answers what the toolkit asks about this service's workloads from
the agent store, the durable execution journal and the connection service. Where this part
is loaded, ``part.py`` attaches it as ``runtime.orchestration``, so the toolkit's routes in
the same process call it directly; ``api/orchestration.py`` serves the same methods under
``/v1/orchestration/`` for a toolkit that runs in its own process.

The rows it reads and writes are the ones the toolkit's durable calls wrote before the
split (operation identifiers ``<kind>:<instance>:<resource>``, publications
``publication:<instance>:<key>``, pages ``<kind>:<instance>:<activation>:<key>``), so
tasks in flight continue across it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from geonemo.client.events import EventOrigin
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
    WorkloadInstance,
    WorkloadState,
)
from geonemo.core.conflicts import ConflictError, RecordNotFoundError

from .models import DeploymentStatus, RunStatus
from .store import AgentConflictError, AgentNotFoundError

_ACTIVE = {DeploymentStatus.DEPLOYING, DeploymentStatus.HEALTHY}
# A connection row's fields the toolkit may see: never its secret reference.
_CONNECTION_FIELDS = (
    "id",
    "owner_id",
    "name",
    "gateway_id",
    "gateway_revision",
    "revision",
    "disabled",
    "verified_at",
)


class StoreOrchestration:
    """The orchestration port over the agent store, in the process that loads this part."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    # Records.

    def _store(self) -> Any:
        store = getattr(self.runtime, "agent_store", None)
        if store is None:
            raise OrchestrationUnavailableError("agent hosting is unavailable")
        return store

    def _execution(self) -> Any:
        return getattr(self.runtime, "agent_execution", None)

    def _deployment(self, deployment_id: str) -> Any:
        try:
            return self._store().get_deployment(deployment_id)
        except (AgentNotFoundError, RecordNotFoundError):
            return None

    def _durable_instance(self, deployment_id: str) -> Any:
        """The deployment's instance when it runs under the durable execution contract."""
        execution = self._execution()
        if execution is None or self._deployment(deployment_id) is None:
            return None
        instance = self._store().instance_for_deployment(deployment_id)
        return instance if instance is not None and execution.durable(instance) else None

    def _durable(self, deployment_id: str) -> tuple[Any, Any]:
        instance = self._durable_instance(deployment_id)
        if instance is None:
            raise ConflictError("the deployment runs no durable agent instance")
        return self._execution(), instance

    def _state(self, deployment_id: str, deployment: Any, instance: Any) -> dict[str, Any]:
        expires_at = getattr(deployment, "expires_at", None)
        active = deployment.status in _ACTIVE and not (
            expires_at and expires_at <= datetime.now(UTC)
        )
        execution = self._execution()
        binding = (getattr(deployment, "inference_binding", None) or {}).get("embedding")
        return {
            "deployment_id": deployment_id,
            "owner_id": deployment.owner_id,
            "active": active,
            "instance": None
            if instance is None
            else WorkloadInstance(
                id=instance.id,
                durable=bool(execution is not None and execution.durable(instance)),
                project_id=instance.project_id,
                collections=list(instance.collections),
                publication_requested=bool(instance.publication_requested),
            ),
            "embedding_binding": binding or None,
        }

    def _route_grants(self) -> dict[str, list[str]]:
        """Each use-case tool that may call service tools' routes, with those tools (P192)."""
        from .tool_requirements import for_runtime

        grants: dict[str, list[str]] = {}
        for grant in for_runtime(self.runtime).route_grants:
            for tool in grant.tools:
                grants.setdefault(tool, []).append(grant.routes_of)
        return {tool: sorted(set(names)) for tool, names in grants.items()}

    def _evidence_extensions(self) -> list[str]:
        """The use cases' extensions whose durable publications need a check (P213)."""
        from .tool_requirements import for_runtime

        return sorted(for_runtime(self.runtime).evidence_extensions)

    # The port: workloads (P212, P214).

    def workload(self, deployment_id: str) -> WorkloadState | None:
        deployment = self._deployment(deployment_id)
        if deployment is None:
            return None
        instance = self._store().instance_for_deployment(deployment_id)
        return WorkloadState(**self._state(deployment_id, deployment, instance))

    def admit(self, deployment_id: str, assignment: WorkloadAssignment) -> WorkloadAdmission | None:
        deployment = self._deployment(deployment_id)
        if deployment is None:
            return None
        record = self._store().instance_for_deployment(deployment_id)
        state = self._state(deployment_id, deployment, record)
        if not state["active"]:
            return WorkloadAdmission(**state)
        instance, lease, activation = state["instance"], "none", None
        execution = self._execution()
        if instance is not None and instance.durable:
            from geonemo.reference.orchestration.agent_service.client.agent_execution import (
                TaskAssignment,
            )

            try:
                held = TaskAssignment(
                    assignment_token=assignment.assignment_token,
                    lease_epoch=assignment.lease_epoch,
                )
                with execution.store.transaction() as tx:
                    task = execution._assigned(tx, record, assignment.task_id, held)
                lease, activation = "held", task.activation_id
            except (ValueError, AgentConflictError, AgentNotFoundError):
                lease = "refused"
        origin = None
        wakes = getattr(self.runtime, "agent_wakes", None)
        if wakes and instance is not None:
            run = self._store().instance_active_run(instance.id, status=RunStatus.RUNNING)
            published = wakes.origin(instance.id, run.id if run else None)
            origin = EventOrigin.model_validate(published.model_dump(mode="json"))
        return WorkloadAdmission(
            **state,
            lease=lease,
            activation_id=activation,
            origin=origin,
            route_grants=self._route_grants(),
            evidence_extensions=self._evidence_extensions(),
        )

    # The port: durable calls (P213).

    def record_call(self, deployment_id: str, call: RecordCallRequest) -> str | None:
        instance = self._durable_instance(deployment_id)
        if instance is None:
            return None
        return self._execution().register_operation(
            instance.id, call.kind, call.resource_id, receipt=call.receipt
        )

    @staticmethod
    def _frozen(key: str, row: dict[str, Any]) -> FrozenPublication:
        return FrozenPublication(
            key=key,
            artifact_id=row["artifact_id"],
            markdown=row["markdown"],
            receipt=row["receipt"],
        )

    def publication(self, deployment_id: str, key: str) -> FrozenPublication | None:
        instance = self._durable_instance(deployment_id)
        if instance is None:
            return None
        with self._execution().store.transaction() as tx:
            row = tx.operation("publication:" + instance.id + ":" + key)
        return self._frozen(key, row) if row else None

    def freeze_publication(
        self, deployment_id: str, key: str, publication: FreezePublicationRequest
    ) -> FrozenPublication:
        execution, instance = self._durable(deployment_id)
        identifier = "publication:" + instance.id + ":" + key
        with execution.store.transaction() as tx:
            row = tx.operation(identifier)
            if not row:
                row = {
                    "instance_id": instance.id,
                    "kind": "publication",
                    "resource_id": publication.artifact_id,
                    "artifact_id": publication.artifact_id,
                    "markdown": publication.markdown,
                    "receipt": None,
                }
                tx.operation_save(identifier, row)
        return self._frozen(key, row)

    def publication_committed(
        self, deployment_id: str, key: str, receipt: dict[str, Any]
    ) -> FrozenPublication:
        execution, instance = self._durable(deployment_id)
        identifier = "publication:" + instance.id + ":" + key
        with execution.store.transaction() as tx:
            row = tx.operation(identifier)
            if not row:
                raise ConflictError("publication was not frozen")
            if row.get("receipt") not in (None, receipt):
                raise ConflictError("publication receipt changed on replay")
            row["receipt"] = receipt
            tx.operation_save(identifier, row)
        return self._frozen(key, row)

    def page(
        self, deployment_id: str, kind: str, activation_id: str, key: str
    ) -> ReplayedPage | None:
        instance = self._durable_instance(deployment_id)
        if instance is None:
            return None
        identifier = ":".join((kind, instance.id, activation_id, key))
        with self._execution().store.transaction() as tx:
            row = tx.operation(identifier)
        return ReplayedPage(page=row["page"]) if row else None

    def save_page(
        self, deployment_id: str, kind: str, activation_id: str, key: str, page: Any
    ) -> ReplayedPage:
        execution, instance = self._durable(deployment_id)
        identifier = ":".join((kind, instance.id, activation_id, key))
        with execution.store.transaction() as tx:
            row = tx.operation(identifier)
            if not row:
                row = {
                    "instance_id": instance.id,
                    "kind": kind,
                    "resource_id": identifier,
                    "page": page,
                }
                tx.operation_save(identifier, row)
        return ReplayedPage(page=row["page"])

    # The port: users' inference connections (P215).

    def resolve_connection(
        self, connection_id: str, request: ConnectionResolutionRequest
    ) -> ConnectionResolution:
        connections = getattr(self.runtime, "inference", None)
        if connections is None:
            raise OrchestrationUnavailableError("provider connections are unavailable")
        # The connection service reads only the owner's ID from the principal.
        owner = SimpleNamespace(user_id=request.owner_id)
        row = connections.connection(owner, connection_id, active=request.active)
        if request.binding is not None:
            row, gateway = connections.resolve_connection(
                owner, connection_id, binding=request.binding
            )
        else:
            gateway = connections.gateway(row["gateway_id"], owner)
        return ConnectionResolution(
            connection={key: row.get(key) for key in _CONNECTION_FIELDS},
            gateway=gateway.model_dump(mode="json"),
            binding={
                "owner_id": request.owner_id,
                "connection_id": row["id"],
                "connection_revision": row["revision"],
                "gateway_id": gateway.id,
                "gateway_revision": gateway.revision,
            },
            credential=connections.credential(row) if request.credential else None,
        )

    # The port: discovery (P216).

    def capabilities(self) -> list[OrderedCapability]:
        from .part import CAPABILITIES

        return [
            OrderedCapability(order=order, capability=factory(self.runtime))
            for order, factory in CAPABILITIES
        ]


__all__ = ["StoreOrchestration"]
