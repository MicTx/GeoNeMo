# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit's operations on this agent service, under ``/v1/orchestration/`` (#95).

The toolkit's API process calls these, at the agent service's own endpoint, with the
service credential it issues itself; every route requires that credential's
``toolkit:delegate`` scope (decision P211), which no user, workload or operator credential
carries. Each route is one method of ``orchestration.StoreOrchestration``; the models are
the contract's (``geonemo.client.orchestration``).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Request

from geonemo.client.orchestration import (
    DELEGATE_SCOPE,
    ConnectionResolution,
    ConnectionResolutionRequest,
    FreezePublicationRequest,
    FrozenPublication,
    OrchestrationCapabilities,
    OrchestrationUnavailableError,
    PageKey,
    PublicationReceiptRequest,
    RecordCallRequest,
    RecordedCall,
    ReplayedPage,
    SavePageRequest,
    WorkloadAdmission,
    WorkloadAssignment,
    WorkloadState,
)
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.conflicts import ConflictError

from ..orchestration import StoreOrchestration


def _delegate(request: Request) -> None:
    principal = getattr(request.state, "principal", None)
    if principal is None:
        raise HTTPException(401, "authentication required")
    principal.require(DELEGATE_SCOPE)


# Only the toolkit calls these, so the published API documents, which describe what
# applications call, leave them out; the models in geonemo.client.orchestration are the
# contract both sides import (decision P210).
router = APIRouter(
    prefix="/v1/orchestration",
    tags=["orchestration"],
    dependencies=[Depends(_delegate)],
    include_in_schema=False,
)

DeploymentId = Annotated[str, Path(min_length=1, max_length=256)]
Key = Annotated[str, Path(pattern=r"^[0-9a-f]{64}$")]


def _port(runtime: Any) -> StoreOrchestration:
    port = getattr(runtime, "orchestration", None)
    return port if isinstance(port, StoreOrchestration) else StoreOrchestration(runtime)


def _invoke(operation, *args):
    try:
        return operation(*args)
    except OrchestrationUnavailableError as exc:
        raise HTTPException(503, "agent hosting is unavailable") from exc
    except ConflictError as exc:
        raise HTTPException(409, str(exc)) from exc


def _found(value: Any, what: str) -> Any:
    if value is None:
        raise HTTPException(404, what + " not found")
    return value


@router.post(
    "/workloads/{deployment_id}/admission",
    response_model=WorkloadAdmission,
    operation_id="admitWorkloadRequest",
)
def admit_workload_request(
    deployment_id: DeploymentId, body: WorkloadAssignment, runtime: RuntimeDep
) -> WorkloadAdmission:
    """Admit one request a workload made to the toolkit: liveness, lease and scope."""
    return _found(_invoke(_port(runtime).admit, deployment_id, body), "deployment")


@router.get("/workloads/{deployment_id}", response_model=WorkloadState, operation_id="getWorkload")
def get_workload(deployment_id: DeploymentId, runtime: RuntimeDep) -> WorkloadState:
    """A deployment's state, instance and embedding binding."""
    return _found(_invoke(_port(runtime).workload, deployment_id), "deployment")


@router.post(
    "/workloads/{deployment_id}/calls",
    response_model=RecordedCall,
    operation_id="recordDurableCall",
)
def record_durable_call(
    deployment_id: DeploymentId, body: RecordCallRequest, runtime: RuntimeDep
) -> RecordedCall:
    """Register work a durable task waits on."""
    return RecordedCall(identifier=_invoke(_port(runtime).record_call, deployment_id, body))


@router.get(
    "/workloads/{deployment_id}/publications/{key}",
    response_model=FrozenPublication,
    operation_id="getFrozenPublication",
)
def get_frozen_publication(
    deployment_id: DeploymentId, key: Key, runtime: RuntimeDep
) -> FrozenPublication:
    return _found(_invoke(_port(runtime).publication, deployment_id, key), "frozen publication")


@router.put(
    "/workloads/{deployment_id}/publications/{key}",
    response_model=FrozenPublication,
    operation_id="freezePublication",
)
def freeze_publication(
    deployment_id: DeploymentId, key: Key, body: FreezePublicationRequest, runtime: RuntimeDep
) -> FrozenPublication:
    """Store the publication unless one is stored for the key; answer with the stored one."""
    return _invoke(_port(runtime).freeze_publication, deployment_id, key, body)


@router.post(
    "/workloads/{deployment_id}/publications/{key}/receipt",
    response_model=FrozenPublication,
    operation_id="recordPublicationReceipt",
)
def record_publication_receipt(
    deployment_id: DeploymentId, key: Key, body: PublicationReceiptRequest, runtime: RuntimeDep
) -> FrozenPublication:
    return _invoke(_port(runtime).publication_committed, deployment_id, key, body.receipt)


# A page's key is in the body: a task's activation may hold any characters, such as a user
# turn's ``user:<idempotency key>``.
@router.post(
    "/workloads/{deployment_id}/pages/lookup",
    response_model=ReplayedPage,
    operation_id="getReplayedPage",
)
def get_replayed_page(
    deployment_id: DeploymentId, body: PageKey, runtime: RuntimeDep
) -> ReplayedPage:
    return _found(
        _invoke(_port(runtime).page, deployment_id, body.kind, body.activation_id, body.key),
        "page",
    )


@router.post(
    "/workloads/{deployment_id}/pages",
    response_model=ReplayedPage,
    operation_id="saveReplayedPage",
)
def save_replayed_page(
    deployment_id: DeploymentId, body: SavePageRequest, runtime: RuntimeDep
) -> ReplayedPage:
    """Save the page unless one is saved; answer with the saved one."""
    return _invoke(
        _port(runtime).save_page,
        deployment_id,
        body.kind,
        body.activation_id,
        body.key,
        body.page,
    )


@router.post(
    "/connections/{connection_id}/resolution",
    response_model=ConnectionResolution,
    operation_id="resolveInferenceConnection",
)
def resolve_inference_connection(
    connection_id: DeploymentId, body: ConnectionResolutionRequest, runtime: RuntimeDep
) -> ConnectionResolution:
    """A user's connection, checked against the request, with its secret when asked."""
    return _invoke(_port(runtime).resolve_connection, connection_id, body)


@router.get(
    "/capabilities",
    response_model=OrchestrationCapabilities,
    operation_id="getOrchestrationCapabilities",
)
def get_orchestration_capabilities(runtime: RuntimeDep) -> OrchestrationCapabilities:
    return OrchestrationCapabilities(items=_port(runtime).capabilities())
