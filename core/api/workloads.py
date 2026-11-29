# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit checks workload credentials on its own paths (#95, decision P212).

An agent workload calls the toolkit's routes with its deployment's workload credential.
The orchestration that issued the credential admits each request through core's port
(``orchestration.py``): whether the deployment is active, and whether a durable task's
request holds its execution lease. The credential's grant claims the project, collections
and tools, and the registered workload routes (``PartRegistry.add_workload_routes``) say
which tools each route needs: knowledge's for the toolkit's routes, a pack's for its own.

The checks run in the order the agent service ran them when it held them (P30), with the
same statuses and messages.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from geonemo.client.orchestration import WorkloadAssignment

from ..orchestration import OrchestrationUnavailableError, current_workload, orchestration
from ..parts import runtime_parts


def admit(request: Any, runtime: Any, principal: Any):
    """The orchestration's admission of a workload request, or the refusal to raise."""
    port = orchestration(runtime)
    if port is None:
        raise HTTPException(403, "workload credentials are not accepted")
    headers = request.headers
    assignment = WorkloadAssignment(
        task_id=headers.get("x-geonemo-task-id", "")[:256],
        assignment_token=headers.get("x-geonemo-assignment-token", "")[:256],
        lease_epoch=headers.get("x-geonemo-lease-epoch", "0")[:32],
    )
    try:
        admission = port.admit(principal.deployment_id, assignment)
    except OrchestrationUnavailableError as exc:
        raise HTTPException(503, "workload admission is unavailable") from exc
    if admission is None or not admission.active:
        raise HTTPException(401, "workload credential is inactive")
    return admission


def authorize_workload(
    request: Any, runtime: Any, principal: Any, body: dict[str, Any], *, admission: Any = None
) -> None:
    """Admit a workload request to a toolkit route, or raise the refusal.

    ``admission`` is ``admit``'s result when the caller already asked for it, as the request
    authorization does off the event loop.
    """
    admission = admission or admit(request, runtime, principal)
    grant = principal.grant or {}
    project = request.headers.get("x-geonemo-project-id", "default")
    if project != grant.get("project_id"):
        raise HTTPException(403, "outside workload project")
    if admission.lease == "refused":
        raise HTTPException(403, "outside assigned execution lease")
    # Route rules and the route's handler read the admission (P214).
    current_workload.set(admission)
    tools = admission.tools(grant.get("tools", []))
    allowed: frozenset[str] = frozenset()
    for routes in runtime_parts(runtime).workload_routes:
        named = routes(request, runtime, principal, body)
        if named is not None:
            allowed = named
            break
    if not tools.intersection(allowed):
        raise HTTPException(403, "tool is outside workload authority")
    if not getattr(allowed, "records_checked", False):
        _check_collections(request, grant, body)
    if admission.origin is not None:
        from ..events.models import Origin, publication_origin

        publication_origin.set(Origin.model_validate(admission.origin.model_dump()))


def _check_collections(request: Any, grant: dict[str, Any], body: dict[str, Any]) -> None:
    """The collections a request names must be the credential's."""
    collections = grant.get("collections", [])
    collection = (
        request.path_params.get("collection_id")
        or request.path_params.get("collection")
        or request.query_params.get("collection")
        or body.get("collection")
        or (body.get("source") or {}).get("collection")
    )
    if collection and collection not in collections:
        raise HTTPException(403, "outside workload collections")
    for record in body.get("records", []):
        if isinstance(record, dict) and record.get("collection") not in collections:
            raise HTTPException(403, "outside workload collections")


__all__ = ["admit", "authorize_workload"]
