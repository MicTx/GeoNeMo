# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replayable API calls for an orchestration's durable tasks (design rule R4, P29, P213).

A durable task's retry must get the same result as its first attempt. When the request
being served is a durable task's (the orchestration's admission says so, see
``orchestration.current_workload``), the toolkit's APIs record its calls through the
orchestration port: work the task waits on, the artifact it publishes and the catalog
pages it is given. For any other caller each call runs directly.

The logic is here once, over the port's primitives, so a process that runs the agent
service in process and one that reaches it over HTTP behave the same. A frozen publication
and a replayed page are looked up first; when none is stored, the toolkit computes one and
stores it unless another attempt stored one meanwhile, and every attempt then uses the
first one stored.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException

from geonemo.client.orchestration import (
    FreezePublicationRequest,
    RecordCallRequest,
    publication_key,
)

from .access.context import current_principal
from .conflicts import ConflictError
from .orchestration import OrchestrationUnavailableError, orchestration, workload_for
from .parts import runtime_parts


def _durable(runtime: Any, principal: Any = None):
    """The port and the admission when the request being served is a durable task's."""
    port = orchestration(runtime)
    if port is None:
        return None, None
    workload = workload_for(principal if principal is not None else current_principal.get())
    if workload is None or workload.instance is None or not workload.instance.durable:
        return None, None
    return port, workload


def _unavailable(exc: OrchestrationUnavailableError) -> HTTPException:
    return HTTPException(503, "durable execution records are unavailable")


def record_call(
    runtime: Any, principal: Any, kind: str, resource_id: str, *, receipt: Any = None
) -> Any:
    """Record work a durable task waits on, such as a detection run, by ``kind`` and ID."""
    port, workload = _durable(runtime, principal)
    if port is None:
        return None
    try:
        return port.record_call(
            workload.deployment_id,
            RecordCallRequest(kind=kind, resource_id=resource_id, receipt=receipt),
        )
    except OrchestrationUnavailableError as exc:
        raise _unavailable(exc) from exc


def freeze_publication(runtime: Any, artifact: Any, key: str) -> tuple[Any, Any]:
    """The artifact to commit and an identity for ``publication_committed`` (or None).

    A durable task's retry commits the artifact frozen on its first attempt. The first
    attempt runs the parts' publication checks and the GKB's validation before freezing.
    """
    port, workload = _durable(runtime)
    if port is None:
        return artifact, None
    instance = workload.instance
    if not instance.publication_requested or artifact.metadata["project_id"] != instance.project_id:
        raise ConflictError("publication is outside instance authority")
    identity = (workload.deployment_id, publication_key(key))
    try:
        frozen = port.publication(*identity)
        if frozen is None:
            _require_checks(runtime, workload, artifact)
            for check in runtime_parts(runtime).publication_checks:
                artifact = check(runtime, workload, artifact)
            runtime.validate_artifact(artifact.markdown)
            frozen = port.freeze_publication(
                *identity,
                FreezePublicationRequest(
                    artifact_id=artifact.artifact_id, markdown=artifact.markdown
                ),
            )
    except OrchestrationUnavailableError as exc:
        raise _unavailable(exc) from exc
    if frozen.artifact_id != artifact.artifact_id:
        raise ConflictError("publication identity changed on retry")
    if frozen.markdown != artifact.markdown:
        artifact = runtime.artifact_parser(frozen.markdown)
    return artifact, identity


def _require_checks(runtime: Any, workload: Any, artifact: Any) -> None:
    """Refuse an extension whose evidence needs a check that no loaded part provides.

    The orchestration names them from its use cases (``evidence_extensions``), and the
    part that checks them claims them, so a deployment without that part refuses the
    publication rather than freezing it unchecked (decision P213).
    """
    checked = tuple(runtime_parts(runtime).checked_extensions)
    for name in (artifact.metadata.get("extensions") or {}):
        needed = any(name.startswith(prefix) for prefix in workload.evidence_extensions)
        if needed and not any(name.startswith(prefix) for prefix in checked):
            raise ConflictError(f"a {name} publication needs the part that checks its evidence")


def publication_committed(runtime: Any, identity: Any, receipt: Any) -> None:
    """Record the receipt of a commit that ``freeze_publication`` froze."""
    if identity is None:
        return
    port = orchestration(runtime)
    if port is None:
        return
    try:
        port.publication_committed(*identity, receipt.to_dict())
    except OrchestrationUnavailableError as exc:
        raise _unavailable(exc) from exc


def page_identity(runtime: Any, kind: str, task_id: str, request: Any) -> Any:
    """An identity for a durable task's page request, or None for any other caller.

    The request's task is the one whose lease the admission checked, so its activation
    keys the page.
    """
    port, workload = _durable(runtime)
    if port is None or workload.activation_id is None or not task_id:
        return None
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    return workload.deployment_id, kind, workload.activation_id, digest


def replay_page(runtime: Any, identity: Any, compute: Callable[[], Any]) -> Any:
    """The page saved for ``identity``, or ``compute()``'s JSON page, saved first."""
    port = orchestration(runtime)
    if port is None or identity is None:
        return compute()
    try:
        saved = port.page(*identity)
        if saved is not None:
            return saved.page
        return port.save_page(*identity, compute()).page
    except OrchestrationUnavailableError as exc:
        raise _unavailable(exc) from exc


__all__ = [
    "freeze_publication",
    "page_identity",
    "publication_committed",
    "record_call",
    "replay_page",
]
