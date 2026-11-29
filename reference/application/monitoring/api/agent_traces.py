# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paginated execution identities and shared work, independent of Phoenix uptime."""

import json
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from pydantic import AwareDatetime

from geonemo.client.trace_links import (
    phoenix_session_url,
    phoenix_trace_url,
    project_url_from_trace_url,
)
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.conflicts import RecordNotFoundError
from geonemo.reference.application.monitoring.client.agent_traces import (
    AgentTrace,
    AgentTracePage,
    AgentTraceRelations,
)

from .agent_monitoring import _agent_service

router = APIRouter(tags=["agent-traces"])


def _trace(store, run, public_link=None):
    trace_url = run.trace_url or public_link
    project_url = project_url_from_trace_url(trace_url)
    condition = None
    if run.trace_context:
        identity = run.trace_context
        key = "agent_instance_id" if identity.agent_instance_id else "agent_id"
        value = identity.agent_instance_id or identity.agent_id
        condition = f'metadata["geonemo"]["{key}"] == {json.dumps(value)}'
    return AgentTrace(
        run_id=run.id,
        context=run.trace_context,
        status=run.status,
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
        trace_id=run.trace_id,
        trace_available=bool(run.trace_id and project_url),
        phoenix_url=trace_url if project_url else None,
        phoenix_project_url=project_url,
        phoenix_filter=condition,
        relations=store.run_trace_relations(run.id),
    )


def _summaries(runtime, store, rows):
    # Resolve missing first-turn links once per project, without mutating receipts.
    # Native batches can reach Phoenix after the execution result is committed.
    projects = {}
    result = []
    for run in rows:
        link = None
        identity = run.trace_context
        if (
            not run.trace_url
            and run.trace_id
            and identity
            and identity.environment == runtime.settings.environment_identity
        ):
            project = identity.phoenix_project
            if project not in projects:
                projects[project] = project_url_from_trace_url(
                    phoenix_trace_url(
                        endpoint=getattr(runtime.settings, "phoenix_endpoint", None),
                        public_endpoint=runtime.settings.public_phoenix_endpoint,
                        project=project,
                        trace_id=run.trace_id,
                    )
                )
            if projects[project]:
                from urllib.parse import quote

                link = projects[project] + "/traces/" + quote(run.trace_id, safe="")
        result.append(_trace(store, run, link))
    return result


@router.get("/v1/agent-traces", response_model=AgentTracePage, summary="List agent traces")
def traces(
    runtime: RuntimeDep,
    project_id: str | None = None,
    agent_id: str | None = None,
    agent_instance_id: str | None = None,
    release_id: str | None = None,
    deployment_id: str | None = None,
    conversation_id: str | None = None,
    workflow_execution_id: str | None = None,
    status: str | None = None,
    from_time: AwareDatetime | None = None,
    to_time: AwareDatetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Lists agent runs with their trace identity, filtered by project, agent, instance, release,
    deployment, conversation, workflow execution, status and time range, and paged by `limit` (at
    most 500) and `offset`. Returns 422 for an invalid status or a reversed time range.
    """
    from geonemo.client.agent_records import RunStatus

    try:
        run_status = RunStatus(status) if status is not None else None
    except ValueError as exc:
        raise HTTPException(422, "invalid execution status") from exc
    if from_time and to_time and from_time > to_time:
        raise HTTPException(422, "from_time must precede to_time")
    store = _agent_service(runtime)
    rows, total = store.list_runs(
        project_id=project_id,
        agent_id=agent_id,
        agent_instance_id=agent_instance_id,
        release_id=release_id,
        deployment_id=deployment_id,
        conversation_id=conversation_id,
        workflow_execution_id=workflow_execution_id,
        status=run_status,
        from_time=from_time,
        to_time=to_time,
        limit=limit,
        offset=offset,
    )
    return AgentTracePage(
        items=_summaries(runtime, store, rows), total=total, limit=limit, offset=offset
    )


@router.get(
    "/v1/agent-traces/{run_id}/relations",
    response_model=AgentTraceRelations,
    summary="Get agent trace relations",
)
def relations(
    run_id: str,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Returns one run with its trace relations and the runs related to it, paged by `limit` (at
    most 500) and `offset`. Returns 404 when the run does not exist.
    """
    store = _agent_service(runtime)
    try:
        UUID(run_id)
    except ValueError as exc:
        raise HTTPException(404, "execution was not found") from exc
    try:
        run = store.get_run(run_id)
        associations = store.run_trace_relations(run_id)
    except RecordNotFoundError as exc:
        raise HTTPException(404, "execution was not found") from exc
    rows, total = store.list_runs(related_to_run_id=run_id, limit=limit, offset=offset)
    selected = _summaries(runtime, store, [run])[0]
    if run.trace_context and run.trace_id:
        selected.phoenix_session_url = phoenix_session_url(
            endpoint=getattr(runtime.settings, "phoenix_endpoint", None),
            public_endpoint=runtime.settings.public_phoenix_endpoint,
            session_id=run.trace_context.session_id,
        )
    return AgentTraceRelations(
        run=selected,
        run_id=run_id,
        relations=associations,
        related_runs=_summaries(runtime, store, rows),
        total=total,
        limit=limit,
        offset=offset,
    )
