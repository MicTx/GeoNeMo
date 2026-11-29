# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Product-safe fleet and per-agent monitoring views."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from geonemo.client.agent_records import (
    Agent,
    AgentActivity,
    AgentDeployment,
    AgentResourceSample,
    DeploymentLog,
    DeploymentStatus,
    ResourceAvailability,
    RunStatus,
)
from geonemo.client.agent_records import Run as DurableRun
from geonemo.client.trace_links import phoenix_trace_url
from geonemo.core.agent_service_reader import AgentServiceUnavailableError
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.conflicts import RecordNotFoundError

router = APIRouter(tags=["agent-monitoring"])
_TERMINAL_DEPLOYMENTS = {
    DeploymentStatus.FAILED,
    DeploymentStatus.STOPPED,
    DeploymentStatus.EXPIRED,
}


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class MonitoringRun(_ApiModel):
    id: str
    conversation_id: str
    deployment_id: str
    status: RunStatus
    input_message_id: str
    input_sequence: int = Field(ge=1)
    output_message_id: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    cancel_requested: bool = False
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class AgentMonitoringSummary(_ApiModel):
    agent: Agent
    deployment: AgentDeployment | None = None
    active_run: MonitoringRun | None = None
    last_run: MonitoringRun | None = None
    last_activity: AgentActivity | None = None
    last_output: str | None = None
    error_rate: float | None = Field(default=None, ge=0, le=1)
    calls: int = Field(default=0, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    reported_cost_usd: float | None = Field(default=None, ge=0)
    resources: ResourceAvailability


class FleetMonitoringResponse(_ApiModel):
    generated_at: datetime
    items: list[AgentMonitoringSummary]


class AgentMonitoringDetail(_ApiModel):
    generated_at: datetime
    summary: AgentMonitoringSummary
    deployments: list[AgentDeployment]
    deployment_logs: list[DeploymentLog]
    resource_history: list[AgentResourceSample]
    activities: list[AgentActivity]
    runs: list[AgentRunHistory]
    phoenix_trace_url: str | None = None


class AgentRunHistory(_ApiModel):
    """Durable run context available even when optional telemetry is absent."""

    run: MonitoringRun
    output: str | None = None


class RunActivityResponse(_ApiModel):
    run_id: str
    items: list[AgentActivity]


def _monitoring_store(runtime: Any):
    store = getattr(runtime, "agent_monitoring_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="agent monitoring is unavailable")
    return store


class _AgentServiceReads:
    """The reader, with its failures as HTTP answers: 503 when the agent service cannot
    answer, 422 when it refuses the request's values (an HTTP reader, #96)."""

    def __init__(self, reader: Any) -> None:
        self._reader = reader

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._reader, name)
        if not callable(method):
            return method

        def read(*args: Any, **kwargs: Any) -> Any:
            try:
                return method(*args, **kwargs)
            except AgentServiceUnavailableError as exc:
                raise HTTPException(status_code=503, detail="agent hosting is unavailable") from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        return read


def _agent_service(runtime: Any):
    """The agent service's reads (geonemo.core.agent_service_reader), or 503 without it."""
    reader = getattr(runtime, "agent_service_reader", None)
    if reader is None or not getattr(reader, "available", True):
        raise HTTPException(status_code=503, detail="agent hosting is unavailable")
    return _AgentServiceReads(reader)


def _availability(runtime: Any, sample: AgentResourceSample | None) -> ResourceAvailability:
    stale_after = float(getattr(runtime.settings, "agent_monitoring_stale_after_seconds", 45.0))
    return ResourceAvailability.from_sample(sample, stale_after_seconds=stale_after)


def _latest_deployment(rows: list[AgentDeployment]) -> AgentDeployment | None:
    if not rows:
        return None
    active = [row for row in rows if row.status not in _TERMINAL_DEPLOYMENTS]
    return max(active or rows, key=lambda row: (row.updated_at, row.created_at))


def _durable_runs(
    store: Any,
    *,
    agent_id: str,
    start: datetime,
    end: datetime | None = None,
    limit: int = 500,
) -> list[DurableRun]:
    list_runs = getattr(store, "list_runs", None)
    if not callable(list_runs):
        return []
    rows, _total = list_runs(
        agent_id=agent_id,
        from_time=start,
        to_time=end,
        limit=limit,
    )
    return rows


def _run_text(store: Any, run: DurableRun, message_id: str | None) -> str | None:
    if message_id is None:
        return None
    messages = getattr(store, "conversation_messages", None)
    if not callable(messages):
        return None
    try:
        message = next(
            (item for item in messages(run.conversation_id) if item.id == message_id),
            None,
        )
    except RecordNotFoundError:
        return None
    if message is None:
        return None
    # Monitoring is a summary surface; keep unexpectedly large transcripts bounded.
    return message.content[:16_384]


def _run_history(store: Any, runs: list[DurableRun]) -> list[AgentRunHistory]:
    return [
        AgentRunHistory(
            run=MonitoringRun.model_validate(run),
            output=_run_text(store, run, run.output_message_id),
        )
        for run in runs
    ]


def _summary(runtime: Any, agent: Agent) -> AgentMonitoringSummary:
    agents = _agent_service(runtime)
    monitoring = _monitoring_store(runtime)
    deployments = agents.list_deployments(agent.id)
    deployment = _latest_deployment(deployments)
    sample = monitoring.latest_sample(
        agent.id,
        deployment_id=deployment.id if deployment else None,
    )
    since = datetime.now(UTC) - timedelta(hours=24)
    activities = monitoring.activities(agent_id=agent.id, start=since, limit=1_000)
    runs = _durable_runs(agents, agent_id=agent.id, start=since)
    latest_run = runs[0] if runs else None
    active_run = next(
        (run for run in runs if run.status in {RunStatus.QUEUED, RunStatus.RUNNING}),
        None,
    )
    calls = len(runs) if runs else len(activities)
    failures = (
        sum(run.status == RunStatus.FAILED for run in runs)
        if runs
        else sum(activity.status.value == "failed" for activity in activities)
    )
    input_values = [item.input_tokens for item in activities if item.input_tokens is not None]
    output_values = [item.output_tokens for item in activities if item.output_tokens is not None]
    costs = [item.cost_usd for item in activities if item.cost_usd is not None]
    latest = activities[0] if activities else None
    last_output = next(
        (
            _run_text(agents, run, run.output_message_id)
            for run in runs
            if run.output_message_id is not None
        ),
        None,
    )
    return AgentMonitoringSummary(
        agent=agent,
        deployment=deployment,
        active_run=MonitoringRun.model_validate(active_run) if active_run else None,
        last_run=MonitoringRun.model_validate(latest_run) if latest_run else None,
        last_activity=latest,
        last_output=last_output or (latest.summary if latest else None),
        error_rate=failures / calls if calls else None,
        calls=calls,
        input_tokens=sum(input_values) if input_values else None,
        output_tokens=sum(output_values) if output_values else None,
        reported_cost_usd=sum(costs) if costs else None,
        resources=_availability(runtime, sample),
    )


@router.get(
    "/v1/agent-monitoring",
    response_model=FleetMonitoringResponse,
    summary="Get fleet monitoring summary",
)
def fleet_monitoring(runtime: RuntimeDep) -> FleetMonitoringResponse:
    """Returns a monitoring summary for every agent definition, with the time it was generated."""
    agents = _agent_service(runtime).list_agents()
    return FleetMonitoringResponse(
        generated_at=datetime.now(UTC),
        items=[_summary(runtime, agent) for agent in agents],
    )


@router.get(
    "/v1/agent-monitoring/events",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
    summary="Stream agent activity",
)
async def fleet_monitoring_events(
    request: Request,
    runtime: RuntimeDep,
    follow: bool = True,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> StreamingResponse:
    """Streams agent activity as `agent.activity` server-sent events, oldest first. `Last-Event-ID`
    resumes after an earlier event (400 when it is not an integer). With `follow=false` the stream
    ends after the backlog; otherwise it stays open and sends keepalives.
    """
    monitoring = _monitoring_store(runtime)
    try:
        cursor = int(last_event_id) if last_event_id else 0
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Last-Event-ID must be an integer") from exc

    async def events() -> AsyncIterator[str]:
        nonlocal cursor
        while True:
            start = datetime.fromtimestamp(cursor / 1_000_000, UTC) if cursor else None
            rows = monitoring.activities(start=start, limit=1_000)
            rows.sort(key=lambda row: (row.started_at, row.id))
            for row in rows:
                sequence = int(row.started_at.timestamp() * 1_000_000)
                if sequence <= cursor:
                    continue
                cursor = sequence
                data = json.dumps(row.model_dump(mode="json"), separators=(",", ":"))
                yield f"id: {cursor}\nevent: agent.activity\ndata: {data}\n\n"
            if not follow or await request.is_disconnected():
                return
            yield ": keepalive\n\n"
            await asyncio.sleep(2)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _phoenix_trace_url(
    runtime: Any, trace_id: str | None, *, project: str | None = None
) -> str | None:
    if not trace_id:
        return None
    settings = runtime.settings
    return phoenix_trace_url(
        endpoint=settings.phoenix_endpoint,
        public_endpoint=settings.public_phoenix_endpoint,
        project=project or settings.agent_phoenix_project,
        trace_id=trace_id,
    )


@router.get(
    "/v1/agent-monitoring/{agent_id}",
    response_model=AgentMonitoringDetail,
    summary="Get agent monitoring detail",
)
def agent_monitoring_detail(
    agent_id: str,
    runtime: RuntimeDep,
    deployment_id: str | None = None,
    run_id: str | None = None,
    from_time: datetime | None = None,
    to_time: datetime | None = None,
    max_points: Annotated[int, Query(ge=1, le=600)] = 600,
) -> AgentMonitoringDetail:
    """Returns one agent's monitoring detail and resource history for a window of at most seven days
    (default: the last seven), optionally for one deployment or run, with at most `max_points`
    points (up to 600). Returns 404 for an unknown agent and 422 when the window is longer than
    seven days.
    """
    now = datetime.now(UTC)
    end = to_time.astimezone(UTC) if to_time else now
    start = from_time.astimezone(UTC) if from_time else end - timedelta(days=7)
    if start > end or end - start > timedelta(days=7):
        raise HTTPException(status_code=422, detail="monitoring history is limited to seven days")
    agents = _agent_service(runtime)
    monitoring = _monitoring_store(runtime)
    try:
        agent = agents.get_agent(agent_id)
        deployments = agents.list_deployments(agent_id)
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    selected = (
        next((row for row in deployments if row.id == deployment_id), None)
        if deployment_id
        else _latest_deployment(deployments)
    )
    if deployment_id and selected is None:
        raise HTTPException(status_code=404, detail="deployment was not found for this agent")
    logs = agents.deployment_logs(selected.id) if selected else []
    activities = monitoring.activities(
        agent_id=agent_id,
        run_id=run_id,
        start=start,
        end=end,
        limit=1_000,
    )
    if deployment_id:
        activities = [item for item in activities if item.deployment_id == deployment_id]
    runs = _durable_runs(agents, agent_id=agent_id, start=start, end=end)
    if deployment_id:
        runs = [item for item in runs if item.deployment_id == deployment_id]
    if run_id:
        runs = [item for item in runs if item.id == run_id]
    trace = next((item.trace_id for item in activities if item.trace_id), None)
    receipt = next((run for run in runs if run.trace_id == trace), None) if trace else None
    saved_context = getattr(receipt, "trace_context", None)
    trace_link = getattr(receipt, "trace_url", None)
    if not trace_link:
        trace_link = (
            _phoenix_trace_url(runtime, trace, project=saved_context.phoenix_project)
            if saved_context
            else _phoenix_trace_url(runtime, trace)
        )
    return AgentMonitoringDetail(
        generated_at=now,
        summary=_summary(runtime, agent),
        deployments=deployments,
        deployment_logs=logs,
        resource_history=monitoring.resource_history(
            agent_id,
            start=start,
            end=end,
            deployment_id=deployment_id,
            run_id=run_id,
            max_points=max_points,
        ),
        activities=activities,
        runs=_run_history(agents, runs),
        phoenix_trace_url=trace_link,
    )


@router.get(
    "/v1/runs/{run_id}/activity", response_model=RunActivityResponse, summary="List run activity"
)
def run_activity(run_id: str, runtime: RuntimeDep) -> RunActivityResponse:
    """Lists the recorded activity of one run, up to 1,000 entries."""
    store = _monitoring_store(runtime)
    return RunActivityResponse(run_id=run_id, items=store.activities(run_id=run_id, limit=1_000))
