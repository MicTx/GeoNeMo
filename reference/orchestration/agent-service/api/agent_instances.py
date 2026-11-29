# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent launches, durable state, and read-only per-instance monitoring."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import Field, field_validator, model_validator

from geonemo.client._models import WireModel
from geonemo.client.agent_records import AgentActivity, AgentResourceSample, ResourceAvailability
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.idempotency import validate_idempotency_key
from geonemo.reference.orchestration.agent_service import admission
from geonemo.reference.orchestration.agent_service.client.agent_execution import AgentTask
from geonemo.reference.orchestration.agent_service.failures import AgentFailure, explain_failure
from geonemo.reference.orchestration.agent_service.models import (
    AgentInstance,
    AgentLifecycle,
    DeploymentStatus,
    RunStatus,
)
from geonemo.reference.orchestration.agent_service.store import (
    AgentConflictError,
    AgentNotFoundError,
)
from geonemo.reference.orchestration.agent_service.tool_requirements import for_runtime

from ..events.wake_models import WakePolicy
from .agent_definitions import (
    SaveAgentDefinitionRequest,
    _ApiModel,
    _prepare_local_definition,
    _store,
)
from .agents import (
    CreateDeploymentRequest,
    CreateRunRequest,
    Run,
    _queue_turn,
    _require_inference_inputs,
    _validate_datasets,
)

router = APIRouter(tags=["agent-instances"])


def _ready_collections(runtime: Any) -> frozenset[str]:
    """The ready collections, as ``GET /v1/catalog/collections`` lists them for the caller.

    Read through the toolkit inventory that knowledge attaches; the agent service does not
    import knowledge (rule R1, decision P156).
    """
    inventory = getattr(runtime, "toolkit_inventory", None)
    if inventory is None:
        raise HTTPException(503, "authoritative collection inventory is unavailable")
    return inventory.ready_collections()


# The retired regional missions' launch criteria (#91). Launch still parses them, so a
# request that carries them gets the same answer as before: 422 when invalid, otherwise
# 409 because the mode is retired. The model moved here from the client, unchanged, so
# the launch request's schema is the same (decision P114).
class RegionalMissionCriteria(WireModel):
    """User criteria only; routing scope comes from the owning instance."""

    region: dict[str, Any]
    filters: dict[str, str] = Field(default_factory=lambda: {"product": "S2MSI2A"})

    @field_validator("region", mode="before")
    @classmethod
    def _region(cls, value):
        if not isinstance(value, dict) or set(value) != {"type", "coordinates"}:
            raise ValueError("region must be a GeoJSON Polygon or MultiPolygon")
        if value["type"] not in {"Polygon", "MultiPolygon"}:
            raise ValueError("region must be a GeoJSON Polygon or MultiPolygon")
        polygons = [value["coordinates"]] if value["type"] == "Polygon" else value["coordinates"]
        if not isinstance(polygons, list) or not polygons:
            raise ValueError("region must have nonempty polygons")
        positions = []
        for polygon in polygons:
            if not isinstance(polygon, list) or not polygon:
                raise ValueError("region must have nonempty rings")
            for ring in polygon:
                if not isinstance(ring, list) or len(ring) < 4 or ring[0] != ring[-1]:
                    raise ValueError("region rings must be closed")
                positions.extend(ring)
                if len(positions) > 4096:
                    raise ValueError("region exceeds the vertex limit")
        for position in positions:
            if not isinstance(position, list) or len(position) != 2:
                raise ValueError("region requires two-dimensional WGS84 positions")
            if any(
                isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n)
                for n in position
            ):
                raise ValueError("region coordinates must be finite numbers")
            if not -180 <= position[0] <= 180 or not -90 <= position[1] <= 90:
                raise ValueError("region coordinates are outside WGS84")
        if max(p[0] for p in positions) - min(p[0] for p in positions) >= 180:
            raise ValueError("region must not cross the antimeridian")
        return value

    @field_validator("filters", mode="before")
    @classmethod
    def _filters(cls, value):
        if not isinstance(value, dict) or set(value) - {
            "platform",
            "sensor",
            "modality",
            "product",
        }:
            raise ValueError("regional filters must be exact instrument/platform/product metadata")
        if any(not isinstance(v, str) or not v.strip() or len(v) > 128 for v in value.values()):
            raise ValueError("regional filters must be bounded nonempty strings")
        return value


class LaunchAgentInstanceRequest(CreateDeploymentRequest):
    wake_policy: WakePolicy | None = None
    run_immediately: bool = True
    work_mode: Literal["interactive", "collection_vessel_reports"] = "interactive"
    publication_requested: bool = False
    regional_criteria: RegionalMissionCriteria | None = None
    agent_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=128)
    initial_prompt: str = Field(min_length=1, max_length=100_000)
    swarm_name: str | None = Field(default=None, max_length=128)
    specialization: SaveAgentDefinitionRequest
    ttl_seconds: int | None = Field(default=28_800, ge=3_600, le=86_400)
    collections: list[str] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def managed_defaults(self):
        if self.regional_criteria is not None:
            from shapely.geometry import shape

            geometry = shape(self.regional_criteria.region)
            if self.work_mode != "collection_vessel_reports" or len(self.collections) != 1:
                raise ValueError("regional missions require managed work in one scoped collection")
            if geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
                raise ValueError("regional mission requires a valid positive-area polygon")
        if self.work_mode == "collection_vessel_reports":
            if len(self.collections) > 32 or any(len(name) > 128 for name in self.collections):
                raise ValueError("managed scope supports at most 32 bounded collection names")
            if len(self.project_id) > 128:
                raise ValueError("managed scope project identity exceeds 128 characters")
            if not self.publication_requested:
                raise ValueError("managed collection reports require explicit publication intent")
            if "ttl_seconds" not in self.model_fields_set:
                self.ttl_seconds = None
        return self

    @field_validator("name", "initial_prompt")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value


class InstanceView(_ApiModel):
    datasets: list[str] = Field(default_factory=list)
    event_wakes_available: bool = False
    wake_policy: WakePolicy | None = None
    sleep_reason: str | None = None
    sleeping_since: datetime | None = None
    pending_wake_deadline: datetime | None = None
    last_wake_outcome: str | None = None
    can_control: bool = False
    work_mode: Literal["interactive", "collection_vessel_reports"] = "interactive"
    execution_contract: str | None = None
    run_immediately: bool = True
    publication_requested: bool = False
    id: str
    name: str
    agent_id: str
    definition_name: str
    release_id: str
    definition_digest: str
    deployment_id: str
    conversation_id: str | None
    initial_prompt: str
    project_id: str
    collections: list[str]
    swarm_name: str | None
    ttl_seconds: int | None
    specialization: dict[str, Any]
    status: str
    error: str | None
    active_run: Run | None
    last_run: Run | None
    current_prompt: str | None
    resources: ResourceAvailability
    last_activity: AgentActivity | None
    created_at: datetime
    updated_at: datetime


class InstanceAccepted(_ApiModel):
    instance: InstanceView
    detail_url: str


class InstancePage(_ApiModel):
    items: list[InstanceView]
    total: int
    limit: int
    offset: int
    generated_at: datetime


class InstanceWork(_ApiModel):
    run: Run
    prompt: str | None
    output: str | None


class InstanceHistory(_ApiModel):
    items: list[InstanceWork]
    total: int
    limit: int
    offset: int


class InstanceDetail(_ApiModel):
    instance: InstanceView
    resource_history: list[AgentResourceSample]
    activities: list[AgentActivity]


class MonitoredInstanceView(InstanceView):
    failure: AgentFailure | None = None


class MonitoredInstancePage(InstancePage):
    items: list[MonitoredInstanceView]


class MonitoredInstanceWork(InstanceWork):
    failure: AgentFailure | None = None


class MonitoredInstanceHistory(InstanceHistory):
    items: list[MonitoredInstanceWork]


class MonitoredInstanceDetail(InstanceDetail):
    instance: MonitoredInstanceView


class InstanceMetadata(_ApiModel):
    name: str = Field(min_length=1, max_length=128)
    swarm_name: str | None = Field(default=None, max_length=128)

    @field_validator("name")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name must not be blank")
        return value


def _availability(runtime, sample: AgentResourceSample | None) -> ResourceAvailability:
    stale_after = float(getattr(runtime.settings, "agent_monitoring_stale_after_seconds", 45.0))
    return ResourceAvailability.from_sample(sample, stale_after_seconds=stale_after)


def _run_text(store, run: Run, message_id: str | None) -> str | None:
    """A run's message, bounded for display. Monitoring shows runs the same way."""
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
    except AgentNotFoundError:
        return None
    if message is None:
        return None
    return message.content[:16_384]


def _public_run(run) -> Run | None:
    if run is None:
        return None
    return Run.model_validate(run).model_copy(
        update={
            "platform_session_id": None,
            "error": "Task failed. Execution details are retained in host logs."
            if run.error
            else None,
        }
    )


def _public_prompt(text: str | None) -> str | None:
    if text is None:
        return None
    try:
        descriptor = json.loads(text)
    except (ValueError, TypeError):
        return text
    if isinstance(descriptor, dict) and (
        descriptor.get("schema_version") == "geonemo-collection-task/v1"
        or descriptor.get("execution_contract") == "geonemo-agent-execution/v1"
    ):
        descriptor.pop("assignment_token", None)
        return json.dumps(descriptor, sort_keys=True)
    return text


def _public_output(text: str | None, prompt: str | None) -> str | None:
    if text is None or prompt is None:
        return text
    try:
        descriptor = json.loads(prompt)
    except (ValueError, TypeError):
        return text
    token = descriptor.get("assignment_token") if isinstance(descriptor, dict) else None
    return text.replace(token, "[redacted]") if isinstance(token, str) and token else text


def _run_failure(runtime, run, instance) -> AgentFailure | None:
    if run.status != RunStatus.FAILED:
        return None
    return explain_failure(
        run.error,
        missing_collections=(
            not instance.collections
            and for_runtime(runtime).requires_collections(
                instance.specialization.get("allowed_tools", [])
            )
        ),
        run_id=run.id,
        occurred_at=run.completed_at,
        trace_id=run.trace_id,
    )


def _view(runtime, instance: AgentInstance, request=None) -> MonitoredInstanceView:
    store = _store(runtime)
    deployment = store.get_deployment(instance.deployment_id)
    runs, _ = store.instance_runs(instance.id, limit=1)
    # Current work has no time-window cutoff, even for a days-long task.
    active = None
    for status in (RunStatus.RUNNING, RunStatus.QUEUED):
        current = store.instance_active_run(instance.id, status=status)
        if current:
            active = current
            break
    status = deployment.status.value
    if deployment.status in {DeploymentStatus.PENDING, DeploymentStatus.DEPLOYING}:
        status = "starting"
    elif deployment.status == DeploymentStatus.HEALTHY:
        status = (
            ("working" if active.status == RunStatus.RUNNING else "queued") if active else "idle"
        )
        if (
            instance.work_mode == "interactive"
            and instance.run_immediately
            and instance.initial_prompt
            and not instance.initial_run_id
            and not instance.error
        ):
            status = "starting"
    wake_service = getattr(runtime, "agent_wakes", None)
    waiting = wake_service.state(instance.id) if wake_service else None
    if deployment.status == DeploymentStatus.HEALTHY and not active:
        if waiting and waiting.status in {"sleeping", "queued", "working"}:
            status = waiting.status
    execution = getattr(runtime, "agent_execution", None)
    if deployment.status == DeploymentStatus.HEALTHY and execution and execution.durable(instance):
        paused, task_states = execution.summary(instance.id)
        if paused:
            status = "paused"
        elif "needs_attention" in task_states:
            status = "needs_attention"
        elif not active and "ready" in task_states:
            status = "queued"
        elif not active and "waiting" in task_states:
            status = "sleeping"
    monitor = getattr(runtime, "agent_monitoring_store", None)
    sample, activity = None, None
    if monitor:
        try:
            sample = monitor.latest_sample(instance.agent_id, deployment_id=deployment.id)
            activities = monitor.activities(deployment_id=deployment.id, limit=1)
            activity = activities[0] if activities else None
        except Exception:  # noqa: BLE001 - optional observations cannot hide durable state
            pass
    failure = None
    if instance.error:
        failure = explain_failure(instance.error, stage="session")
    elif deployment.error:
        failure = explain_failure(deployment.error, stage="deployment")
    elif runs and not active:
        failure = _run_failure(runtime, runs[0], instance)
    return MonitoredInstanceView(
        failure=failure,
        execution_contract=instance.execution_contract,
        run_immediately=instance.run_immediately,
        **{
            k: getattr(instance, k)
            for k in (
                "id",
                "name",
                "agent_id",
                "release_id",
                "definition_digest",
                "deployment_id",
                "conversation_id",
                "initial_prompt",
                "work_mode",
                "publication_requested",
                "project_id",
                "collections",
                "datasets",
                "swarm_name",
                "ttl_seconds",
                "specialization",
                "created_at",
                "updated_at",
            )
        },
        can_control=(
            not runtime.settings.auth_enabled
            or bool(
                request
                and deployment.owner_id == request.state.principal.user_id
                and "agents:control" in request.state.principal.scopes
            )
        ),
        event_wakes_available=runtime.settings.agent_event_wakes_enabled,
        wake_policy=waiting.policy if waiting and waiting.initialized else None,
        sleep_reason=waiting.sleep_reason if waiting else None,
        sleeping_since=waiting.sleeping_since if waiting else None,
        pending_wake_deadline=waiting.pending.deadline if waiting and waiting.pending else None,
        last_wake_outcome=waiting.last_outcome if waiting else None,
        definition_name=store.get_agent(instance.agent_id).name,
        status=status,
        error=(
            "session_provisioning_failed"
            if instance.error
            else "deployment_failed"
            if deployment.error
            else None
        ),
        active_run=_public_run(active),
        last_run=_public_run(runs[0]) if runs else None,
        current_prompt=_public_prompt(_run_text(store, active, active.input_message_id))
        if active
        else None,
        resources=_availability(runtime, sample),
        last_activity=activity,
    )


def _http_error(exc):
    return HTTPException(
        status_code=404 if isinstance(exc, AgentNotFoundError) else 409, detail=str(exc)
    )


@router.post(
    "/v1/agent-instances",
    response_model=InstanceAccepted,
    status_code=202,
    response_model_exclude_defaults=True,
    summary="Launch agent instance",
)
def launch_instance(
    request: Request,
    body: LaunchAgentInstanceRequest,
    runtime: RuntimeDep,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
):
    """Launches an agent instance and returns 202 with it and its detail URL. The `Idempotency-Key`
    header is required: a repeat returns the original instance and reuse with a different request
    returns 409. The agent must be active and its release must carry the execution contract (409
    otherwise). Returns 422 when required collections are missing or unavailable.
    """
    store = _store(runtime)
    try:
        from geonemo.reference.orchestration.agent_service.execution import (
            EXECUTION_CONTRACT,
            LIFECYCLE_TOOLS,
            RETIRED_MESSAGE,
        )

        if body.work_mode != "interactive" or body.regional_criteria is not None:
            raise AgentConflictError(RETIRED_MESSAGE)
        raw_key = validate_idempotency_key(idempotency_key)
        key = hashlib.sha256(
            (request.state.principal.user_id + "\0" + raw_key).encode()
        ).hexdigest()
        digest = hashlib.sha256(
            json.dumps(
                body.model_dump(
                    mode="json", exclude={"wake_policy"} if body.wake_policy is None else set()
                ),
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        existing = store.find_instance_launch(key)
        if existing:
            if existing.request_digest != digest:
                raise AgentConflictError("launch idempotency key was used with a different request")
            if body.wake_policy is not None:
                wakes = _wake_service(runtime)
                if not wakes.state(existing.id).initialized:
                    # Replay an interrupted launch without overwriting a policy
                    # the owner subsequently changed on the existing instance.
                    wakes.configure(existing.id, body.wake_policy, catch_up=False)
            return InstanceAccepted(
                instance=_view(runtime, existing, request),
                detail_url=f"/v1/agent-instances/{existing.id}",
            )
        agent = store.get_agent(body.agent_id)
        if agent.lifecycle != AgentLifecycle.ACTIVE:
            raise AgentConflictError("new instances require an active starting definition")
        base, admitted, _ = _prepare_local_definition(
            runtime, agent, body.specialization, release_id=body.release_id
        )
        execution_contract = base.ci_provenance.get("execution_contract")
        if execution_contract is not None:
            if (
                execution_contract != EXECUTION_CONTRACT
                or base.ci_provenance.get("scope_contract") != "geonemo-agent-scope/v3"
                or not LIFECYCLE_TOOLS <= set(base.allowed_tools)
                or not LIFECYCLE_TOOLS <= set(admitted.allowed_tools)
            ):
                raise AgentConflictError(
                    "release lacks the generic execution contract or lifecycle tools; "
                    "select a rebuilt release"
                )
            if getattr(runtime, "agent_execution", None) is None:
                raise AgentConflictError("durable agent execution is unavailable")
        elif for_runtime(runtime).retired(admitted.allowed_tools):
            raise AgentConflictError(
                "release uses retired specialized tools; select a rebuilt generic execution release"
            )
        elif LIFECYCLE_TOOLS & set(admitted.allowed_tools):
            raise AgentConflictError(
                "lifecycle tools require a release with generic execution provenance"
            )
        policy = body.wake_policy
        if policy is not None:
            _wake_service(runtime, policy)
            if policy.gkb_project_changes and "gkb_read" not in admitted.allowed_tools:
                raise AgentConflictError(
                    "GKB wake policy requires the existing gkb_read capability"
                )
        _validate_datasets(runtime, body.datasets)
        needs_collections = for_runtime(runtime).requires_collections(admitted.allowed_tools)
        if needs_collections and not body.collections:
            raise HTTPException(
                422, "Select at least one imagery collection for this agent's selected tools."
            )
        # The same ready collection inventory used by the dropdown is authoritative.
        available = _ready_collections(runtime) if body.collections else frozenset()
        missing = set(body.collections) - available
        if missing:
            raise HTTPException(422, f"collections are unavailable: {', '.join(sorted(missing))}")
        if body.model_id != body.specialization.model_id:
            raise HTTPException(422, "launch model must match specialization")
        binding = (
            runtime.inference.binding(request.state.principal, body.connection_id, body.model_id)
            if runtime.settings.auth_enabled
            else {}
        )
        if runtime.settings.auth_enabled:
            _require_inference_inputs(binding, admitted.allowed_tools, for_runtime(runtime))
            binding["runtime_transport"] = admission.verify_runtime_transport(admitted.archive)
            binding["settings"] = {"temperature": body.specialization.temperature}
            binding["effective_config"] = admitted.config
        if getattr(runtime, "embedding_service", None) is not None:
            binding["embedding"] = runtime.embedding_service.snapshot(
                request.state.principal, body.embedding
            )
        binding["publication_requested"] = body.publication_requested
        row = store.create_instance(
            owner_id=request.state.principal.user_id,
            inference_binding=binding,
            base=base,
            admitted=admitted,
            name=body.name,
            specialization=body.specialization.model_dump(mode="json"),
            initial_prompt=body.initial_prompt,
            project_id=body.project_id,
            collections=body.collections,
            datasets=body.datasets,
            swarm_name=body.swarm_name or None,
            ttl_seconds=body.ttl_seconds,
            execution_contract=execution_contract,
            run_immediately=body.run_immediately,
            work_mode=body.work_mode,
            publication_requested=body.publication_requested,
            regional_criteria=(
                body.regional_criteria.model_dump(mode="json")
                if body.regional_criteria is not None
                else None
            ),
            request_digest=digest,
            idempotency_key=key,
        )
        if policy is not None:
            _wake_service(runtime, policy).configure(row.id, policy, catch_up=False)
        return InstanceAccepted(
            instance=_view(runtime, row, request), detail_url=f"/v1/agent-instances/{row.id}"
        )
    except (AgentNotFoundError, AgentConflictError) as exc:
        raise _http_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get(
    "/v1/agent-instance-monitoring",
    response_model=MonitoredInstancePage,
    response_model_exclude_defaults=True,
    summary="List monitored agent instances",
)
@router.get(
    "/v1/agent-instances",
    response_model=InstancePage,
    response_model_exclude_defaults=True,
    summary="List agent instances",
)
def list_instances(
    runtime: RuntimeDep,
    agent_id: str | None = None,
    live_only: bool = False,
    search: Annotated[str, Query(max_length=256)] = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    request: Request = None,
):
    """Lists instances, optionally for one agent, live ones only (`live_only`) or matching a
    `search` string. Paged by `limit` (at most 100) and `offset`. The monitoring path returns the
    same list with each instance's failure, if any.
    """
    rows, total = _store(runtime).list_instances(
        agent_id=agent_id, live_only=live_only, search=search, limit=limit, offset=offset
    )
    return MonitoredInstancePage(
        items=[_view(runtime, r, request) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
        generated_at=datetime.now(UTC),
    )


@router.get(
    "/v1/agent-instance-monitoring/{instance_id}",
    response_model=MonitoredInstanceDetail,
    response_model_exclude_defaults=True,
    summary="Get monitored agent instance",
)
@router.get(
    "/v1/agent-instances/{instance_id}",
    response_model=InstanceDetail,
    response_model_exclude_defaults=True,
    summary="Get agent instance",
)
def get_instance(instance_id: str, runtime: RuntimeDep, request: Request = None):
    """Returns one instance with its deployment state, and its recent resource history and activity
    when monitoring is available. The monitoring path also reports the instance's failure, if any.
    Returns 404 for an unknown instance.
    """
    try:
        row = _store(runtime).get_instance(instance_id)
        history, activities = [], []
        monitor = getattr(runtime, "agent_monitoring_store", None)
        if monitor:
            try:
                end = datetime.now(UTC)
                history = monitor.resource_history(
                    row.agent_id,
                    deployment_id=row.deployment_id,
                    start=end - timedelta(days=7),
                    end=end,
                )
                activities = monitor.activities(deployment_id=row.deployment_id, limit=100)
            except Exception:  # noqa: BLE001 - durable history remains readable
                pass
        return MonitoredInstanceDetail(
            instance=_view(runtime, row, request), resource_history=history, activities=activities
        )
    except AgentNotFoundError as exc:
        raise _http_error(exc) from exc


@router.get(
    "/v1/agent-instance-monitoring/{instance_id}/history",
    response_model=MonitoredInstanceHistory,
    summary="List monitored agent instance history",
)
@router.get(
    "/v1/agent-instances/{instance_id}/history",
    response_model=InstanceHistory,
    summary="List agent instance history",
)
def instance_history(
    instance_id: str,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Lists the runs an instance has performed, paged by `limit` (at most 100) and `offset`. The
    monitoring path also reports each run's failure, if any. Returns 404 for an unknown instance.
    """
    try:
        store = _store(runtime)
        instance = store.get_instance(instance_id)
        runs, total = store.instance_runs(instance_id, limit=limit, offset=offset)
        return MonitoredInstanceHistory(
            items=[
                MonitoredInstanceWork(
                    failure=_run_failure(runtime, r, instance),
                    run=_public_run(r),
                    prompt=_public_prompt(_run_text(store, r, r.input_message_id)),
                    output=_public_output(
                        _run_text(store, r, r.output_message_id),
                        _run_text(store, r, r.input_message_id),
                    ),
                )
                for r in runs
            ],
            total=total,
            limit=limit,
            offset=offset,
        )
    except AgentNotFoundError as exc:
        raise _http_error(exc) from exc


@router.patch(
    "/v1/agent-instances/{instance_id}",
    response_model=InstanceView,
    response_model_exclude_defaults=True,
    summary="Update agent instance",
)
def update_instance(instance_id: str, body: InstanceMetadata, runtime: RuntimeDep):
    """Renames an instance or sets its swarm name; an empty swarm name clears it. Returns 404 for an
    unknown instance.
    """
    try:
        row = _store(runtime).update_instance(
            instance_id, name=body.name, swarm_name=body.swarm_name or None
        )
        return _view(runtime, row)
    except AgentNotFoundError as exc:
        raise _http_error(exc) from exc


@router.post(
    "/v1/agent-instances/{instance_id}/tasks",
    response_model=Run | AgentTask,
    status_code=202,
    summary="Submit instance task",
)
def submit_task(
    instance_id: str,
    body: CreateRunRequest,
    runtime: RuntimeDep,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
):
    """Queues follow-up work for an interactive instance and returns 202. The `Idempotency-Key`
    header is required. Returns 409 when the instance is not interactive or is not yet available for
    follow-up work.
    """
    try:
        row = _store(runtime).get_instance(instance_id)
        if row.work_mode != "interactive":
            from geonemo.reference.orchestration.agent_service.execution import RETIRED_MESSAGE

            raise AgentConflictError(RETIRED_MESSAGE)
        if row.execution_contract:
            return runtime.agent_execution.submit(
                row.id, body.message, validate_idempotency_key(idempotency_key)
            )
        deployment = _store(runtime).get_deployment(row.deployment_id)
        if (
            deployment.status != DeploymentStatus.HEALTHY
            or not row.conversation_id
            or (row.initial_prompt and not row.initial_run_id)
        ):
            raise AgentConflictError("instance is not available for follow-up work")
        return _public_run(
            _queue_turn(row.conversation_id, body, runtime, idempotency_key=idempotency_key)
        )
    except (AgentNotFoundError, AgentConflictError) as exc:
        raise _http_error(exc) from exc


@router.post(
    "/v1/agent-instances/{instance_id}/stop",
    response_model=InstanceView,
    status_code=202,
    response_model_exclude_defaults=True,
    summary="Stop agent instance",
)
def stop_instance(instance_id: str, runtime: RuntimeDep):
    """Requests that an instance stop. Returns 202 once its deployment is marked stopping and its
    active runs are cancelled.
    """
    try:
        store = _store(runtime)
        row = store.get_instance(instance_id)
        if row.execution_contract and getattr(runtime, "agent_execution", None):
            runtime.agent_execution.control(row.id, "stop")
        deployment = store.get_deployment(row.deployment_id)
        if deployment.status not in {DeploymentStatus.STOPPED, DeploymentStatus.EXPIRED}:
            store.update_deployment(row.deployment_id, status=DeploymentStatus.STOPPING)
            store.cancel_deployment_runs(row.deployment_id)
        return _view(runtime, row)
    except AgentNotFoundError as exc:
        raise _http_error(exc) from exc


class Wake(_ApiModel):
    id: str
    generation: int
    cause: str
    event_ids: list[str]
    ancestry: list[str]
    deadline: datetime
    outcome: str = "pending"
    execution_id: str | None = None
    execution_epoch: int | None = None
    created_at: datetime
    completed_at: datetime | None = None


class WakeHistoryPage(_ApiModel):
    items: list[Wake]
    total: int
    limit: int
    offset: int


class WakeDeliveryPage(_ApiModel):
    items: list[dict[str, Any]]
    total: int
    limit: int
    offset: int


def _wake_service(runtime, policy=None):
    service = getattr(runtime, "agent_wakes", None)
    if service is None or (
        not runtime.settings.agent_event_wakes_enabled and (policy is None or policy.enabled)
    ):
        raise HTTPException(503, "event wakes are unavailable")
    return service


@router.put(
    "/v1/agent-instances/{instance_id}/wake-policy",
    response_model=InstanceView,
    summary="Set wake policy",
)
def set_wake_policy(instance_id: str, body: WakePolicy, runtime: RuntimeDep, request: Request):
    """Sets the events that wake a sleeping instance and returns the instance. Returns 409 when the
    policy conflicts with the instance's capabilities.
    """
    try:
        _wake_service(runtime, body).configure(instance_id, body)
        return _view(runtime, _store(runtime).get_instance(instance_id), request)
    except (AgentNotFoundError, AgentConflictError) as exc:
        raise _http_error(exc) from exc


@router.post(
    "/v1/agent-instances/{instance_id}/wake",
    response_model=InstanceView,
    status_code=202,
    summary="Wake agent instance",
)
def wake_instance(
    instance_id: str,
    runtime: RuntimeDep,
    request: Request,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
):
    """Wakes a sleeping instance manually and returns 202 with the instance. The `Idempotency-Key`
    header is required.
    """
    try:
        _wake_service(runtime).manual(instance_id, validate_idempotency_key(idempotency_key))
        return _view(runtime, _store(runtime).get_instance(instance_id), request)
    except (AgentNotFoundError, AgentConflictError) as exc:
        raise _http_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get(
    "/v1/agent-instances/{instance_id}/wakes",
    response_model=WakeHistoryPage,
    summary="List wake history",
)
def wake_history(
    instance_id: str,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Lists an instance's wake attempts and outcomes, paged by `limit` (at most 100) and `offset`.
    Returns 503 when event history is unavailable.
    """
    _store(runtime).get_instance(instance_id)
    service = getattr(runtime, "agent_wakes", None)
    if service is None:
        raise HTTPException(503, "event history is unavailable")
    with service.store.transaction() as tx:
        items, total = tx.history(instance_id, limit, offset)
    return WakeHistoryPage(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/v1/agent-instances/{instance_id}/wake-deliveries",
    response_model=WakeDeliveryPage,
    summary="List wake deliveries",
)
def wake_deliveries(
    instance_id: str,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Lists the events considered for waking an instance and the decision made for each, paged by
    `limit` (at most 100) and `offset`. Events carry references and revisions, never private media
    locators. Returns 503 when event history is unavailable.
    """
    _store(runtime).get_instance(instance_id)
    service = getattr(runtime, "agent_wakes", None)
    if service is None:
        raise HTTPException(503, "event history is unavailable")
    with service.store.transaction() as tx:
        items, total = tx.decisions(instance_id, limit, offset)
    for item in items:
        # Public history carries references and revisions, never private media locators.
        item["event"].pop("before", None)
        item["event"].pop("after", None)
    return WakeDeliveryPage(items=items, total=total, limit=limit, offset=offset)
