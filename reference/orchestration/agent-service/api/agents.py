# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted-network API for native NeMo agent hosting."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from geonemo.client import validate_project_id
from geonemo.client.agent_runs import AgentTraceContext, AgentTraceRelation
from geonemo.client.embedding import EmbeddingSelection
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.idempotency import validate_idempotency_key
from geonemo.reference.orchestration.agent_service import admission
from geonemo.reference.orchestration.agent_service.admission import (
    MAX_ARCHIVE_BYTES,
    AgentAdmissionError,
    AgentValidatorUnavailable,
    admit_agent_root,
    validate_source_repository,
)
from geonemo.reference.orchestration.agent_service.models import (
    Agent,
    AgentDeployment,
    AgentLifecycle,
    ConversationMessage,
    ConversationSessionStatus,
    DeploymentLog,
    DeploymentStatus,
    MessageReference,
    MessageReferenceKind,
    PlatformRegistrationStatus,
    RunStatus,
)
from geonemo.reference.orchestration.agent_service.models import AgentImport as AgentImportRecord
from geonemo.reference.orchestration.agent_service.models import AgentRelease as AgentReleaseRecord
from geonemo.reference.orchestration.agent_service.models import (
    ImportStatus as InternalImportStatus,
)
from geonemo.reference.orchestration.agent_service.store import (
    AgentConflictError,
    AgentNotFoundError,
    AgentStore,
)
from geonemo.reference.orchestration.agent_service.tool_requirements import (
    AGENT_SERVICE,
    ToolRequirements,
    for_runtime,
)

router = APIRouter(tags=["agents"])
_CHANNEL = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
_SOURCE_REVISION = re.compile(r"^[A-Za-z0-9._/+:-]{1,160}$")
_AGENT_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,127}$")


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class ImportStatus(StrEnum):
    READY = "ready"
    COMMITTED = "committed"


class AgentImport(_ApiModel):
    id: str
    status: ImportStatus
    agent_name: str
    description: str
    definition_digest: str
    image_ref: str
    image_digest: str
    source_repository: str | None = None
    source_revision: str | None = None
    ci_provenance: dict[str, Any]
    config: dict[str, Any]
    skills_revision: str
    skill_paths: list[str]
    allowed_tools: list[str]
    files: list[str]
    created_at: datetime
    committed_release_id: str | None = None


class AgentRelease(_ApiModel):
    id: str
    agent_id: str
    sequence: int = Field(ge=1)
    definition_digest: str
    image_ref: str
    image_digest: str
    source_repository: str | None = None
    source_revision: str | None = None
    ci_provenance: dict[str, Any]
    config: dict[str, Any]
    skills_revision: str
    skill_paths: list[str]
    allowed_tools: list[str]
    files: list[str]
    created_at: datetime


class PlatformRegistrationView(_ApiModel):
    release_id: str
    workspace: str | None
    agent_name: str | None
    fileset_name: str | None
    config_digest: str | None
    status: PlatformRegistrationStatus
    error: str | None
    registered_at: datetime | None


def _import_response(record: AgentImportRecord) -> AgentImport:
    data = {name: getattr(record, name) for name in AgentImport.model_fields}
    data["status"] = (
        ImportStatus.COMMITTED
        if record.status == InternalImportStatus.COMMITTED
        else ImportStatus.READY
    )
    return AgentImport.model_validate(data)


def _release_response(record: AgentReleaseRecord) -> AgentRelease:
    return AgentRelease.model_validate(
        {name: getattr(record, name) for name in AgentRelease.model_fields}
    )


class AgentList(_ApiModel):
    items: list[Agent]


class AgentReleaseList(_ApiModel):
    items: list[AgentRelease]


class PromoteReleaseRequest(_ApiModel):
    channel: str = Field(min_length=1, max_length=32)

    @field_validator("channel")
    @classmethod
    def safe_channel(cls, value: str) -> str:
        if not _CHANNEL.fullmatch(value):
            raise ValueError("channel must be a lowercase safe identifier")
        return value


class CreateDeploymentRequest(_ApiModel):
    embedding: EmbeddingSelection | None = None
    publication_requested: bool = False
    connection_id: str = Field(min_length=1, max_length=128)
    model_id: str = Field(min_length=1, max_length=256)
    release_id: str = Field(min_length=1, max_length=128)
    channel: str = Field(default="candidate", min_length=1, max_length=32)
    ttl_seconds: int | None = Field(
        default=28_800,
        ge=60,
        le=86_400,
        description=(
            "Deployment lifetime in seconds. Null means no expiration; omitted means 8 hours."
        ),
    )
    project_id: str = Field(min_length=1, max_length=128)
    collections: list[str] = Field(default_factory=list, max_length=64)
    datasets: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("channel")
    @classmethod
    def safe_channel(cls, value: str) -> str:
        if not _CHANNEL.fullmatch(value):
            raise ValueError("channel must be a lowercase safe identifier")
        return value

    @field_validator("project_id")
    @classmethod
    def safe_project(cls, value: str) -> str:
        return validate_project_id(value)

    @field_validator("collections", "datasets")
    @classmethod
    def safe_collections(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for value in values:
            collection = validate_project_id(value)
            if collection not in cleaned:
                cleaned.append(collection)
        return cleaned


class DeploymentList(_ApiModel):
    items: list[AgentDeployment]


class DeploymentPage(DeploymentList):
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=500)
    offset: int = Field(ge=0)


class DeploymentLogList(_ApiModel):
    items: list[DeploymentLog]
    next_sequence: int


class CreateConversationRequest(_ApiModel):
    agent_id: str = Field(min_length=1, max_length=128)
    deployment_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str = Field(min_length=1, max_length=128)
    title: str | None = Field(default=None, max_length=256)

    @field_validator("project_id")
    @classmethod
    def safe_project(cls, value: str) -> str:
        return validate_project_id(value)


class Conversation(_ApiModel):
    id: str
    agent_id: str
    deployment_id: str
    release_id: str
    project_id: str
    collections: list[str] = Field(default_factory=list)
    title: str | None = None
    created_at: datetime
    updated_at: datetime


class ConversationList(_ApiModel):
    items: list[Conversation]


class ConversationDetail(_ApiModel):
    conversation: Conversation
    messages: list[ConversationMessage]


class CreateRunRequest(_ApiModel):
    message: str = Field(min_length=1, max_length=100_000)
    references: list[MessageReference] = Field(default_factory=list, max_length=32)


class AgUiMessage(BaseModel):
    """Bounded subset of an AG-UI message used to identify the new user turn."""

    model_config = ConfigDict(extra="ignore")

    id: str | None = Field(default=None, max_length=256)
    role: Literal["developer", "system", "assistant", "user", "tool"]
    content: str = Field(max_length=100_000)


class AgUiForwardedProps(BaseModel):
    """GeoNeMo-owned typed extension to the standard AG-UI input."""

    model_config = ConfigDict(extra="forbid")

    references: list[MessageReference] = Field(default_factory=list, max_length=32)


class AgUiRunRequest(BaseModel):
    """Bounded AG-UI RunAgentInput accepted by the GeoNeMo adapter."""

    model_config = ConfigDict(extra="ignore")

    thread_id: str = Field(alias="threadId", min_length=1, max_length=128)
    run_id: str = Field(alias="runId", min_length=1, max_length=128)
    messages: list[AgUiMessage] = Field(min_length=1, max_length=512)
    state: dict[str, Any] | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list, max_length=64)
    context: list[dict[str, Any]] = Field(default_factory=list, max_length=64)
    forwarded_props: AgUiForwardedProps = Field(
        default_factory=AgUiForwardedProps,
        alias="forwardedProps",
    )


class AgentProfileSyncItem(_ApiModel):
    name: str = Field(min_length=1, max_length=128)
    lifecycle: AgentLifecycle
    interaction_modes: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("name")
    @classmethod
    def safe_name(cls, value: str) -> str:
        if not _AGENT_NAME.fullmatch(value):
            raise ValueError("agent name must be a lowercase safe identifier")
        return value

    @field_validator("interaction_modes")
    @classmethod
    def supported_modes(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values) or any(value != "chat" for value in values):
            raise ValueError("interaction_modes contains an unsupported or duplicate mode")
        return values


class SyncAgentProfilesRequest(_ApiModel):
    source_revision: str = Field(min_length=1, max_length=160)
    agents: list[AgentProfileSyncItem] = Field(min_length=1, max_length=256)

    @field_validator("source_revision")
    @classmethod
    def safe_revision(cls, value: str) -> str:
        if not _SOURCE_REVISION.fullmatch(value):
            raise ValueError("source_revision contains unsafe characters")
        return value


class SyncAgentProfilesResponse(_ApiModel):
    items: list[Agent]
    source_revision: str
    synchronized_at: datetime


class Run(_ApiModel):
    id: str
    conversation_id: str
    deployment_id: str
    status: RunStatus
    input_message_id: str
    input_sequence: int = Field(ge=1)
    output_message_id: str | None = None
    platform_session_id: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    error: str | None = None
    cancel_requested: bool = False
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class ConversationSessionView(_ApiModel):
    conversation_id: str
    status: ConversationSessionStatus
    error: str | None
    created_at: datetime | None
    closed_at: datetime | None


class RunAccepted(_ApiModel):
    run: Run
    events_url: str


class RunPage(_ApiModel):
    items: list[Run]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=500)
    offset: int = Field(ge=0)


# Monitoring's reads of run traces (#96, decision P117). The docstring is the schema's
# description in the OpenAPI documents.
class RunTrace(Run):
    """A run with its trace identity and its trace relations.

    ``trace_context`` is the identity the run's spans carry; ``trace_relations`` are the
    workflow executions, wakes and predecessor runs it belongs to. Monitoring reads these
    to show and link traces.
    """

    trace_context: AgentTraceContext | None = None
    trace_root_span_id: str | None = None
    trace_relations: list[AgentTraceRelation] = Field(default_factory=list)


class RunTracePage(_ApiModel):
    items: list[RunTrace]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=500)
    offset: int = Field(ge=0)


def _store(runtime: RuntimeDep) -> AgentStore:
    store = getattr(runtime, "agent_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="agent hosting is unavailable")
    return store


def _not_found(exc: AgentNotFoundError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


def _conflict(exc: AgentConflictError) -> HTTPException:
    return HTTPException(status_code=409, detail=str(exc))


def _safe_session_error(exc: Exception) -> str:
    detail = str(exc).replace("\r", " ").replace("\n", " ")[:1_000]
    return detail or type(exc).__name__


def _public_session_error(conversation: Any) -> str | None:
    if conversation.session_status != ConversationSessionStatus.FAILED:
        return None
    return (
        "session_close_failed"
        if conversation.close_requested_at is not None
        else "session_provisioning_failed"
    )


def _parse_ci_provenance(value: str | None) -> dict[str, Any]:
    if value is None or not value.strip():
        return {}
    if len(value.encode("utf-8")) > 16_384:
        raise HTTPException(status_code=422, detail="ci_provenance is too large")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="ci_provenance must be valid JSON") from exc
    if not isinstance(parsed, dict) or len(parsed) > 32:
        raise HTTPException(status_code=422, detail="ci_provenance must be a bounded JSON object")
    return parsed


def _require_protected_ci(
    runtime: Any,
    *,
    ci_token: str | None,
    ci_ref: str | None,
    ci_protected: str | None,
) -> None:
    expected = runtime.settings.agent_protected_ci_token
    expected_value = expected.get_secret_value() if expected else ""
    if (
        not expected_value
        or ci_token is None
        or not secrets.compare_digest(ci_token, expected_value)
        or ci_protected != "true"
        or ci_ref != runtime.settings.agent_default_branch
    ):
        raise HTTPException(
            status_code=403, detail="operation requires protected default-branch CI"
        )


def _validate_references(
    runtime: Any,
    conversation: Any,
    references: list[MessageReference],
) -> None:
    for reference in references:
        if reference.kind == MessageReferenceKind.CATALOG_RECORD:
            if not reference.collection or reference.collection not in conversation.collections:
                raise HTTPException(
                    status_code=422,
                    detail="catalog reference is outside the conversation collection scope",
                )
            try:
                catalog = runtime.catalog_for_collection(reference.collection)
                records = catalog.get_records([reference.reference_id])
            except Exception as exc:  # noqa: BLE001 - authoritative catalog boundary
                raise HTTPException(
                    status_code=503,
                    detail="authoritative catalog reference validation is unavailable",
                ) from exc
            if len(records) != 1:
                raise HTTPException(status_code=422, detail="catalog reference was not found")
        else:
            if reference.collection is not None:
                raise HTTPException(
                    status_code=422,
                    detail="GKB references must not declare a catalog collection",
                )
            repository = getattr(runtime, "repository", None)
            try:
                artifact = (
                    repository.get(reference.reference_id) if repository is not None else None
                )
            except Exception as exc:  # noqa: BLE001 - canonical GKB boundary
                raise HTTPException(
                    status_code=503,
                    detail="canonical GKB reference validation is unavailable",
                ) from exc
            if artifact is None:
                raise HTTPException(status_code=422, detail="GKB reference was not found")
            project_id = str(artifact.metadata.get("project_id") or "default")
            if project_id != conversation.project_id:
                raise HTTPException(
                    status_code=422,
                    detail="GKB reference is outside the conversation project scope",
                )


@router.post(
    "/v1/agent-imports", response_model=AgentImport, status_code=201, summary="Stage agent import"
)
def create_agent_import(
    runtime: RuntimeDep,
    agent_root: Annotated[UploadFile, File(description="Native agent-root .tar.gz")],
    image_ref: Annotated[str, Form(min_length=1, max_length=512)],
    source_repository: Annotated[str | None, Form(max_length=2_048)] = None,
    source_revision: Annotated[str | None, Form(max_length=160)] = None,
    ci_provenance: Annotated[str | None, Form(max_length=16_384)] = None,
) -> AgentImport:
    """Stages an uploaded native agent-root `.tar.gz` and its image reference as an import after
    admission checks. Nothing is released until the import is committed. Returns 422 when the
    archive fails admission and 503 when the validator is unavailable.
    """
    payload = agent_root.file.read(MAX_ARCHIVE_BYTES + 1)
    if source_revision is not None and not _SOURCE_REVISION.fullmatch(source_revision):
        raise HTTPException(status_code=422, detail="source_revision contains unsafe characters")
    try:
        admitted = admit_agent_root(
            payload,
            image_ref=image_ref,
            allowed_prefixes=tuple(runtime.settings.agent_allowed_image_prefixes),
            validator=getattr(runtime, "agent_platform", None),
            requirements=for_runtime(runtime),
        )
        source_repository = validate_source_repository(source_repository)
    except AgentAdmissionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AgentValidatorUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if runtime.settings.auth_enabled:
        admission.verify_runtime_transport(admitted.archive)
    return _import_response(
        _store(runtime).create_import(
            admitted,
            source_repository=source_repository,
            source_revision=source_revision,
            ci_provenance=_parse_ci_provenance(ci_provenance),
        )
    )


@router.get("/v1/agent-imports/{import_id}", response_model=AgentImport, summary="Get agent import")
def get_agent_import(import_id: str, runtime: RuntimeDep) -> AgentImport:
    """Returns a staged import and its admission result. Returns 404 for an unknown import."""
    try:
        return _import_response(_store(runtime).get_import(import_id))
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.post(
    "/v1/agent-imports/{import_id}/commit",
    response_model=AgentRelease,
    summary="Commit agent import",
)
def commit_agent_import(import_id: str, runtime: RuntimeDep) -> AgentRelease:
    """Commits a staged import as a new agent release and registers it with the private NeMo
    Platform, after rechecking the current runtime approval. Returns 503 when registration is
    unavailable or fails; a failed registration can be committed again.
    """
    try:
        store = _store(runtime)
        # Recheck staged imports against the current approval before any release
        # or catalog mutation. Imports can outlive a Services rollout.
        if runtime.settings.auth_enabled:
            admission.verify_runtime_transport(store.import_archive(import_id))
        release = store.commit_import(import_id)
        if release.platform_registration_status == PlatformRegistrationStatus.REGISTERED:
            return _release_response(release)
        platform = getattr(runtime, "agent_platform", None)
        register = getattr(platform, "register_release", None)
        if register is None:
            store.fail_release_registration(
                import_id, release.id, "private NeMo Platform registration is unavailable"
            )
            raise HTTPException(
                status_code=503, detail="private NeMo Platform registration is unavailable"
            )
        try:
            registration = register(release, store.release_archive(release.id))
        except Exception as exc:  # Platform errors are bounded before product exposure
            error = str(exc)[:1_000] or "private NeMo Platform registration failed"
            failed = store.fail_release_registration(import_id, release.id, error)
            if failed.platform_registration_status == PlatformRegistrationStatus.REGISTERED:
                return _release_response(failed)
            raise HTTPException(
                status_code=503, detail="private NeMo Platform registration failed"
            ) from exc
        return _release_response(
            store.complete_release_registration(
                import_id,
                release.id,
                workspace=registration.workspace,
                platform_agent_id=registration.id,
                platform_agent_name=registration.name,
                platform_fileset_name=registration.fileset_name,
                platform_config_digest=registration.config_digest,
            )
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/v1/agents", response_model=AgentList, summary="List agents")
def list_agents(runtime: RuntimeDep) -> AgentList:
    """Lists agents with their profiles."""
    return AgentList(items=_store(runtime).list_agents())


@router.put(
    "/v1/agent-profiles/sync",
    response_model=SyncAgentProfilesResponse,
    summary="Sync agent profiles",
)
def sync_agent_profiles(
    body: SyncAgentProfilesRequest,
    runtime: RuntimeDep,
    ci_token: Annotated[
        str | None, Header(alias="X-GeoNemo-Protected-CI-Token", max_length=512)
    ] = None,
    ci_ref: Annotated[str | None, Header(alias="X-GeoNemo-CI-Ref", max_length=160)] = None,
    ci_protected: Annotated[
        str | None, Header(alias="X-GeoNemo-CI-Protected", max_length=8)
    ] = None,
) -> SyncAgentProfilesResponse:
    """Synchronizes agent profiles (lifecycle and interaction modes) from source control. Only
    protected default-branch CI may call it (403 otherwise).
    """
    _require_protected_ci(
        runtime,
        ci_token=ci_token,
        ci_ref=ci_ref,
        ci_protected=ci_protected,
    )
    synchronized_at = datetime.now(UTC)
    try:
        items = _store(runtime).sync_agent_profiles(
            [item.model_dump(mode="json") for item in body.agents],
            source_revision=body.source_revision,
            synchronized_at=synchronized_at,
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    return SyncAgentProfilesResponse(
        items=items,
        source_revision=body.source_revision,
        synchronized_at=synchronized_at,
    )


@router.get("/v1/agents/{agent_id}", response_model=Agent, summary="Get agent")
def get_agent(agent_id: str, runtime: RuntimeDep) -> Agent:
    """Returns one agent and its profile. Returns 404 for an unknown agent."""
    try:
        return _store(runtime).get_agent(agent_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get(
    "/v1/agents/{agent_id}/releases", response_model=AgentReleaseList, summary="List agent releases"
)
def list_agent_releases(agent_id: str, runtime: RuntimeDep) -> AgentReleaseList:
    """Lists an agent's releases. Returns 404 for an unknown agent."""
    try:
        return AgentReleaseList(
            items=[_release_response(row) for row in _store(runtime).list_releases(agent_id)]
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get(
    "/v1/agents/{agent_id}/releases/{release_id}/platform-registration",
    summary="Get release platform registration",
    response_model=PlatformRegistrationView,
)
def get_release_platform_registration(
    agent_id: str, release_id: str, runtime: RuntimeDep
) -> PlatformRegistrationView:
    """Returns where a release is registered in the private NeMo Platform: workspace, agent name and
    file set. Returns 404 for an unknown release.
    """
    try:
        release = _store(runtime).get_release(agent_id, release_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    return PlatformRegistrationView(
        release_id=release.id,
        workspace=release.platform_workspace,
        agent_name=release.platform_agent_name,
        fileset_name=release.platform_fileset_name,
        config_digest=release.platform_config_digest,
        status=release.platform_registration_status,
        error=(
            "private NeMo Platform registration failed"
            if release.platform_registration_error
            else None
        ),
        registered_at=release.platform_registered_at,
    )


@router.post(
    "/v1/agents/{agent_id}/releases/{release_id}/promote",
    summary="Promote agent release",
    response_model=Agent,
)
def promote_agent_release(
    agent_id: str,
    release_id: str,
    body: PromoteReleaseRequest,
    runtime: RuntimeDep,
    ci_token: Annotated[
        str | None, Header(alias="X-GeoNemo-Protected-CI-Token", max_length=512)
    ] = None,
    ci_ref: Annotated[str | None, Header(alias="X-GeoNemo-CI-Ref", max_length=160)] = None,
    ci_protected: Annotated[
        str | None, Header(alias="X-GeoNemo-CI-Protected", max_length=8)
    ] = None,
) -> Agent:
    """Promotes a release to a channel. Promotion to `stable` requires protected default-branch CI
    (403) and a successful release canary run (409).
    """
    store = _store(runtime)
    try:
        store.get_release(agent_id, release_id)
        if body.channel == "stable":
            expected = runtime.settings.agent_protected_ci_token
            expected_value = expected.get_secret_value() if expected else ""
            if (
                not expected_value
                or ci_token is None
                or not secrets.compare_digest(ci_token, expected_value)
                or ci_protected != "true"
                or ci_ref != runtime.settings.agent_default_branch
            ):
                raise HTTPException(
                    status_code=403,
                    detail="stable promotion requires protected default-branch CI",
                )
            if not store.release_has_successful_canary(agent_id, release_id):
                raise HTTPException(
                    status_code=409,
                    detail="stable promotion requires a successful release canary run",
                )
        return store.promote_release(agent_id, release_id, body.channel)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


def _validate_datasets(runtime: Any, identifiers: list[str]) -> None:
    """Capture only registered public dataset IDs at deployment creation.

    Read through the toolkit inventory that knowledge attaches; the agent service does not
    import knowledge (rule R1, decision P156).
    """
    if not identifiers:
        return
    inventory = getattr(runtime, "toolkit_inventory", None)
    registered = inventory.registered_datasets() if inventory is not None else None
    if registered is None:
        raise HTTPException(503, "registered datasets are unavailable")
    if set(identifiers) - registered:
        raise HTTPException(422, "selected dataset is not registered")


def _require_inference_inputs(
    binding: dict, allowed_tools: list[str], requirements: ToolRequirements = AGENT_SERVICE
) -> None:
    """Refuse a model that lacks an input the agent's tools need.

    A use case's vision tools send images to the model themselves (``vision_tools``).
    """
    capabilities = binding.get("capabilities", {})
    required = {"chat", "agent_llm", "streaming", "temperature"}
    if allowed_tools:
        required.add("tools")
    if requirements.uses_vision(allowed_tools):
        required.add("images")
    unsupported = sorted(name for name in required if capabilities.get(name) is False)
    if unsupported:
        raise HTTPException(
            422, "gateway does not support required inputs: " + ", ".join(unsupported)
        )


@router.post(
    "/v1/agents/{agent_id}/deployments",
    summary="Deploy agent release",
    response_model=AgentDeployment,
    status_code=202,
)
def create_agent_deployment(
    request: Request,
    agent_id: str,
    body: CreateDeploymentRequest,
    runtime: RuntimeDep,
) -> AgentDeployment:
    """Creates a deployment of a release and returns 202 while it starts. The agent must be active
    and the release registered in the private NeMo Platform (409 otherwise). Returns 422 when the
    tools need collections and none are given, or when a collection or dataset is unknown.
    """
    store = _store(runtime)
    try:
        agent = store.get_agent(agent_id)
        if agent.lifecycle != AgentLifecycle.ACTIVE:
            raise HTTPException(
                status_code=409,
                detail="new deployments require an active agent profile",
            )
        release = store.get_release(agent_id, body.release_id)
        if release.platform_registration_status != PlatformRegistrationStatus.REGISTERED:
            raise HTTPException(
                status_code=409,
                detail="agent release is not registered in private NeMo Platform",
            )
        needs_collections = for_runtime(runtime).requires_collections(release.allowed_tools)
        _validate_datasets(runtime, body.datasets)
        if needs_collections and not body.collections:
            raise HTTPException(
                status_code=422,
                detail="this agent's selected tools require at least one collection",
            )
        catalog = getattr(runtime, "spatial_catalog", None)
        if body.collections and catalog is not None:
            try:
                existing = set(catalog.collection_counts(limit=1_000))
            except Exception as exc:  # noqa: BLE001 - authoritative dependency boundary
                raise HTTPException(
                    status_code=503,
                    detail="authoritative collection inventory is unavailable",
                ) from exc
            missing = sorted(set(body.collections) - existing)
            if missing:
                raise HTTPException(
                    status_code=422,
                    detail=f"unknown authoritative collections: {', '.join(missing)}",
                )
        binding = (
            runtime.inference.binding(request.state.principal, body.connection_id, body.model_id)
            if runtime.settings.auth_enabled
            else {}
        )
        if runtime.settings.auth_enabled:
            _require_inference_inputs(binding, release.allowed_tools, for_runtime(runtime))
            binding["runtime_transport"] = admission.verify_runtime_transport(
                store.release_archive(release.id)
            )
            binding["settings"] = {
                "temperature": release.config.get("models", {})
                .get("default", {})
                .get("temperature")
            }
            binding["effective_config"] = release.config
        if getattr(runtime, "embedding_service", None) is not None:
            binding["embedding"] = runtime.embedding_service.snapshot(
                request.state.principal, body.embedding
            )
        binding["publication_requested"] = body.publication_requested
        return store.create_deployment(
            owner_id=request.state.principal.user_id,
            inference_binding=binding,
            agent_id=agent_id,
            release_id=body.release_id,
            channel=body.channel,
            project_id=body.project_id,
            collections=body.collections,
            datasets=body.datasets,
            ttl_seconds=body.ttl_seconds,
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get(
    "/v1/agents/{agent_id}/deployments",
    response_model=DeploymentList,
    summary="List agent deployments",
)
def list_agent_deployments(agent_id: str, runtime: RuntimeDep) -> DeploymentList:
    """Lists an agent's deployments. Returns 404 for an unknown agent."""
    try:
        return DeploymentList(items=_store(runtime).list_deployments(agent_id))
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/v1/deployments", response_model=DeploymentPage, summary="List deployments")
def list_deployments(
    runtime: RuntimeDep,
    agent_id: str | None = None,
    project_id: str | None = None,
    status: DeploymentStatus | None = None,
    from_time: datetime | None = None,
    to_time: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DeploymentPage:
    """Lists deployments filtered by agent, project, status and time range, paged by `limit` (at
    most 500) and `offset`. Returns 422 for an invalid project or a reversed time range.
    """
    if project_id is not None:
        try:
            project_id = validate_project_id(project_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if from_time and to_time and from_time > to_time:
        raise HTTPException(status_code=422, detail="from_time must not follow to_time")
    items, total = _store(runtime).list_all_deployments(
        agent_id=agent_id,
        project_id=project_id,
        status=status,
        from_time=from_time,
        to_time=to_time,
        limit=limit,
        offset=offset,
    )
    return DeploymentPage(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/v1/deployments/{deployment_id}", response_model=AgentDeployment, summary="Get deployment"
)
def get_deployment(deployment_id: str, runtime: RuntimeDep) -> AgentDeployment:
    """Returns one deployment. Returns 404 for an unknown deployment."""
    try:
        return _store(runtime).get_deployment(deployment_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.post(
    "/v1/deployments/{deployment_id}/stop",
    response_model=AgentDeployment,
    summary="Stop deployment",
)
def stop_deployment(deployment_id: str, runtime: RuntimeDep) -> AgentDeployment:
    """Requests that a deployment stop and returns it. A deployment that is already stopped or
    expired is returned unchanged.
    """
    store = _store(runtime)
    try:
        row = store.get_deployment(deployment_id)
        if row.status in {DeploymentStatus.STOPPED, DeploymentStatus.EXPIRED}:
            return row
        return store.update_deployment(deployment_id, status=DeploymentStatus.STOPPING)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.post(
    "/v1/deployments/{deployment_id}/retry",
    response_model=AgentDeployment,
    summary="Retry deployment",
)
def retry_deployment(
    deployment_id: str, runtime: RuntimeDep, request: Request = None
) -> AgentDeployment:
    """Retries a failed deployment. Requires an active agent profile (409) and, when authentication
    is on, a still-active inference connection.
    """
    try:
        store = _store(runtime)
        deployment = store.get_deployment(deployment_id)
        if store.get_agent(deployment.agent_id).lifecycle != AgentLifecycle.ACTIVE:
            raise HTTPException(
                status_code=409,
                detail="deployment retry requires an active agent profile",
            )
        if runtime.settings.auth_enabled:
            runtime.inference.connection(
                request.state.principal,
                deployment.inference_binding.get("connection_id"),
                active=True,
            )
        return store.retry_deployment(deployment_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    except AgentConflictError as exc:
        raise _conflict(exc) from exc


@router.get(
    "/v1/deployments/{deployment_id}/logs",
    response_model=DeploymentLogList,
    summary="Get deployment logs",
)
def get_deployment_logs(
    deployment_id: str,
    runtime: RuntimeDep,
    after_sequence: Annotated[int, Query(ge=0)] = 0,
) -> DeploymentLogList:
    """Returns a deployment's log entries after `after_sequence`; pass `next_sequence` back to
    continue.
    """
    try:
        items = _store(runtime).deployment_logs(deployment_id, after_sequence=after_sequence)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    return DeploymentLogList(
        items=items,
        next_sequence=items[-1].sequence if items else after_sequence,
    )


def _require_routable_deployment(runtime: Any, store: AgentStore, deployment_id: str) -> None:
    deployment = store.get_deployment(deployment_id)
    platform = getattr(runtime, "agent_platform", None)
    read_state = getattr(platform, "deployment_state", None)
    if not callable(read_state):
        return
    try:
        state = read_state(deployment)
    except Exception as exc:  # noqa: BLE001 - private Platform availability boundary
        raise HTTPException(
            status_code=503, detail="agent deployment status is temporarily unavailable"
        ) from exc
    if state.routable:
        return
    if state.terminal and deployment.status == DeploymentStatus.HEALTHY:
        detail = state.detail or state.status
        message = f"NeMo Platform deployment entered {state.status}: {detail}"[:2_000]
        store.update_deployment(deployment.id, status=DeploymentStatus.FAILED, error=message)
        store.append_deployment_log(deployment.id, "error", message)
    raise HTTPException(status_code=409, detail="agent deployment is not routable")


@router.post(
    "/v1/conversations", response_model=Conversation, status_code=201, summary="Create conversation"
)
def create_conversation(
    body: CreateConversationRequest,
    runtime: RuntimeDep,
) -> Conversation:
    """Creates a conversation with an agent, or returns the existing one when the matching healthy
    instance already has one. Returns 409 when the agent is not active and chat-enabled or the
    instance is not ready for chat.
    """
    try:
        store = _store(runtime)
        agent = store.get_agent(body.agent_id)
        deployment_id = body.deployment_id
        if deployment_id is None:
            candidates = [
                d
                for d in store.list_deployments(agent.id)
                if d.project_id == body.project_id and d.status == DeploymentStatus.HEALTHY
            ]
            if candidates:
                deployment_id = max(candidates, key=lambda d: d.updated_at).id
        if deployment_id:
            instance = store.instance_for_deployment(deployment_id)
            if instance:
                if instance.agent_id != body.agent_id or instance.project_id != body.project_id:
                    raise AgentConflictError("instance scope does not match the requested agent")
                if "chat" not in instance.specialization.get("interaction_modes", []):
                    raise AgentConflictError("instance does not enable chat")
                if not instance.conversation_id or (
                    instance.initial_prompt and not instance.initial_run_id
                ):
                    raise AgentConflictError("instance session is still being prepared")
                deployment = store.get_deployment(instance.deployment_id)
                if deployment.status != DeploymentStatus.HEALTHY or (
                    deployment.expires_at and deployment.expires_at <= datetime.now(UTC)
                ):
                    raise AgentConflictError("instance is not available for chat")
                return store.get_conversation(instance.conversation_id)
        if agent.lifecycle != AgentLifecycle.ACTIVE or "chat" not in agent.interaction_modes:
            raise HTTPException(
                status_code=409,
                detail="new conversations require an active chat-enabled agent",
            )
        conversation = store.create_conversation(
            agent_id=body.agent_id,
            deployment_id=body.deployment_id,
            project_id=body.project_id,
            title=body.title,
        )
        platform = getattr(runtime, "agent_platform", None)
        ensure_session = getattr(platform, "ensure_session", None)
        if callable(ensure_session):
            try:
                session = ensure_session(
                    store.get_deployment(conversation.deployment_id),
                    conversation_id=conversation.id,
                )
                store.set_conversation_platform_session(
                    conversation.id,
                    session_id=session.id,
                    session_name=session.name,
                )
            except Exception as exc:  # noqa: BLE001 - durable session saga boundary
                store.fail_conversation_session(conversation.id, _safe_session_error(exc))
        return conversation
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    except AgentConflictError as exc:
        raise _conflict(exc) from exc


@router.get("/v1/conversations", response_model=ConversationList, summary="List conversations")
def list_conversations(
    runtime: RuntimeDep,
    project_id: Annotated[str | None, Query(max_length=128)] = None,
) -> ConversationList:
    """Lists conversations, optionally for one project."""
    if project_id is not None:
        try:
            project_id = validate_project_id(project_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ConversationList(items=_store(runtime).list_conversations(project_id=project_id))


@router.get(
    "/v1/conversations/{conversation_id}",
    response_model=ConversationDetail,
    summary="Get conversation",
)
def get_conversation(conversation_id: str, runtime: RuntimeDep) -> ConversationDetail:
    """Returns a conversation with its messages. Returns 404 for an unknown conversation."""
    store = _store(runtime)
    try:
        return ConversationDetail(
            conversation=store.get_conversation(conversation_id),
            messages=store.conversation_messages(conversation_id),
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get(
    "/v1/conversations/{conversation_id}/session",
    summary="Get conversation session",
    response_model=ConversationSessionView,
)
def get_conversation_session(conversation_id: str, runtime: RuntimeDep) -> ConversationSessionView:
    """Returns the state of a conversation's persistent session, with a public error summary when it
    failed.
    """
    try:
        conversation = _store(runtime).get_conversation(conversation_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    return ConversationSessionView(
        conversation_id=conversation.id,
        status=conversation.session_status,
        error=_public_session_error(conversation),
        created_at=conversation.session_created_at,
        closed_at=conversation.closed_at,
    )


@router.post(
    "/v1/conversations/{conversation_id}/close",
    response_model=Conversation,
    summary="Close conversation",
)
def close_conversation(conversation_id: str, runtime: RuntimeDep) -> Conversation:
    """Closes a conversation and its Platform session, and stops the instance's deployment when the
    conversation belongs to an instance. Returns 502 when the Platform session cannot be closed and
    503 when closing is unavailable.
    """
    store = _store(runtime)
    try:
        conversation = store.begin_conversation_close(conversation_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    except AgentConflictError as exc:
        raise _conflict(exc) from exc
    if conversation.session_status == ConversationSessionStatus.CLOSED:
        return conversation
    if conversation.platform_session_name:
        platform = getattr(runtime, "agent_platform", None)
        close_session = getattr(platform, "close_session", None)
        if not callable(close_session):
            store.fail_conversation_session(
                conversation.id, "Platform session close is unavailable"
            )
            raise HTTPException(status_code=503, detail="Platform session close is unavailable")
        try:
            close_session(conversation.platform_session_name)
        except Exception as exc:  # noqa: BLE001 - durable session saga boundary
            store.fail_conversation_session(conversation.id, _safe_session_error(exc))
            raise HTTPException(status_code=502, detail="Platform session close failed") from exc
    closed = store.complete_conversation_close(conversation.id)
    instance = store.instance_for_deployment(closed.deployment_id)
    if instance and instance.conversation_id == closed.id:
        deployment = store.get_deployment(closed.deployment_id)
        if deployment.status not in {DeploymentStatus.STOPPED, DeploymentStatus.EXPIRED}:
            store.update_deployment(deployment.id, status=DeploymentStatus.STOPPING)
            store.cancel_deployment_runs(deployment.id)
    return closed


@router.post(
    "/v1/conversations/{conversation_id}/runs",
    summary="Queue conversation run",
    response_model=RunAccepted,
    status_code=202,
)
def create_run(
    conversation_id: str,
    body: CreateRunRequest,
    runtime: RuntimeDep,
) -> RunAccepted:
    """Queues one run for a message on a conversation and returns 202 with the run and its events
    URL. Unlike `/turns` it takes no idempotency key. Returns 409 when the conversation or its
    deployment cannot accept the message.
    """
    try:
        store = _store(runtime)
        conversation = store.get_conversation(conversation_id)
        _require_turn_policy(store, conversation)
        _validate_references(runtime, conversation, body.references)
        _require_routable_deployment(runtime, store, conversation.deployment_id)
        run = store.create_run(
            conversation_id,
            body.message,
            references=body.references,
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    except AgentConflictError as exc:
        raise _conflict(exc) from exc
    return RunAccepted(run=run, events_url=f"/v1/runs/{run.id}/events")


@router.post(
    "/v1/conversations/{conversation_id}/turns",
    summary="Queue conversation turn",
    response_model=RunAccepted,
    status_code=202,
)
def create_turn(
    conversation_id: str,
    body: CreateRunRequest,
    runtime: RuntimeDep,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)],
) -> RunAccepted:
    """Queue one idempotent turn on the conversation's persistent session.

    The existing run/event representation remains as the compatibility read
    model while Platform owns conversational context.
    """

    run = _queue_turn(
        conversation_id,
        body,
        runtime,
        idempotency_key=idempotency_key,
    )
    return RunAccepted(run=run, events_url=f"/v1/runs/{run.id}/events")


def _require_turn_policy(store: Any, conversation: Any) -> None:
    instance = store.instance_for_deployment(conversation.deployment_id)
    if instance:
        if instance.initial_prompt and (
            not instance.initial_run_id or instance.conversation_id != conversation.id
        ):
            raise HTTPException(409, "instance's initial task is still being prepared")
    elif store.get_agent(conversation.agent_id).lifecycle == AgentLifecycle.ARCHIVED:
        raise HTTPException(409, "archived agents reject new turns")


def _queue_turn(
    conversation_id: str,
    body: CreateRunRequest,
    runtime: RuntimeDep,
    *,
    idempotency_key: str,
) -> Any:
    """Apply the authoritative turn policy shared by native and AG-UI clients."""

    try:
        idempotency_key = validate_idempotency_key(idempotency_key)
        store = _store(runtime)
        conversation = store.get_conversation(conversation_id)
        _require_turn_policy(store, conversation)
        _validate_references(runtime, conversation, body.references)
        _require_routable_deployment(runtime, store, conversation.deployment_id)
        return store.create_run(
            conversation_id,
            body.message,
            references=body.references,
            idempotency_key=idempotency_key,
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    except AgentConflictError as exc:
        raise _conflict(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _ag_ui_data(event: dict[str, Any]) -> str:
    """Encode one standard AG-UI event without leaking the source event envelope."""

    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n"


def _final_assistant_content(store: AgentStore, conversation_id: str, run_id: str) -> str:
    for message in reversed(store.conversation_messages(conversation_id)):
        if message.run_id == run_id and message.role == "assistant":
            return message.content
    return ""


@router.post(
    "/v1/conversations/{conversation_id}/ag-ui",
    summary="Run AG-UI turn",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def run_ag_ui_turn(
    conversation_id: str,
    body: AgUiRunRequest,
    request: Request,
    runtime: RuntimeDep,
) -> StreamingResponse:
    """Adapt one AG-UI turn to GeoNeMo's durable conversation and run records.

    GeoNeMo remains authoritative for scope, idempotency, execution, and history.
    Only model output text and bounded public lifecycle errors cross this adapter.
    """

    if body.thread_id != conversation_id:
        raise HTTPException(status_code=422, detail="threadId must match the conversation path")
    user_message = next(
        (message.content for message in reversed(body.messages) if message.role == "user"),
        None,
    )
    if not user_message:
        raise HTTPException(
            status_code=422,
            detail="messages must contain a non-empty user message",
        )

    run = _queue_turn(
        conversation_id,
        CreateRunRequest(
            message=user_message,
            references=body.forwarded_props.references,
        ),
        runtime,
        idempotency_key=body.run_id,
    )
    store = _store(runtime)
    message_id = f"assistant-{run.id}"

    async def translated_events() -> AsyncIterator[str]:
        yield _ag_ui_data(
            {"type": "RUN_STARTED", "threadId": conversation_id, "runId": body.run_id}
        )
        cursor = 0
        text_started = False
        text_received = False
        while True:
            for row in store.run_events(run.id, after_sequence=cursor):
                cursor = row.sequence
                if row.event == "assistant.delta":
                    delta = row.data.get("delta")
                    if not isinstance(delta, str) or not delta:
                        continue
                    if not text_started:
                        text_started = True
                        yield _ag_ui_data(
                            {
                                "type": "TEXT_MESSAGE_START",
                                "messageId": message_id,
                                "role": "assistant",
                            }
                        )
                    text_received = True
                    yield _ag_ui_data(
                        {
                            "type": "TEXT_MESSAGE_CONTENT",
                            "messageId": message_id,
                            "delta": delta,
                        }
                    )
                elif row.event == "run.succeeded":
                    if not text_received:
                        content = _final_assistant_content(store, conversation_id, run.id)
                        if content:
                            if not text_started:
                                text_started = True
                                yield _ag_ui_data(
                                    {
                                        "type": "TEXT_MESSAGE_START",
                                        "messageId": message_id,
                                        "role": "assistant",
                                    }
                                )
                            yield _ag_ui_data(
                                {
                                    "type": "TEXT_MESSAGE_CONTENT",
                                    "messageId": message_id,
                                    "delta": content,
                                }
                            )
                    if text_started:
                        yield _ag_ui_data({"type": "TEXT_MESSAGE_END", "messageId": message_id})
                    yield _ag_ui_data(
                        {
                            "type": "RUN_FINISHED",
                            "threadId": conversation_id,
                            "runId": body.run_id,
                        }
                    )
                    return
                elif row.event in {"run.failed", "run.cancelled"}:
                    if text_started:
                        yield _ag_ui_data({"type": "TEXT_MESSAGE_END", "messageId": message_id})
                    cancelled = row.event == "run.cancelled"
                    message = "Agent run was cancelled" if cancelled else "Agent run failed"
                    yield _ag_ui_data(
                        {
                            "type": "RUN_ERROR",
                            "message": message,
                            "code": "run_cancelled" if cancelled else "run_failed",
                        }
                    )
                    return
            current = store.get_run(run.id)
            if current.status in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}:
                # Terminal stores always append a terminal event atomically. This fallback
                # prevents an inconsistent adapter from waiting or exposing stored details.
                yield _ag_ui_data(
                    {
                        "type": "RUN_ERROR",
                        "message": "Agent run event history is unavailable",
                        "code": "event_history_unavailable",
                    }
                )
                return
            if await request.is_disconnected():
                # A browser route change and an assistant-ui cancel both close the AG-UI
                # transport. They are not distinguishable at this protocol boundary.
                # Treat transport loss as a detach so the durable run can finish and be
                # recovered from conversation history when the client returns. Explicit
                # cancellation remains available through POST /v1/runs/{run_id}/cancel.
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(
        translated_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-GeoNemo-Run-Id": run.id,
        },
    )


def _list_runs(
    runtime: Any,
    *,
    project_id: str | None,
    from_time: datetime | None,
    to_time: datetime | None,
    **filters: Any,
) -> tuple[list[Any], int]:
    if project_id is not None:
        try:
            project_id = validate_project_id(project_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if from_time and to_time and from_time > to_time:
        raise HTTPException(status_code=422, detail="from_time must not follow to_time")
    return _store(runtime).list_runs(
        project_id=project_id, from_time=from_time, to_time=to_time, **filters
    )


# The run filters that monitoring reads by (#96, decision P117), beyond agent, project,
# status and time. An identity that is not a stored record's matches no run.
_RunInstance = Annotated[str | None, Query(description="Runs of this agent instance.")]
_RunRelease = Annotated[str | None, Query(description="Runs of deployments of this release.")]
_RunDeployment = Annotated[str | None, Query(description="Runs of this deployment.")]
_RunConversation = Annotated[str | None, Query(description="Runs of this conversation.")]
_RunExecution = Annotated[str | None, Query(description="Runs related to this workflow execution.")]
_RunRelated = Annotated[
    str | None,
    Query(
        description=(
            "Runs that share a workflow execution with this run, or that this run follows "
            "or precedes; never the run itself."
        )
    ),
]


@router.get("/v1/runs", response_model=RunPage, summary="List runs")
def list_runs(
    runtime: RuntimeDep,
    agent_id: str | None = None,
    project_id: str | None = None,
    status: RunStatus | None = None,
    from_time: datetime | None = None,
    to_time: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    agent_instance_id: _RunInstance = None,
    release_id: _RunRelease = None,
    deployment_id: _RunDeployment = None,
    conversation_id: _RunConversation = None,
    workflow_execution_id: _RunExecution = None,
    related_to_run_id: _RunRelated = None,
) -> RunPage:
    """Lists runs filtered by agent, project, status, instance, release, deployment, conversation,
    workflow execution, related run and time range, paged by `limit` (at most 500) and `offset`.
    """
    items, total = _list_runs(
        runtime,
        agent_id=agent_id,
        agent_instance_id=agent_instance_id,
        release_id=release_id,
        deployment_id=deployment_id,
        conversation_id=conversation_id,
        workflow_execution_id=workflow_execution_id,
        related_to_run_id=related_to_run_id,
        project_id=project_id,
        status=status,
        from_time=from_time,
        to_time=to_time,
        limit=limit,
        offset=offset,
    )
    return RunPage(
        items=[Run.model_validate(item) for item in items], total=total, limit=limit, offset=offset
    )


def _run_traces(store: AgentStore, runs: list[Any]) -> list[RunTrace]:
    relations = store.runs_trace_relations([run.id for run in runs])
    traces = []
    for run in runs:
        trace = RunTrace.model_validate(run)
        trace.trace_relations = relations.get(run.id, [])
        traces.append(trace)
    return traces


@router.get("/v1/run-traces", response_model=RunTracePage, summary="List run traces")
def list_run_traces(
    runtime: RuntimeDep,
    agent_id: str | None = None,
    project_id: str | None = None,
    status: RunStatus | None = None,
    from_time: datetime | None = None,
    to_time: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    agent_instance_id: _RunInstance = None,
    release_id: _RunRelease = None,
    deployment_id: _RunDeployment = None,
    conversation_id: _RunConversation = None,
    workflow_execution_id: _RunExecution = None,
    related_to_run_id: _RunRelated = None,
) -> RunTracePage:
    """The runs ``GET /v1/runs`` lists, with their trace identity and relations."""
    items, total = _list_runs(
        runtime,
        agent_id=agent_id,
        agent_instance_id=agent_instance_id,
        release_id=release_id,
        deployment_id=deployment_id,
        conversation_id=conversation_id,
        workflow_execution_id=workflow_execution_id,
        related_to_run_id=related_to_run_id,
        project_id=project_id,
        status=status,
        from_time=from_time,
        to_time=to_time,
        limit=limit,
        offset=offset,
    )
    traces = _run_traces(_store(runtime), items)
    return RunTracePage(items=traces, total=total, limit=limit, offset=offset)


@router.get("/v1/run-traces/{run_id}", response_model=RunTrace, summary="Get run trace")
def get_run_trace(run_id: str, runtime: RuntimeDep) -> RunTrace:
    """One run with its trace identity and relations."""
    store = _store(runtime)
    try:
        return _run_traces(store, [store.get_run(run_id)])[0]
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/v1/runs/{run_id}", response_model=Run, summary="Get run")
def get_run(run_id: str, runtime: RuntimeDep) -> Run:
    """Returns one run. Returns 404 for an unknown run."""
    try:
        return _store(runtime).get_run(run_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.post("/v1/runs/{run_id}/cancel", response_model=Run, summary="Cancel run")
def cancel_run(run_id: str, runtime: RuntimeDep) -> Run:
    """Requests cancellation of a run and returns it. Returns 404 for an unknown run."""
    try:
        return _store(runtime).request_run_cancel(run_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get(
    "/v1/runs/{run_id}/events",
    summary="Stream run events",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def stream_run_events(
    run_id: str,
    request: Request,
    runtime: RuntimeDep,
    after_sequence: Annotated[int, Query(ge=0)] = 0,
    follow: bool = False,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> StreamingResponse:
    """Streams a run's events as server-sent events after `after_sequence`; `Last-Event-ID` resumes.
    With `follow=true` the stream stays open for new events. Returns 404 for an unknown run.
    """
    store = _store(runtime)
    try:
        store.get_run(run_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    if last_event_id is not None:
        try:
            after_sequence = max(after_sequence, int(last_event_id))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Last-Event-ID must be an integer") from exc

    async def events() -> AsyncIterator[str]:
        cursor = after_sequence
        while True:
            rows = store.run_events(run_id, after_sequence=cursor)
            for row in rows:
                cursor = row.sequence
                data = json.dumps(row.model_dump(mode="json"), separators=(",", ":"))
                yield f"id: {row.sequence}\nevent: {row.event}\ndata: {data}\n\n"
            run = store.get_run(run_id)
            if not follow or run.status in {
                RunStatus.SUCCEEDED,
                RunStatus.FAILED,
                RunStatus.CANCELLED,
            }:
                return
            if await request.is_disconnected():
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
