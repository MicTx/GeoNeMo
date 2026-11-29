# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Product-safe agent definition views, local revisions, and exports."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from geonemo.core.api.deps import RuntimeDep
from geonemo.reference.orchestration.agent_service.admission import (
    AgentAdmissionError,
    AgentValidatorUnavailable,
    packaged_skill_paths,
    replace_agent_definition,
)
from geonemo.reference.orchestration.agent_service.admission import admit_agent_root as admit_root
from geonemo.reference.orchestration.agent_service.models import (
    Agent,
    AgentLifecycle,
    PlatformRegistrationStatus,
)
from geonemo.reference.orchestration.agent_service.store import AgentNotFoundError
from geonemo.reference.orchestration.agent_service.tool_requirements import for_runtime

router = APIRouter(tags=["agent-definitions"])


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class AgentDefinitionList(_ApiModel):
    items: list[Agent]


class DefinitionOptions(_ApiModel):
    model_ids: list[str] = Field(default_factory=list)
    skills: list[str]
    tools: list[str]


class AgentDefinitionOptions(DefinitionOptions):
    tool_skill_requirements: dict[str, str] = Field(default_factory=dict)


class AgentLaunchRequirements(_ApiModel):
    collection_required_tools: list[str]
    # The release's tools that send images to the deployment's model themselves, so the
    # model must accept images (a use case's ``vision_tools``).
    image_input_required_tools: list[str] = Field(default_factory=list)


class AgentDefinition(_ApiModel):
    agent: Agent
    description: str
    system_instructions: str
    task_instructions: str
    model_id: str
    temperature: float
    skills: list[str]
    allowed_tools: list[str]
    timeout_seconds: int
    max_turns: int
    lifecycle: AgentLifecycle
    interaction_modes: list[str]
    native_fields: dict[str, str | list[str]]
    release_id: str
    definition_digest: str
    custom: bool


class SaveAgentDefinitionRequest(_ApiModel):
    description: str = Field(min_length=1, max_length=4_096)
    system_instructions: str = Field(min_length=1, max_length=100_000)
    task_instructions: str = Field(default="", max_length=100_000)
    model_id: str = Field(min_length=1, max_length=256)
    temperature: float = Field(ge=0, le=2)
    skills: list[str] = Field(default_factory=list, max_length=64)
    allowed_tools: list[str] = Field(default_factory=list, max_length=128)
    timeout_seconds: int = Field(ge=1, le=3_600)
    max_turns: int = Field(ge=1, le=128)
    lifecycle: AgentLifecycle
    interaction_modes: list[str] = Field(default_factory=list, max_length=8)
    expected_definition_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$", max_length=71)

    @field_validator("interaction_modes")
    @classmethod
    def supported_modes(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values) or any(value != "chat" for value in values):
            raise ValueError("interaction_modes contains an unsupported or duplicate mode")
        return values


def _store(runtime: Any):
    store = getattr(runtime, "agent_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="agent hosting is unavailable")
    return store


def _not_found(exc: AgentNotFoundError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


def _release_definition(
    runtime: Any, agent: Agent, release_id: str | None = None
) -> AgentDefinition:
    releases = _store(runtime).list_releases(agent.id)
    if not releases:
        raise HTTPException(status_code=409, detail="agent has no imported definition")
    release = _store(runtime).get_release(agent.id, release_id) if release_id else releases[0]
    config = release.config
    instructions = (
        config.get("instructions") if isinstance(config.get("instructions"), dict) else {}
    )
    system = instructions.get("system") if isinstance(instructions.get("system"), dict) else {}
    task = instructions.get("task") if isinstance(instructions.get("task"), dict) else {}
    models = config.get("models") if isinstance(config.get("models"), dict) else {}
    model = models.get("default") if isinstance(models.get("default"), dict) else {}
    runtime_config = config.get("runtime") if isinstance(config.get("runtime"), dict) else {}
    harnesses = config.get("harnesses") if isinstance(config.get("harnesses"), dict) else {}
    mcp = config.get("mcp") if isinstance(config.get("mcp"), dict) else {}
    servers = mcp.get("servers") if isinstance(mcp.get("servers"), dict) else {}
    geonemo = servers.get("geonemo") if isinstance(servers.get("geonemo"), dict) else {}
    tools = config.get("tools") if isinstance(config.get("tools"), dict) else {}
    environment = config.get("environment") if isinstance(config.get("environment"), dict) else {}
    telemetry = config.get("telemetry") if isinstance(config.get("telemetry"), dict) else {}
    native_fields: dict[str, str | list[str]] = {
        "schema_version": str(config.get("config_format", "")),
        "harness": str(config.get("default_harness", "")),
        "harnesses": sorted(str(value) for value in harnesses),
        "mcp_transport": str(geonemo.get("transport", "")),
        "mcp_scope_path": [str(value) for value in geonemo.get("args", [])],
        "blocked_tools": [str(value) for value in tools.get("blocked", [])],
        "provider_credentials": [
            str(value.get("api_key_env"))
            for value in models.values()
            if isinstance(value, dict) and value.get("api_key_env")
        ],
        "environment_paths": [f"{key}={value}" for key, value in sorted(environment.items())],
        "telemetry_wiring": str(telemetry.get("provider", "")),
    }
    return AgentDefinition(
        agent=agent,
        description=str(config.get("description") or agent.description),
        system_instructions=str(system.get("content") or ""),
        task_instructions=str(task.get("content") or ""),
        model_id=str(model.get("model") or ""),
        temperature=float(model.get("temperature", 0)),
        skills=list(release.skill_paths),
        allowed_tools=list(release.allowed_tools),
        timeout_seconds=int(runtime_config.get("timeout_seconds", 300)),
        max_turns=int(runtime_config.get("max_turns", 24)),
        lifecycle=agent.lifecycle,
        interaction_modes=list(agent.interaction_modes),
        native_fields=native_fields,
        release_id=release.id,
        definition_digest=release.definition_digest,
        custom=(
            release.ci_provenance.get("origin") == "agent-definition-ui"
            or bool(agent.source_revision and agent.source_revision.startswith("custom:"))
        ),
    )


def _updated_config(config: dict[str, Any], update: SaveAgentDefinitionRequest) -> dict[str, Any]:
    definition = {**config}
    definition["description"] = update.description
    instructions = dict(definition.get("instructions") or {})
    system = dict(instructions.get("system") or {})
    system["content"] = update.system_instructions
    instructions["system"] = system
    if update.task_instructions:
        task = dict(instructions.get("task") or {})
        task["content"] = update.task_instructions
        instructions["task"] = task
    else:
        instructions.pop("task", None)
    definition["instructions"] = instructions

    models = dict(definition.get("models") or {})
    default_model = dict(models.get("default") or {})
    default_model["model"] = update.model_id
    default_model["temperature"] = update.temperature
    models["default"] = default_model
    definition["models"] = models

    skills = dict(definition.get("skills") or {})
    skills["paths"] = list(update.skills)
    definition["skills"] = skills

    mcp = dict(definition.get("mcp") or {})
    servers = dict(mcp.get("servers") or {})
    geonemo = dict(servers.get("geonemo") or {})
    geonemo["allowed_tools"] = list(update.allowed_tools)
    servers["geonemo"] = geonemo
    mcp["servers"] = servers
    definition["mcp"] = mcp

    runtime_config = dict(definition.get("runtime") or {})
    runtime_config["timeout_seconds"] = update.timeout_seconds
    runtime_config["max_turns"] = update.max_turns
    definition["runtime"] = runtime_config
    return definition


def _prepare_local_definition(
    runtime: Any,
    agent: Agent,
    update: SaveAgentDefinitionRequest,
    *,
    release_id: str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    store = _store(runtime)
    releases = store.list_releases(agent.id)
    if not releases:
        raise HTTPException(status_code=409, detail="agent has no imported definition")
    base = store.get_release(agent.id, release_id) if release_id else releases[0]
    if base.definition_digest != update.expected_definition_digest:
        raise HTTPException(
            status_code=409,
            detail="agent definition changed; reload before saving",
        )

    config = _updated_config(base.config, update)
    try:
        archive = replace_agent_definition(store.release_archive(base.id), config)
        admitted = admit_root(
            archive,
            image_ref=base.image_ref,
            allowed_prefixes=tuple(runtime.settings.agent_allowed_image_prefixes),
            validator=getattr(runtime, "agent_platform", None),
            requirements=for_runtime(runtime),
        )
    except AgentAdmissionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AgentValidatorUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return base, admitted, config


def _register_local_release(
    runtime: Any,
    agent: Agent,
    update: SaveAgentDefinitionRequest,
    *,
    name: str | None = None,
    release_id: str | None = None,
) -> str:
    store = _store(runtime)
    base, admitted, _config = _prepare_local_definition(
        runtime, agent, update, release_id=release_id
    )
    if name is not None:
        if any(existing.name == name for existing in store.list_agents()):
            raise HTTPException(409, "a definition with this name already exists")
        config = {**admitted.config, "name": name}
        try:
            admitted = admit_root(
                replace_agent_definition(admitted.archive, config),
                image_ref=base.image_ref,
                allowed_prefixes=tuple(runtime.settings.agent_allowed_image_prefixes),
                validator=getattr(runtime, "agent_platform", None),
                requirements=for_runtime(runtime),
            )
        except AgentAdmissionError as exc:
            raise HTTPException(422, str(exc)) from exc
        except AgentValidatorUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
    source_revision = f"custom:{admitted.definition_digest.removeprefix('sha256:')[:40]}"
    imported = store.create_import(
        admitted,
        source_repository=None,
        source_revision=source_revision,
        ci_provenance={
            "origin": "agent-definition-ui",
            "base_release_id": base.id,
            **{
                key: base.ci_provenance[key]
                for key in ("scope_contract", "execution_contract", "image_ref")
                if key in base.ci_provenance
            },
        },
    )
    release = store.commit_import(imported.id)
    if release.platform_registration_status != PlatformRegistrationStatus.REGISTERED:
        platform = getattr(runtime, "agent_platform", None)
        register = getattr(platform, "register_release", None)
        if register is None:
            store.fail_release_registration(
                imported.id,
                release.id,
                "private NeMo Platform registration is unavailable",
            )
            raise HTTPException(
                status_code=503,
                detail="private NeMo Platform registration is unavailable",
            )
        try:
            registration = register(release, store.release_archive(release.id))
        except Exception as exc:  # noqa: BLE001 - private Platform boundary
            store.fail_release_registration(
                imported.id,
                release.id,
                str(exc)[:1_000] or "private NeMo Platform registration failed",
            )
            raise HTTPException(
                status_code=503,
                detail="private NeMo Platform registration failed",
            ) from exc
        store.complete_release_registration(
            imported.id,
            release.id,
            workspace=registration.workspace,
            platform_agent_id=registration.id,
            platform_agent_name=registration.name,
            platform_fileset_name=registration.fileset_name,
            platform_config_digest=registration.config_digest,
        )

    store.update_agent_profile(
        release.agent_id,
        lifecycle=update.lifecycle,
        interaction_modes=update.interaction_modes,
        source_revision=source_revision,
        synchronized_at=datetime.now(UTC),
    )
    return release.agent_id


@router.get(
    "/v1/agent-definitions", response_model=AgentDefinitionList, summary="List agent definitions"
)
def list_agent_definitions(
    runtime: RuntimeDep,
    include_archived: bool = False,
) -> AgentDefinitionList:
    """Lists agent definitions. Archived ones are left out unless `include_archived` is true."""
    items = _store(runtime).list_agents()
    if not include_archived:
        items = [item for item in items if item.lifecycle != AgentLifecycle.ARCHIVED]
    return AgentDefinitionList(items=items)


def _editor_options(
    runtime: Any, agent_id: str | None = None, release_id: str | None = None
) -> AgentDefinitionOptions:
    store = _store(runtime)
    try:
        agents = [store.get_agent(agent_id)] if agent_id is not None else store.list_agents()
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    try:
        releases = (
            [store.get_release(agent_id, release_id)]
            if agent_id and release_id
            else [release for agent in agents for release in store.list_releases(agent.id)[:1]]
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc
    if agent_id is not None and not releases:
        raise HTTPException(status_code=409, detail="agent has no imported definition")
    skills = {
        path
        for release in releases
        for path in packaged_skill_paths(store.release_archive(release.id))
    }
    offered = for_runtime(runtime).editor_tools(skills)
    return AgentDefinitionOptions(
        model_ids=[],
        skills=sorted(skills),
        tools=list(offered),
        tool_skill_requirements={tool: skill for tool, skill in offered.items() if skill},
    )


@router.get(
    "/v1/agent-definitions/editor-options",
    response_model=DefinitionOptions,
    summary="Get definition editor options",
)
def definition_options(runtime: RuntimeDep) -> DefinitionOptions:
    """Lists the model IDs, skills and tools that can be chosen when editing any agent
    definition.
    """
    options = _editor_options(runtime)
    return DefinitionOptions(
        model_ids=options.model_ids, skills=options.skills, tools=options.tools
    )


@router.get(
    "/v1/agent-definitions/{agent_id}/editor-options",
    response_model=AgentDefinitionOptions,
    summary="Get agent editor options",
)
def agent_definition_options(
    agent_id: str, runtime: RuntimeDep, release_id: str | None = None
) -> AgentDefinitionOptions:
    """Lists the same editor options for one agent, optionally for a specific release. Returns 404
    for an unknown agent.
    """
    return _editor_options(runtime, agent_id, release_id)


@router.get(
    "/v1/agent-definitions/{agent_id}",
    response_model=AgentDefinition,
    summary="Get agent definition",
)
def get_agent_definition(
    agent_id: str, runtime: RuntimeDep, release_id: str | None = None
) -> AgentDefinition:
    """Returns an agent's definition for its current release, or for `release_id` when given.
    Returns 404 for an unknown agent.
    """
    try:
        return _release_definition(runtime, _store(runtime).get_agent(agent_id), release_id)
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.put(
    "/v1/agent-definitions/{agent_id}",
    response_model=AgentDefinition,
    summary="Save agent definition",
)
def save_agent_definition(
    agent_id: str,
    body: SaveAgentDefinitionRequest,
    runtime: RuntimeDep,
) -> AgentDefinition:
    """Saves an edited definition by registering it as a new local release of the agent, and returns
    the resulting definition. Returns 404 for an unknown agent.
    """
    try:
        agent = _store(runtime).get_agent(agent_id)
        _register_local_release(runtime, agent, body)
        return _release_definition(runtime, _store(runtime).get_agent(agent_id))
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.post("/v1/agent-definitions/{agent_id}/download", summary="Download agent definition")
def download_agent_definition(
    agent_id: str,
    body: SaveAgentDefinitionRequest,
    runtime: RuntimeDep,
    release_id: str | None = None,
) -> Response:
    """Returns the edited definition as a YAML file with the profile metadata as leading comments.
    Nothing is saved.
    """
    try:
        agent = _store(runtime).get_agent(agent_id)
        _base, _admitted, config = _prepare_local_definition(
            runtime, agent, body, release_id=release_id
        )
        profile_header = (
            "# GeoNeMo agent profile metadata (apply separately to agents/catalog.yaml)\n"
            f"# lifecycle: {body.lifecycle.value}\n"
            "# interaction_modes: "
            f"{', '.join(body.interaction_modes) if body.interaction_modes else 'none'}\n"
        )
        content = (profile_header + yaml.safe_dump(config, sort_keys=False)).encode("utf-8")
        return Response(
            content=content,
            media_type="application/yaml",
            headers={
                "Content-Disposition": f'attachment; filename="{agent.name}-agent.yaml"',
                "X-Content-Type-Options": "nosniff",
            },
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


class CopyAgentDefinitionRequest(_ApiModel):
    release_id: str | None = None
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,127}$")
    specialization: SaveAgentDefinitionRequest


class DefinitionProfileRequest(_ApiModel):
    lifecycle: AgentLifecycle


@router.post(
    "/v1/agent-definitions/{agent_id}/copy",
    response_model=AgentDefinition,
    status_code=201,
    summary="Copy agent definition",
)
def copy_agent_definition(agent_id: str, body: CopyAgentDefinitionRequest, runtime: RuntimeDep):
    """Creates a new agent from an existing one, with the given name and specialization, and returns
    the copy (201).
    """
    try:
        agent = _store(runtime).get_agent(agent_id)
        copied_id = _register_local_release(
            runtime, agent, body.specialization, name=body.name, release_id=body.release_id
        )
        return _release_definition(runtime, _store(runtime).get_agent(copied_id))
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.patch(
    "/v1/agent-definitions/{agent_id}/profile",
    response_model=Agent,
    summary="Set agent lifecycle state",
)
def update_definition_profile(agent_id: str, body: DefinitionProfileRequest, runtime: RuntimeDep):
    """Sets an agent's lifecycle state. New deployments and instances require an active agent.
    Returns 404 for an unknown agent.
    """
    store = _store(runtime)
    try:
        agent = store.get_agent(agent_id)
        return store.update_agent_profile(
            agent.id,
            lifecycle=body.lifecycle,
            interaction_modes=agent.interaction_modes,
            source_revision=agent.source_revision or "local-profile",
            synchronized_at=datetime.now(UTC),
        )
    except AgentNotFoundError as exc:
        raise _not_found(exc) from exc


@router.get(
    "/v1/agent-definitions/{agent_id}/launch-requirements",
    response_model=AgentLaunchRequirements,
    summary="Get launch requirements",
)
def launch_requirements(
    agent_id: str, runtime: RuntimeDep, release_id: str | None = None
) -> AgentLaunchRequirements:
    """Lists the tools of an agent, or of one release, that require the launch to select imagery
    collections.
    """
    options = _editor_options(runtime, agent_id, release_id)
    requirements = for_runtime(runtime)
    return AgentLaunchRequirements(
        collection_required_tools=sorted(requirements.collection_tools.intersection(options.tools)),
        image_input_required_tools=sorted(requirements.vision_tools.intersection(options.tools)),
    )
