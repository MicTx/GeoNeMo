# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded records shared by the agent API, controller, and persistence adapters."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import AliasChoices, Field, field_validator

# The records that monitoring also returns are in the agent service contract (P33).
from geonemo.client.agent_records import (  # noqa: F401 - re-exported
    Agent,
    AgentDeployment,
    AgentLifecycle,
    AgentModel,
    DeploymentLog,
    DeploymentStatus,
    Run,
    RunStatus,
)
from geonemo.client.agent_runs import AgentTraceContext  # noqa: F401 - re-exported


class ImportStatus(StrEnum):
    READY = "ready"
    REGISTERING = "registering"
    REGISTRATION_FAILED = "registration_failed"
    COMMITTED = "committed"


class PlatformRegistrationStatus(StrEnum):
    REGISTERING = "registering"
    REGISTERED = "registered"
    FAILED = "failed"


class ConversationSessionStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    CLOSING = "closing"
    CLOSED = "closed"
    FAILED = "failed"


class MessageReferenceKind(StrEnum):
    CATALOG_RECORD = "catalog_record"
    GKB_ARTIFACT = "gkb_artifact"


class MessageReference(AgentModel):
    kind: MessageReferenceKind = Field(
        validation_alias=AliasChoices("type", "kind"), serialization_alias="type"
    )
    reference_id: str = Field(
        min_length=1,
        max_length=512,
        validation_alias=AliasChoices("id", "reference_id"),
        serialization_alias="id",
    )
    collection: str | None = Field(default=None, max_length=128)
    label: str | None = Field(default=None, max_length=256)

    @field_validator("reference_id")
    @classmethod
    def safe_identifier(cls, value: str) -> str:
        if "://" in value or value.startswith(("/", "~")) or ".." in value.split("/"):
            raise ValueError("reference_id must not be a URL or host path")
        return value


class AgentImport(AgentModel):
    id: str
    status: ImportStatus
    agent_name: str
    description: str
    definition_digest: str
    image_ref: str
    image_digest: str
    source_repository: str | None = None
    source_revision: str | None = None
    ci_provenance: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any]
    skills_revision: str
    skill_paths: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    files: list[str]
    created_at: datetime
    committed_release_id: str | None = None
    registration_error: str | None = None


class AgentRelease(AgentModel):
    id: str
    agent_id: str
    sequence: int = Field(ge=1)
    definition_digest: str
    image_ref: str
    image_digest: str
    source_repository: str | None = None
    source_revision: str | None = None
    ci_provenance: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any]
    skills_revision: str
    skill_paths: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    files: list[str]
    created_at: datetime
    platform_workspace: str | None = None
    platform_agent_id: str | None = None
    platform_agent_name: str | None = None
    platform_fileset_name: str | None = None
    platform_config_digest: str | None = None
    platform_registration_status: PlatformRegistrationStatus = (
        PlatformRegistrationStatus.REGISTERING
    )
    platform_registration_error: str | None = None
    platform_registered_at: datetime | None = None


class Conversation(AgentModel):
    id: str
    agent_id: str
    deployment_id: str
    release_id: str
    project_id: str
    collections: list[str] = Field(default_factory=list)
    title: str | None = None
    platform_session_id: str | None = None
    platform_session_name: str | None = None
    session_status: ConversationSessionStatus = ConversationSessionStatus.PENDING
    session_error: str | None = None
    session_created_at: datetime | None = None
    close_requested_at: datetime | None = None
    closed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ConversationMessage(AgentModel):
    id: str
    conversation_id: str
    run_id: str | None = None
    sequence: int = Field(ge=1)
    role: str = Field(pattern=r"^(user|assistant|system|tool)$")
    content: str = Field(max_length=1_000_000)
    references: list[MessageReference] = Field(default_factory=list, max_length=32)
    created_at: datetime


class RunEvent(AgentModel):
    run_id: str
    sequence: int = Field(ge=1)
    event: str = Field(min_length=1, max_length=128)
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class AgentInstance(AgentModel):
    """Private immutable launch snapshot plus independently mutable organization."""

    id: str
    name: str
    agent_id: str
    release_id: str
    deployment_id: str
    conversation_id: str | None = None
    initial_run_id: str | None = None
    initial_prompt: str
    work_mode: str = "interactive"
    execution_contract: str | None = None
    run_immediately: bool = True
    publication_requested: bool = False
    regional_criteria: dict[str, Any] | None = None
    project_id: str
    collections: list[str]
    datasets: list[str] = Field(default_factory=list)
    swarm_name: str | None = None
    ttl_seconds: int | None
    definition_digest: str
    specialization: dict[str, Any]
    effective_release: AgentRelease
    request_digest: str
    idempotency_key: str
    error: str | None = None
    created_at: datetime
    updated_at: datetime
