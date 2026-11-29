# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned deployment contract shared by the agent host and runtime."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from geonemo.client._models import WireModel

AGENT_SCOPE_SCHEMA_VERSION = "geonemo-agent-scope/v1"
MAX_AGENT_SCOPE_BYTES = 64 * 1024
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_DEFINITION_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


class AgentScopeV1(WireModel):
    """Immutable, credential-free scope injected into one hosted agent."""

    schema_version: Literal["geonemo-agent-scope/v1"] = AGENT_SCOPE_SCHEMA_VERSION
    services_url: str = Field(min_length=1, max_length=2048)
    project_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    allowed_collections: tuple[str, ...] = Field(max_length=32)
    allowed_datasets: tuple[str, ...] = Field(default=(), max_length=32)
    allowed_tools: tuple[str, ...] = Field(min_length=1, max_length=64)
    skills: tuple[str, ...] = Field(min_length=1, max_length=64)
    skills_revision: str
    skills_root: str = Field(min_length=1, max_length=4096)
    agent_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    agent_revision: str
    vision_base_url: str | None = Field(default=None, min_length=1, max_length=2048)
    vision_model: str | None = Field(default=None, min_length=1, max_length=256)

    @field_validator("services_url", "vision_base_url")
    @classmethod
    def _credential_free_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("URL must be a credential-free HTTP(S) URL")
        return value.rstrip("/")

    @field_validator("allowed_collections", "allowed_datasets", "allowed_tools", "skills")
    @classmethod
    def _bounded_unique_names(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(values)) != len(values) or any(not _NAME.fullmatch(value) for value in values):
            raise ValueError("values must be unique bounded names")
        return values

    @field_validator("skills_revision")
    @classmethod
    def _full_skills_revision(cls, value: str) -> str:
        if not _FULL_SHA.fullmatch(value):
            raise ValueError("skills_revision must be a lowercase full Git SHA")
        return value

    @field_validator("agent_revision")
    @classmethod
    def _definition_revision(cls, value: str) -> str:
        if not _DEFINITION_DIGEST.fullmatch(value):
            raise ValueError("agent_revision must be a SHA-256 definition digest")
        return value

    @field_validator("skills_root")
    @classmethod
    def _absolute_skills_root(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("skills_root must be absolute")
        return value

    @model_validator(mode="after")
    def _complete_vision_route(self) -> AgentScopeV1:
        if bool(self.vision_base_url) != bool(self.vision_model):
            raise ValueError("vision_base_url and vision_model must be configured together")
        return self

    def to_json_bytes(self) -> bytes:
        """Return the canonical bounded deployment-file representation."""

        payload = self.model_dump_json(exclude_none=True, indent=2).encode("utf-8") + b"\n"
        if len(payload) > MAX_AGENT_SCOPE_BYTES:
            raise ValueError("agent scope exceeds 64 KiB")
        return payload

    @classmethod
    def from_file(cls, path: Path) -> AgentScopeV1:
        """Load a bounded regular file without following a scope-file symlink."""

        if not path.is_absolute() or path.is_symlink():
            raise ValueError("scope file must be an absolute regular file")
        try:
            if not path.is_file() or path.stat().st_size > MAX_AGENT_SCOPE_BYTES:
                raise ValueError("scope file must be an absolute bounded regular file")
            value = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError("could not read scope file") from exc
        except json.JSONDecodeError as exc:
            raise ValueError("scope file must contain valid JSON") from exc
        return cls.model_validate(value)


class AgentScopeV2(AgentScopeV1):
    """Managed-work scope; assigned work remains server-owned, not prompt authority."""

    schema_version: Literal["geonemo-agent-scope/v2"] = "geonemo-agent-scope/v2"
    instance_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    workflow_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    capabilities: tuple[Literal["gkb.write"], ...] = ()


class AgentScopeV3(AgentScopeV1):
    """Instance authority for durable execution, without mission routing."""

    schema_version: Literal["geonemo-agent-scope/v3"] = "geonemo-agent-scope/v3"
    execution_contract: Literal["geonemo-agent-execution/v1"] = "geonemo-agent-execution/v1"
    instance_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    capabilities: tuple[Literal["gkb.write"], ...] = ()


def parse_agent_scope(value: dict) -> AgentScopeV1 | AgentScopeV2 | AgentScopeV3:
    model = {
        "geonemo-agent-scope/v1": AgentScopeV1,
        "geonemo-agent-scope/v2": AgentScopeV2,
        "geonemo-agent-scope/v3": AgentScopeV3,
    }.get(value.get("schema_version"), AgentScopeV1)
    return model.model_validate(value)


__all__ = [
    "AGENT_SCOPE_SCHEMA_VERSION",
    "AgentScopeV1",
    "AgentScopeV2",
    "AgentScopeV3",
    "MAX_AGENT_SCOPE_BYTES",
    "parse_agent_scope",
]
