# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed scope accepted by the stdio MCP bridge."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SCOPE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ToolScope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    services_endpoint: str = Field(min_length=1, max_length=2048)
    instance_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    project_id: str = Field(default="default", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    allowed_collections: frozenset[str] = Field(default_factory=frozenset, max_length=128)
    allowed_datasets: frozenset[str] = Field(default_factory=frozenset, max_length=32)
    allowed_tools: frozenset[str] = Field(default_factory=frozenset, max_length=32)

    # Additional projects are granted only by host configuration. Empty keeps
    # the original single-project boundary; "*" grants all GKB projects.
    allowed_gkb_projects: frozenset[str] = Field(default_factory=frozenset, max_length=128)

    capabilities: frozenset[str] = Field(default_factory=frozenset, max_length=32)

    @field_validator("services_endpoint")
    @classmethod
    def _http_endpoint(cls, value: str) -> str:
        from httpx import URL

        url = URL(value)
        if url.scheme not in {"http", "https"} or not url.host:
            raise ValueError("services_endpoint must be an HTTP(S) origin")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("services_endpoint must not contain credentials, query, or fragment")
        return value.rstrip("/")

    @field_validator("allowed_collections")
    @classmethod
    def _collection_names(cls, values: frozenset[str]) -> frozenset[str]:
        for value in values:
            if value != "*" and not _SCOPE_NAME.fullmatch(value):
                raise ValueError("allowed_collections contains an invalid collection")
        return values

    @field_validator("allowed_datasets")
    @classmethod
    def _dataset_names(cls, values: frozenset[str]) -> frozenset[str]:
        if any(not _SCOPE_NAME.fullmatch(value) for value in values):
            raise ValueError("allowed_datasets contains an invalid dataset")
        return values

    @field_validator("allowed_gkb_projects")
    @classmethod
    def _gkb_project_names(cls, values: frozenset[str]) -> frozenset[str]:
        for value in values:
            if value != "*" and not _SCOPE_NAME.fullmatch(value):
                raise ValueError("allowed_gkb_projects contains an invalid project")
        return values

    def allows_gkb_project(self, project_id: str) -> bool:
        return (
            project_id == self.project_id
            or "*" in self.allowed_gkb_projects
            or project_id in self.allowed_gkb_projects
        )

    @classmethod
    def from_file(cls, path: Path) -> ToolScope:
        if path.is_symlink() or not path.is_file():
            raise ValueError("scope file must be a regular non-symlink file")
        if path.stat().st_size > 64 * 1024:
            raise ValueError("scope file exceeds 64 KiB")
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))


__all__ = ["ToolScope"]
