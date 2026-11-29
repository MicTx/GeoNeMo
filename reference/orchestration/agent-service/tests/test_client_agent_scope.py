# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from geonemo.reference.orchestration.agent_service.client.agent_scope import (
    AGENT_SCOPE_SCHEMA_VERSION,
    AgentScopeV1,
)


def _scope() -> AgentScopeV1:
    return AgentScopeV1(
        services_url="http://services-api:8000/",
        project_id="default",
        allowed_collections=("collection-a",),
        allowed_datasets=("dataset-a",),
        allowed_tools=("catalog_search",),
        skills=("geonemo-imagery-discovery",),
        skills_revision="a" * 40,
        skills_root="/tmp/nemo/workspace/skills",
        agent_name="observer",
        agent_revision="sha256:" + "b" * 64,
    )


def test_agent_scope_round_trips_versioned_native_json(tmp_path: Path) -> None:
    scope_file = tmp_path / "scope.json"
    scope_file.write_bytes(_scope().to_json_bytes())

    loaded = AgentScopeV1.from_file(scope_file)

    assert loaded == _scope()
    assert loaded.schema_version == AGENT_SCOPE_SCHEMA_VERSION
    assert loaded.services_url == "http://services-api:8000"
    payload = json.loads(scope_file.read_text(encoding="utf-8"))
    assert payload["allowed_collections"] == ["collection-a"]
    assert payload["allowed_datasets"] == ["dataset-a"]


def test_agent_scope_rejects_unknown_fields_and_versions() -> None:
    payload = _scope().model_dump(mode="json")
    payload["credential"] = "must-not-cross-this-boundary"
    with pytest.raises(ValidationError):
        AgentScopeV1.model_validate(payload)

    payload.pop("credential")
    payload["schema_version"] = "geonemo-agent-scope/v2"
    with pytest.raises(ValidationError):
        AgentScopeV1.model_validate(payload)


def test_agent_scope_rejects_credentials_in_urls() -> None:
    payload = _scope().model_dump(mode="json")
    payload["services_url"] = "https://user:secret@services.example.test"

    with pytest.raises(ValidationError):
        AgentScopeV1.model_validate(payload)
