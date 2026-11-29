# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest
from geonemo_services_client import AgentScopeV1

from geonemo_agents.runtime import validate_deployment_scope


def _scope(path: Path) -> Path:
    scope_file = path / "geonemo-scope.json"
    scope_file.write_bytes(
        AgentScopeV1(
            services_url="http://services-api:8000",
            project_id="default",
            allowed_collections=("collection-a",),
            allowed_tools=("catalog_search",),
            skills=("geonemo-imagery-discovery",),
            skills_revision="a" * 40,
            skills_root="/tmp/nemo/workspace/skills",
            agent_name="observer",
            agent_revision="sha256:" + "b" * 64,
        ).to_json_bytes()
    )
    return scope_file


def test_runtime_accepts_shared_scope_before_starting_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEONEMO_VISION_BASE_URL", raising=False)
    monkeypatch.delenv("GEONEMO_VISION_MODEL", raising=False)
    settings = validate_deployment_scope(_scope(tmp_path))

    assert settings.scope.agent_name == "observer"
    assert settings.scope.agent_revision == "sha256:" + "b" * 64


def test_runtime_rejects_incompatible_scope_before_starting_server(tmp_path: Path) -> None:
    scope_file = tmp_path / "geonemo-scope.json"
    scope_file.write_text('{"services_endpoint":"http://old-contract"}', encoding="utf-8")

    with pytest.raises(ValueError):
        validate_deployment_scope(scope_file)
