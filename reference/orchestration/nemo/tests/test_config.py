# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
from geonemo_services_client import AGENT_SCOPE_SCHEMA_VERSION, AgentScopeV1

from geonemo_agents.config import APPROVED_SKILLS_COMMIT, Settings


def _environment(tmp_path: Path, *, ship: bool = True) -> dict[str, str]:
    tools = ["gkb_search", "gkb_read"]
    skills = ["geonemo-gkb-research"]
    if ship:
        tools.extend(["catalog_search", "stage_raster", "ship_analyze"])
        skills.extend(["geonemo-imagery-discovery", "geonemo-ship-analysis"])
    return {
        "GEONEMO_SERVICES_URL": "https://services.example.test",
        "GEONEMO_SKILLS_ROOT": str(tmp_path),
        "GEONEMO_SKILLS_COMMIT": APPROVED_SKILLS_COMMIT,
        "GEONEMO_AGENT_NAME": "arbitrary-vessel-prototype" if ship else "research-prototype",
        "GEONEMO_AGENT_REVISION": "revision-1",
        "GEONEMO_ALLOWED_TOOLS": json.dumps(tools),
        "GEONEMO_SKILLS": json.dumps(skills),
        "GEONEMO_GKB_PROJECT_ID": "project-a",
        "GEONEMO_ALLOWED_COLLECTIONS": '["collection-a"]',
        "GEONEMO_RUN_ID": "run-1",
        "GEONEMO_VISION_BASE_URL": "https://gateway.example.test/v1",
        "GEONEMO_VISION_MODEL": "vision-model",
        "NVIDIA_API_KEY": "model-secret",
    }


def test_settings_accept_immutable_observer_scope(tmp_path: Path) -> None:
    settings = Settings.from_env(_environment(tmp_path))

    assert settings.services_url == "https://services.example.test"
    assert settings.skills_commit == APPROVED_SKILLS_COMMIT
    assert settings.scope.project_id == "project-a"
    assert settings.scope.collections == ("collection-a",)
    assert settings.scope.agent_name == "arbitrary-vessel-prototype"
    assert "ship_analyze" in settings.scope.allowed_tools
    assert settings.scope.run_id == "run-1"
    assert settings.vision_base_url == "https://gateway.example.test/v1"
    assert settings.vision_token == "model-secret"


def test_gkb_only_agent_needs_no_collection_or_provider_secret(tmp_path: Path) -> None:
    env = _environment(tmp_path, ship=False)
    env["GEONEMO_ALLOWED_COLLECTIONS"] = "[]"
    env.pop("GEONEMO_VISION_BASE_URL")
    env.pop("GEONEMO_VISION_MODEL")
    env.pop("NVIDIA_API_KEY")

    settings = Settings.from_env(env)

    assert settings.scope.collections == ()
    assert settings.vision_model is None
    assert settings.vision_base_url is None
    assert settings.vision_token is None


def test_settings_read_model_secret_from_absolute_file(tmp_path: Path) -> None:
    secret = tmp_path / "model-token"
    secret.write_text("mounted-secret\n", encoding="utf-8")
    environment = _environment(tmp_path)
    environment.pop("NVIDIA_API_KEY")
    environment["NVIDIA_API_KEY_FILE"] = str(secret)

    assert Settings.from_env(environment).vision_token == "mounted-secret"


def test_settings_loads_immutable_scope_file_and_inherited_gateway_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _environment(Path("/workspace/skills"))
    scope = AgentScopeV1(
        services_url=environment["GEONEMO_SERVICES_URL"],
        project_id=environment["GEONEMO_GKB_PROJECT_ID"],
        allowed_collections=("collection-a",),
        allowed_datasets=("dataset-a",),
        allowed_tools=tuple(json.loads(environment["GEONEMO_ALLOWED_TOOLS"])),
        skills=tuple(json.loads(environment["GEONEMO_SKILLS"])),
        skills_revision=environment["GEONEMO_SKILLS_COMMIT"],
        skills_root=environment["GEONEMO_SKILLS_ROOT"],
        agent_name=environment["GEONEMO_AGENT_NAME"],
        agent_revision="sha256:" + "a" * 64,
        vision_base_url=environment["GEONEMO_VISION_BASE_URL"],
        vision_model=environment["GEONEMO_VISION_MODEL"],
    )
    scope_file = tmp_path / "scope.json"
    scope_file.write_bytes(scope.to_json_bytes())
    monkeypatch.setenv("NVIDIA_API_KEY", "injected-placeholder")
    monkeypatch.setenv("GEONEMO_ALLOWED_DATASETS", '["outside"]')

    settings = Settings.from_scope_file(scope_file)

    assert settings.scope.project_id == "project-a"
    assert settings.scope.collections == ("collection-a",)
    assert settings.scope.datasets == ("dataset-a",)
    assert settings.vision_token == "injected-placeholder"


def test_scope_file_rejects_credentials(tmp_path: Path) -> None:
    scope_file = tmp_path / "scope.json"
    scope_file.write_text('{"NVIDIA_API_KEY":"forbidden"}', encoding="utf-8")

    with pytest.raises(ValueError):
        Settings.from_scope_file(scope_file)


def test_scope_file_rejects_unknown_schema_version(tmp_path: Path) -> None:
    scope_file = tmp_path / "scope.json"
    scope_file.write_text(
        json.dumps({"schema_version": AGENT_SCOPE_SCHEMA_VERSION + "-future"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        Settings.from_scope_file(scope_file)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GEONEMO_SERVICES_URL", "https://user:password@example.test"),
        ("GEONEMO_SKILLS_COMMIT", "A" * 40),
        ("GEONEMO_ALLOWED_COLLECTIONS", '["one", "one"]'),
        ("GEONEMO_AGENT_NAME", ""),
        ("GEONEMO_ALLOWED_TOOLS", '["made_up"]'),
    ],
)
def test_settings_reject_unsafe_scope(tmp_path: Path, name: str, value: str) -> None:
    environment = _environment(tmp_path)
    environment[name] = value

    with pytest.raises(ValueError):
        Settings.from_env(environment)


def test_settings_require_the_services_url(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    del environment["GEONEMO_SERVICES_URL"]

    with pytest.raises(ValueError, match="GEONEMO_SERVICES_URL"):
        Settings.from_env(environment)


def test_observer_requires_nonempty_collection_allowlist(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    environment["GEONEMO_ALLOWED_COLLECTIONS"] = "[]"

    with pytest.raises(ValueError, match="ALLOWED_COLLECTIONS"):
        Settings.from_env(environment)


def test_observer_can_start_in_read_only_inspection_mode(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    environment.pop("GEONEMO_VISION_BASE_URL")
    environment.pop("GEONEMO_VISION_MODEL")
    environment.pop("NVIDIA_API_KEY")

    settings = Settings.from_env(environment)

    assert settings.vision_model is None
    assert settings.vision_base_url is None
    assert settings.vision_token is None


def test_provider_model_and_key_must_be_configured_together(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    environment.pop("NVIDIA_API_KEY")

    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        Settings.from_env(environment)


def test_non_ship_agent_ignores_inherited_agent_gateway_key(tmp_path: Path) -> None:
    environment = _environment(tmp_path, ship=False)
    environment["GEONEMO_ALLOWED_COLLECTIONS"] = "[]"
    environment.pop("GEONEMO_VISION_BASE_URL")
    environment.pop("GEONEMO_VISION_MODEL")

    settings = Settings.from_env(environment)

    assert settings.vision_token is None


def test_managed_v2_scope_preserves_identity_and_v1_drops_inherited_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from geonemo_services_client import AgentScopeV2

    base = AgentScopeV1(
        services_url="https://services.example.test",
        project_id="project",
        allowed_collections=("scenes",),
        allowed_tools=("gkb_read",),
        skills=("geonemo-gkb-research",),
        skills_revision=APPROVED_SKILLS_COMMIT,
        skills_root="/workspace/skills",
        agent_name="observer",
        agent_revision="sha256:" + "a" * 64,
    )
    v2 = AgentScopeV2(
        **base.model_dump(exclude={"schema_version"}),
        instance_id="instance",
        workflow_id="workflow",
        capabilities=("gkb.write",),
    )
    path = tmp_path / "scope.json"
    path.write_bytes(v2.to_json_bytes())
    settings = Settings.from_scope_file(path)
    assert settings.scope.instance_id == "instance"
    assert settings.scope.workflow_id == "workflow"
    assert settings.scope.capabilities == ("gkb.write",)
    monkeypatch.setenv("GEONEMO_INSTANCE_ID", "untrusted-instance")
    monkeypatch.setenv("GEONEMO_WORKFLOW_ID", "untrusted-workflow")
    monkeypatch.setenv("GEONEMO_CAPABILITIES", '["gkb.write"]')
    path.write_bytes(base.to_json_bytes())
    settings = Settings.from_scope_file(path)
    assert settings.scope.instance_id is None
    assert settings.scope.workflow_id is None
    assert settings.scope.capabilities == ()
