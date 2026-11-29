# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service admits its own tools, and those of the use cases it is configured with.

It names no use case's tools (design section 2.4): each use case adds them in a
tool-requirements.yaml in its folder. The maritime use case's file is tested with that part.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest
import yaml

from geonemo.core.config import Settings
from geonemo.reference.orchestration.agent_service.admission import AgentAdmissionError
from geonemo.reference.orchestration.agent_service.scope import requires_collections
from geonemo.reference.orchestration.agent_service.tool_requirements import (
    AGENT_SERVICE,
    FILE_NAME,
    ToolRequirementsError,
    configured,
    for_runtime,
    load_tool_requirements,
)
from test_agent_hosting import IMAGE_PREFIX, IMAGE_REF, _archive, _config, admit_agent_root

SCHEMA = (
    Path(__file__).resolve().parents[4]
    / "contracts/schemas/tool-requirements/tool-requirements-v1.schema.json"
)
USE_CASE = {
    "schema": "geonemo.tool-requirements/v1",
    "tools": ["harbor_count", "harbor_publish", "harbor_view"],
    "collection_tools": ["harbor_count"],
    "vision_tools": ["harbor_view"],
    "retired_tools": ["harbor_count"],
    "route_grants": [
        {"tools": ["harbor_view"], "routes_of": "media_inspect"},
        {"tools": ["harbor_count", "harbor_view"], "routes_of": "catalog_record"},
    ],
    "requirements": [
        {"tools": ["harbor_count"], "skill": "harbor-counting"},
        {"tools": ["harbor_publish"], "tool": "gkb_publish"},
        {
            "tools": ["harbor_view"],
            "any_skill": ["harbor-optical", "harbor-radar"],
            "message": "harbor_view requires a harbor sensor skill",
        },
    ],
}


def _root(tmp_path: Path, document: object = USE_CASE, name: str = "harbor") -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")
    return root


def _definition(tools: list[str], skills: list[str]) -> bytes:
    config = _config()
    config["mcp"]["servers"]["geonemo"]["allowed_tools"] += tools
    config["skills"]["paths"] += [f"./workspace/skills/{name}" for name in skills]
    extra = {
        f"workspace/skills/{name}/SKILL.md": (
            f"---\nname: {name}\ndescription: A packaged skill.\n---\n"
        ).encode()
        for name in skills
    }
    return _archive(config=config, extra=extra)


def _admit(archive: bytes, requirements=AGENT_SERVICE):
    return admit_agent_root(
        archive, image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,), requirements=requirements
    )


def test_without_a_use_case_the_service_admits_its_own_roles_and_no_other_tools():
    assert load_tool_requirements(()) == AGENT_SERVICE
    assert configured(Settings(_env_file=None)) == AGENT_SERVICE
    # The domain-neutral roles: retrieval, reports and durable tasks.
    _admit(_definition(["retrieval_search", "agent_task_get", "agent_task_commit"], []))
    _admit(
        _definition(["gkb_search", "render_report", "gkb_publish"], ["geonemo-report-generation"])
    )
    with pytest.raises(AgentAdmissionError) as refused:
        _admit(_definition(["render_report"], []))
    assert str(refused.value) == "render_report requires the geonemo-report-generation skill"
    with pytest.raises(AgentAdmissionError) as refused:
        _admit(_definition(["sentinel_2_vessel_detection_start"], []))
    assert str(refused.value) == (
        "unsupported geonemo tools: ['sentinel_2_vessel_detection_start']"
    )
    assert requires_collections(["catalog_search"])
    assert not requires_collections(["sentinel_2_vessel_detection_start"])


def test_a_configured_use_case_adds_its_tools_and_requirements(tmp_path):
    requirements = load_tool_requirements((_root(tmp_path),))
    assert requirements.tools == AGENT_SERVICE.tools | set(USE_CASE["tools"])
    assert requirements.requires_collections(["harbor_count"])
    _admit(
        _definition(
            ["harbor_count", "harbor_publish", "gkb_publish", "harbor_view"],
            ["harbor-counting", "harbor-radar"],
        ),
        requirements,
    )
    for tools, skills, message in [
        (["harbor_count"], [], "harbor_count requires the harbor-counting skill"),
        (["harbor_publish"], [], "harbor_publish requires the gkb_publish authority"),
        (["harbor_view"], [], "harbor_view requires a harbor sensor skill"),
        # The use case's requirements are checked before the service's own.
        (["harbor_count", "render_report"], [], "harbor_count requires the harbor-counting skill"),
    ]:
        with pytest.raises(AgentAdmissionError) as refused:
            _admit(_definition(tools, skills), requirements)
        assert str(refused.value) == message
    assert requirements.skill_paths()["harbor_count"] == "./workspace/skills/harbor-counting"
    assert requirements.uses_vision(["catalog_search", "harbor_view"])
    assert not requirements.uses_vision(["harbor_count"])
    assert requirements.retired(["harbor_count", "harbor_view"]) == ["harbor_count"]
    # The use case's tools may call the routes of the service's own tools they name.
    assert requirements.route_tools({"media_inspect"}) == {"media_inspect", "harbor_view"}
    assert requirements.route_tools({"catalog_record", "catalog_overlap"}) == {
        "catalog_record",
        "catalog_overlap",
        "harbor_count",
        "harbor_view",
    }
    assert requirements.route_tools({"gkb_read"}) == {"gkb_read"}
    assert requirements.skill_paths()["harbor_view"] is None
    radar = "./workspace/skills/harbor-radar"
    assert requirements.editor_tools({radar})["harbor_view"] == radar
    assert "harbor_view" not in requirements.editor_tools(set())
    assert "harbor_count" not in requirements.editor_tools({radar})


def test_without_a_use_case_no_tool_uses_vision_retires_or_calls_more_routes():
    tools = sorted(AGENT_SERVICE.tools)
    assert not AGENT_SERVICE.uses_vision(tools)
    assert AGENT_SERVICE.retired(tools) == []
    assert AGENT_SERVICE.route_tools({"media_inspect"}) == {"media_inspect"}


def test_the_api_uses_the_attached_or_configured_use_cases(tmp_path):
    root = _root(tmp_path)
    settings = Settings(_env_file=None, agent_use_case_roots=[root])
    assert for_runtime(SimpleNamespace(settings=settings)) == load_tool_requirements((root,))
    attached = SimpleNamespace(settings=settings, agent_tool_requirements=AGENT_SERVICE)
    assert for_runtime(attached) is AGENT_SERVICE
    assert for_runtime(SimpleNamespace()) == AGENT_SERVICE


def test_the_configuration_file_names_the_use_case_roots(tmp_path, monkeypatch):
    config = tmp_path / "services.yaml"
    config.write_text("agents:\n  use_case_roots:\n    - /app/orchestration/harbor\n")
    monkeypatch.setenv("GEONEMO_SERVICES_CONFIG", str(config))
    assert Settings(_env_file=None).agent_use_case_roots == [Path("/app/orchestration/harbor")]


@pytest.mark.parametrize(
    ("document", "problem"),
    [
        ({**USE_CASE, "schema": "geonemo.tool-requirements/v2"}, "is invalid"),
        ({**USE_CASE, "tools": ["harbor_count", "harbor_count"]}, "must not repeat"),
        ({**USE_CASE, "collection_tools": ["other_tool"]}, "does not add"),
        ({**USE_CASE, "tools": [*USE_CASE["tools"], "gkb_publish"]}, "adds admitted tools"),
        (
            {**USE_CASE, "requirements": [{"tools": ["harbor_count"], "tool": "missing"}]},
            "not admitted",
        ),
        (
            {**USE_CASE, "requirements": [{"tools": ["harbor_count"]}]},
            "exactly one of skill, any_skill or tool",
        ),
        ({**USE_CASE, "grants": []}, "is invalid"),
        ({**USE_CASE, "vision_tools": ["other_tool"]}, "does not add"),
        ({**USE_CASE, "retired_tools": ["other_tool"]}, "does not add"),
        (
            {**USE_CASE, "route_grants": [{"tools": ["other_tool"], "routes_of": "gkb_read"}]},
            "does not add",
        ),
        (
            {**USE_CASE, "route_grants": [{"tools": ["harbor_view"], "routes_of": "harbor_count"}]},
            "not the agent service's own",
        ),
        ({**USE_CASE, "route_grants": [{"tools": ["harbor_view"]}]}, "is invalid"),
        ("not a mapping", "is invalid"),
    ],
)
def test_an_invalid_use_case_file_is_refused(tmp_path, document, problem):
    with pytest.raises(ToolRequirementsError, match=problem):
        load_tool_requirements((_root(tmp_path, document),))


@pytest.mark.parametrize(
    "document",
    [
        {**USE_CASE, "schema": "geonemo.tool-requirements/v2"},
        {**USE_CASE, "tools": ["harbor_count", "harbor_count"]},
        {**USE_CASE, "tools": []},
        {**USE_CASE, "requirements": [{"tools": ["harbor_count"]}]},
        {**USE_CASE, "requirements": [{"tools": ["harbor_count"], "skill": "a", "tool": "b"}]},
        {**USE_CASE, "route_grants": [{"tools": ["harbor_view"]}]},
        {**USE_CASE, "grants": []},
        {**USE_CASE, "vision_tools": ["Harbor-View"]},
        "not a mapping",
    ],
)
def test_the_schema_refuses_what_the_loader_refuses_within_a_file(tmp_path, document):
    # The contract: CI checks each file with the schema, so a file that passes
    # cannot stop agent hosting for a reason the file alone shows.
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    assert validator.is_valid(USE_CASE)
    assert not validator.is_valid(document)
    with pytest.raises(ToolRequirementsError):
        load_tool_requirements((_root(tmp_path, document),))


def test_a_configured_root_without_its_file_is_refused(tmp_path):
    with pytest.raises(ToolRequirementsError, match="no readable"):
        load_tool_requirements((tmp_path / "missing",))
    first = _root(tmp_path)
    second = _root(tmp_path, name="again")
    with pytest.raises(ToolRequirementsError, match="adds admitted tools"):
        load_tool_requirements((first, second))


def test_the_retrieval_tools_are_knowledges_workload_tools():
    """The agent service names the retrieval tools itself, since it does not import knowledge."""
    from geonemo.knowledge.embedding_retrieval.workload import TOOLS
    from geonemo.reference.orchestration.agent_service.tool_requirements import RETRIEVAL_TOOLS

    assert RETRIEVAL_TOOLS == TOOLS
