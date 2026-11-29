# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime use case's tool requirements, as the agent service admits them.

The agent service names no maritime tool or skill (design section 2.4). A deployment
configures this folder as a use-case root (``agents.use_case_roots``), and the service
loads its ``tool-requirements.yaml``. These tests load it the same way and check that the
maritime roles are admitted, and refused, as they were when the rules were in the service.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from geonemo.core.config import Settings
from geonemo.reference.orchestration.agent_service.admission import (
    AgentAdmissionError,
    supported_tool_skills,
)
from geonemo.reference.orchestration.agent_service.api.agent_definitions import (
    _editor_options,
    launch_requirements,
)
from geonemo.reference.orchestration.agent_service.store import MemoryAgentStore
from geonemo.reference.orchestration.agent_service.tool_requirements import (
    AGENT_SERVICE,
    load_tool_requirements,
)
from test_agent_hosting import IMAGE_PREFIX, IMAGE_REF, _archive, _config, admit_agent_root

ROOT = Path(__file__).resolve().parents[1]
MARITIME = load_tool_requirements((ROOT,))


def _skill(name: str, description: str = "Current vessel workflow.") -> dict[str, bytes]:
    return {
        f"workspace/skills/{name}/SKILL.md": (
            f"---\nname: {name}\ndescription: {description}\n---\n"
        ).encode()
    }


def _runtime(store: MemoryAgentStore) -> SimpleNamespace:
    settings = Settings(
        _env_file=None, agent_allowed_image_prefixes=[IMAGE_PREFIX], agent_use_case_roots=[ROOT]
    )
    return SimpleNamespace(settings=settings, agent_store=store)


def _roles():
    catalog = yaml.safe_load((ROOT / "agents/catalog.yaml").read_text(encoding="utf-8"))
    for entry in catalog["agents"]:
        spec = ROOT / "agents" / f"{entry['name']}-spec" / "agent.yaml"
        definition = yaml.safe_load(spec.read_text(encoding="utf-8"))
        tools = definition["mcp"]["servers"]["geonemo"]["allowed_tools"]
        skills = [
            path.removeprefix("./workspace/skills/") for path in definition["skills"]["paths"]
        ]
        yield entry["name"], tools, skills


@pytest.mark.parametrize(("role", "tools", "skills"), list(_roles()))
def test_every_maritime_role_meets_its_tool_requirements(role, tools, skills):
    assert MARITIME.unsupported(tools) == [], role
    assert MARITIME.refusal(tools, skills) is None, role
    # Without this use case, the agent service refuses exactly the roles that use its tools.
    assert AGENT_SERVICE.unsupported(tools) == sorted(
        set(tools) & (MARITIME.tools - AGENT_SERVICE.tools)
    ), role


def test_the_use_case_adds_its_tools_to_the_agent_service_own():
    assert AGENT_SERVICE.tools < MARITIME.tools
    assert AGENT_SERVICE.collection_tools < MARITIME.collection_tools
    assert MARITIME.requires_collections(["sentinel_2_vessel_detection_start"])
    assert not AGENT_SERVICE.requires_collections(["sentinel_2_vessel_detection_start"])
    # The use case's requirements come first, the agent service's own last.
    assert MARITIME.requirements[-1] == AGENT_SERVICE.requirements[-1]


@pytest.mark.parametrize("sensor", ["1", "2"])
def test_admits_current_vessel_tools_with_pinned_role_skills(sensor):
    config = _config()
    skills = [f"geonemo-sentinel-{sensor}-vessel-detection", "geonemo-ship-knowledge"]
    config["skills"]["paths"] += [f"./workspace/skills/{name}" for name in skills]
    config["mcp"]["servers"]["geonemo"]["allowed_tools"] += [
        f"sentinel_{sensor}_vessel_detection_start",
        "vessel_detection_get_status",
        "vessel_detection_get_result",
        "vessel_detection_render_report",
        "vessel_detection_cancel",
        "ship_finding_publish",
        "gkb_publish",
    ]
    extra = {path: payload for name in skills for path, payload in _skill(name).items()}
    archive = _archive(config=config, extra=extra)
    admitted = admit_agent_root(
        archive, image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,), requirements=MARITIME
    )
    assert "ship_finding_publish" in admitted.allowed_tools
    assert "vessel_detection_render_report" in admitted.allowed_tools
    assert f"./workspace/skills/geonemo-sentinel-{sensor}-vessel-detection" in admitted.skill_paths
    with pytest.raises(AgentAdmissionError, match="unsupported geonemo tools"):
        admit_agent_root(archive, image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,))


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        (
            "sensor",
            "sentinel_2_vessel_detection_start requires the "
            "geonemo-sentinel-2-vessel-detection skill",
        ),
        ("knowledge", "ship_finding_publish requires the geonemo-ship-knowledge skill"),
        ("grant", "ship_finding_publish requires the gkb_publish authority"),
    ],
)
def test_rejects_vessel_tools_without_required_skill_or_publication_grant(missing, message):
    config = _config()
    skills = ["geonemo-sentinel-2-vessel-detection", "geonemo-ship-knowledge"]
    if missing == "sensor":
        skills.remove("geonemo-sentinel-2-vessel-detection")
    if missing == "knowledge":
        skills.remove("geonemo-ship-knowledge")
    config["skills"]["paths"] += [f"./workspace/skills/{name}" for name in skills]
    tools = ["sentinel_2_vessel_detection_start", "ship_finding_publish"]
    if missing != "grant":
        tools.append("gkb_publish")
    config["mcp"]["servers"]["geonemo"]["allowed_tools"] += tools
    extra = {path: payload for name in skills for path, payload in _skill(name).items()}
    with pytest.raises(AgentAdmissionError) as refused:
        admit_agent_root(
            _archive(config=config, extra=extra),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
            requirements=MARITIME,
        )
    assert str(refused.value) == message


def test_ship_tools_require_the_ship_analysis_skill():
    config = _config()
    config["mcp"]["servers"]["geonemo"]["allowed_tools"].append("stage_raster")
    with pytest.raises(AgentAdmissionError) as refused:
        admit_agent_root(
            _archive(config=config),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
            requirements=MARITIME,
        )
    assert str(refused.value) == "ship tools require the geonemo-ship-analysis skill"


def test_editor_requirements_expose_current_sensor_and_knowledge_skills():
    requirements = supported_tool_skills(MARITIME)
    assert (
        requirements["sentinel_2_vessel_detection_start"]
        == "./workspace/skills/geonemo-sentinel-2-vessel-detection"
    )
    assert requirements["ship_finding_publish"] == "./workspace/skills/geonemo-ship-knowledge"
    assert requirements["ship_analyze"] == "./workspace/skills/geonemo-ship-analysis"
    assert requirements["render_report"] == "./workspace/skills/geonemo-report-generation"
    assert "ship_analyze" not in supported_tool_skills()


def test_report_permission_requires_an_activated_detector_skill():
    config = _config()
    config["mcp"]["servers"]["geonemo"]["allowed_tools"].append("vessel_detection_render_report")
    # Packaging the skill alone does not activate it or grant report authority.
    with pytest.raises(AgentAdmissionError, match="requires a vessel detection skill"):
        admit_agent_root(
            _archive(
                config=config,
                extra=_skill("geonemo-sentinel-1-vessel-detection", "SAR detection."),
            ),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
            requirements=MARITIME,
        )


@pytest.mark.parametrize("sensor", [None, "1", "2"])
def test_report_editor_permission_tracks_the_packaged_sensor_role(sensor):
    store = MemoryAgentStore()
    extra = (
        _skill(f"geonemo-sentinel-{sensor}-vessel-detection", "Sensor detection.") if sensor else {}
    )
    imported = store.create_import(
        admit_agent_root(
            _archive(extra=extra), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)
        ),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    release = store.commit_import(imported.id)

    options = _editor_options(_runtime(store), release.agent_id)
    assert ("vessel_detection_render_report" in options.tools) == bool(sensor)
    if sensor:
        assert options.tool_skill_requirements["vessel_detection_render_report"] == (
            f"./workspace/skills/geonemo-sentinel-{sensor}-vessel-detection"
        )


def test_editor_and_launch_options_add_the_use_case_tools():
    store = MemoryAgentStore()
    extra = {
        **_skill("geonemo-sentinel-1-vessel-detection"),
        **_skill("geonemo-sentinel-2-vessel-detection"),
    }
    imported = store.create_import(
        admit_agent_root(
            _archive(extra=extra), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)
        ),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    release = store.commit_import(imported.id)
    runtime = _runtime(store)

    options = _editor_options(runtime, release.agent_id)
    discovery = "./workspace/skills/geonemo-imagery-discovery"
    assert options.tool_skill_requirements == {
        "collection_work_get": discovery,
        "regional_discover": discovery,
        "sentinel_1_vessel_detection_start": (
            "./workspace/skills/geonemo-sentinel-1-vessel-detection"
        ),
        "sentinel_2_vessel_detection_start": (
            "./workspace/skills/geonemo-sentinel-2-vessel-detection"
        ),
    }
    # With both detector skills packaged, the report tool is offered without one requirement.
    assert "vessel_detection_render_report" in options.tools
    assert "ship_analyze" not in options.tools  # Its skill is not packaged.
    # So no offered tool needs a model with image input.
    assert launch_requirements(release.agent_id, runtime).image_input_required_tools == []
    required = launch_requirements(release.agent_id, runtime).collection_required_tools
    assert {"regional_discover", "sentinel_2_vessel_detection_start"} <= set(required)
    assert "vessel_detection_get_status" not in required

    without = _editor_options(
        SimpleNamespace(settings=Settings(_env_file=None), agent_store=store), release.agent_id
    )
    assert not {"collection_work_get", "vessel_detection_render_report"} & set(without.tools)


NATIVE = ROOT.parent / "nemo/src/geonemo_agents/native.py"


def _native_constants() -> dict[str, object]:
    """The NeMo runtime's tool constants, read without importing its separate package."""
    import ast

    def literal(node):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "frozenset":
            return frozenset(ast.literal_eval(node.args[0]))
        if isinstance(node, ast.BinOp):  # RETRIEVAL_TOOLS | frozenset({...})
            return literal(node.right)
        return ast.literal_eval(node)

    tree = ast.parse(NATIVE.read_text(encoding="utf-8"))
    return {
        target.id: literal(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        and target.id
        in {
            "SUPPORTED_TOOLS",
            "VESSEL_TOOL_SKILLS",
            "VESSEL_REPORT_SKILLS",
            "COLLECTION_TOOLS",
            "SHIP_TOOLS",
        }
    }


@pytest.mark.skipif(not NATIVE.is_file(), reason="the NeMo runtime is not here")
def test_the_nemo_runtime_checks_the_same_requirements():
    # The NeMo runtime's bridge implements these tools and keeps its own copy of their
    # rules (decision P193): changing its src/ changes every release archive (P115).
    native = _native_constants()
    own = MARITIME.tools - AGENT_SERVICE.tools
    assert own <= native["SUPPORTED_TOOLS"]
    assert native["COLLECTION_TOOLS"] & own == MARITIME.collection_tools - AGENT_SERVICE.tools
    skills = {
        tool: requirement.skill
        for requirement in MARITIME.requirements
        if requirement.skill is not None
        for tool in requirement.tools
        if tool in own
    }
    ship = {tool for tool, skill in skills.items() if skill == "geonemo-ship-analysis"}
    assert native["SHIP_TOOLS"] == ship
    report = next(r for r in MARITIME.requirements if r.any_skill)
    assert report.tools == ("vessel_detection_render_report",)
    assert native["VESSEL_REPORT_SKILLS"] == set(report.any_skill)
    named = {tool: skill for tool, skill in native["VESSEL_TOOL_SKILLS"].items() if skill}
    # The runtime does not check the retired tools' skills (P115).
    expected = {
        tool: skill
        for tool, skill in skills.items()
        if tool not in ship and tool not in MARITIME.retired_tools
    }
    assert {t: s for t, s in named.items() if t not in MARITIME.retired_tools} == expected


def test_launch_requirements_name_the_offered_vision_tools():
    """The console reads which tools need a model with image input."""
    store = MemoryAgentStore()
    imported = store.create_import(
        admit_agent_root(
            _archive(extra=_skill("geonemo-ship-analysis")),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        ),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    release = store.commit_import(imported.id)
    runtime = _runtime(store)
    assert "ship_analyze" in _editor_options(runtime, release.agent_id).tools
    requirements = launch_requirements(release.agent_id, runtime)
    assert requirements.image_input_required_tools == ["ship_analyze"]
    assert "stage_raster" in requirements.collection_required_tools
