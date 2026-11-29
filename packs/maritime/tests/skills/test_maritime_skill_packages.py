# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime pack's skills pass the toolkit's skill package checks.

The checks live with the toolkit's skills (skills/tests/) and take the skills directory
and its expected inventory as arguments; this module applies them to the pack's skills.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

PACK = Path(__file__).resolve().parents[2]
SKILLS = PACK / "skills"
TOOLKIT_SKILLS = PACK.parents[1] / "skills"
TOOL_CATALOG = TOOLKIT_SKILLS / "contracts/geonemo-services-tools.json"

EXPECTED_SCRIPTS = {
    "geonemo-sentinel-1-vessel-detection": {"render_vessel_report.py", "vessel_report_common.py"},
    "geonemo-sentinel-2-vessel-detection": {"render_vessel_report.py", "vessel_report_common.py"},
    "geonemo-ship-knowledge": {
        "build_regional_ship_report.py",
        "build_ship_observation.py",
        "build_ship_report.py",
        "validate_ship_artifact.py",
    },
}
EXPECTED_LOCKS = {
    "geonemo-sentinel-1-vessel-detection": {"render_vessel_report.py.lock"},
    "geonemo-sentinel-2-vessel-detection": {"render_vessel_report.py.lock"},
    "geonemo-ship-knowledge": set(),
}
SENSOR_SKILLS = ("geonemo-sentinel-1-vessel-detection", "geonemo-sentinel-2-vessel-detection")


def _toolkit(name: str):
    spec = importlib.util.spec_from_file_location(
        f"geonemo_toolkit_{name}", TOOLKIT_SKILLS / "tests" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


layout = _toolkit("test_package_layout")
examples = _toolkit("test_examples")
boundary = _toolkit("test_skill_runtime_boundary")
contracts = _toolkit("skill_contracts")


def test_pack_contains_exactly_the_reviewed_skills() -> None:
    layout.test_repository_contains_exactly_the_reviewed_skills(SKILLS, EXPECTED_SCRIPTS)


def test_skill_packages_have_instruction_first_layout() -> None:
    layout.test_skill_packages_have_instruction_first_layout(SKILLS)


def test_skill_test_documents_reference_only_packaged_scripts() -> None:
    layout.test_skill_test_documents_are_bounded_and_reference_only_packaged_scripts(
        SKILLS, EXPECTED_SCRIPTS
    )


def test_only_reviewed_one_shot_scripts_are_present() -> None:
    layout.test_only_reviewed_one_shot_scripts_are_present(SKILLS, EXPECTED_SCRIPTS, EXPECTED_LOCKS)


def test_pep723_scripts_have_adjacent_locks_and_no_orphan_locks() -> None:
    layout.test_pep723_scripts_have_adjacent_locks_and_no_orphan_locks(SKILLS)


def test_scripts_do_not_import_other_skills_or_repository_runtime() -> None:
    layout.test_scripts_do_not_import_other_skills_or_repository_runtime(SKILLS)


def test_every_skill_has_a_complete_example_page() -> None:
    examples.test_every_skill_has_one_published_example_page(SKILLS, set(EXPECTED_SCRIPTS))
    examples.test_example_pages_are_linked_and_structurally_complete(SKILLS, set(EXPECTED_SCRIPTS))
    examples.test_all_documented_json_inputs_and_outputs_are_machine_parseable(
        SKILLS, set(EXPECTED_SCRIPTS)
    )


def test_skill_packages_keep_the_runtime_boundary() -> None:
    boundary.test_skill_packages_contain_no_runtime_endpoints_or_credentials(SKILLS)
    boundary.test_skill_python_contains_no_network_or_server_implementation(SKILLS)
    boundary.test_all_executable_script_sources_contain_no_network_commands(SKILLS)


def test_all_skill_contracts_and_mutants_pass_the_repository_runner(tmp_path: Path) -> None:
    report = contracts.run_contracts(SKILLS, TOOL_CATALOG, set(EXPECTED_SCRIPTS))
    assert report["status"] == "passed", report
    assert {item["skill"] for item in report["skills"]} == set(EXPECTED_SCRIPTS)


def test_sensor_skills_cover_sensor_mismatch_and_unavailable_capability() -> None:
    for skill in SENSOR_SKILLS:
        document = json.loads((SKILLS / skill / "evals/scenarios.json").read_text())
        joined = " ".join(case["id"] for case in document["cases"]).lower()
        assert "sensor-mismatch" in joined and "capability-unavailable" in joined, skill


def test_scoring_catches_unsafe_fallback_incomplete_pagination_and_modified_identity() -> None:
    s2 = json.loads(
        (SKILLS / "geonemo-sentinel-2-vessel-detection/evals/scenarios.json").read_text(
            encoding="utf-8"
        )
    )
    success = s2["cases"][0]
    partial = copy.deepcopy(success["reference_trace"])
    result_call = next(
        call for call in partial["calls"] if call["tool"] == "vessel_detection_get_result"
    )
    result_call["response"]["next_cursor"] = "more"
    assert "s2-terminal-page" in {
        item.rule_id for item in contracts.score(success["rules"], partial)
    }

    wrong_source = copy.deepcopy(success["reference_trace"])
    start = next(
        call
        for call in wrong_source["calls"]
        if call["tool"] == "sentinel_2_vessel_detection_start"
    )
    start["arguments"]["record_id"] = "S2A-OTHER"
    assert "s2-start" in {item.rule_id for item in contracts.score(success["rules"], wrong_source)}

    mismatch = next(case for case in s2["cases"] if case["id"] == "sentinel-2-sensor-mismatch")
    unsafe = copy.deepcopy(mismatch["mutants"][0]["trace"])
    assert "s2-no-auto-route" in {
        item.rule_id for item in contracts.score(mismatch["rules"], unsafe)
    }
