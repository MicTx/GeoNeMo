# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent templates' skills pass the toolkit's skill package checks.

The checks live with the toolkit's skills (skills/tests/) and take the skills directory
and its expected inventory as arguments; this module applies them to the templates' skills.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

PART = Path(__file__).resolve().parents[2]
SKILLS = PART / "skills"
TOOLKIT_SKILLS = PART.parents[2] / "skills"
TOOL_CATALOG = TOOLKIT_SKILLS / "contracts/geonemo-services-tools.json"

EXPECTED_SCRIPTS: dict[str, set[str]] = {"geonemo-agent-execution": set()}
EXPECTED_LOCKS: dict[str, set[str]] = {"geonemo-agent-execution": set()}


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


def test_part_contains_exactly_the_reviewed_skills() -> None:
    layout.test_repository_contains_exactly_the_reviewed_skills(SKILLS, EXPECTED_SCRIPTS)


def test_skill_packages_have_instruction_first_layout() -> None:
    layout.test_skill_packages_have_instruction_first_layout(SKILLS)


def test_skill_test_documents_reference_only_packaged_scripts() -> None:
    layout.test_skill_test_documents_are_bounded_and_reference_only_packaged_scripts(
        SKILLS, EXPECTED_SCRIPTS
    )


def test_only_reviewed_one_shot_scripts_are_present() -> None:
    layout.test_only_reviewed_one_shot_scripts_are_present(SKILLS, EXPECTED_SCRIPTS, EXPECTED_LOCKS)


def test_skills_have_no_example_pages() -> None:
    examples.test_every_skill_has_one_published_example_page(SKILLS, set())


def test_skill_packages_keep_the_runtime_boundary() -> None:
    boundary.test_skill_packages_contain_no_runtime_endpoints_or_credentials(SKILLS)
    boundary.test_skill_python_contains_no_network_or_server_implementation(SKILLS)
    boundary.test_all_executable_script_sources_contain_no_network_commands(SKILLS)


def test_all_skill_contracts_and_mutants_pass_the_repository_runner() -> None:
    report = contracts.run_contracts(SKILLS, TOOL_CATALOG, set(EXPECTED_SCRIPTS))
    assert report["status"] == "passed", report
    assert {item["skill"] for item in report["skills"]} == set(EXPECTED_SCRIPTS)
