# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("skill_contracts", ROOT / "tests/skill_contracts.py")
assert SPEC is not None and SPEC.loader is not None
contracts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contracts)


def tools():
    return contracts.load_tool_catalog(ROOT / "contracts/geonemo-services-tools.json")


def document(skill: str = "geonemo-imagery-discovery"):
    return json.loads((ROOT / "skills" / skill / "evals/scenarios.json").read_text(encoding="utf-8"))


def test_all_skill_contracts_and_mutants_pass_the_repository_runner(tmp_path: Path) -> None:
    report = contracts.run_contracts(ROOT / "skills", ROOT / "contracts/geonemo-services-tools.json")
    assert report["status"] == "passed"
    assert {item["skill"] for item in report["skills"]} == contracts.EXPECTED_SKILLS
    assert all(item["status"] == "passed" for item in report["skills"])
    contracts.write_reports(report, tmp_path)
    assert json.loads((tmp_path / "report.json").read_text())["schema_version"] == "skill-contract-report/v1"
    assert (tmp_path / "report.md").is_file()
    assert (tmp_path / "junit.xml").is_file()


def test_schema_rejects_duplicate_ids_unknown_fields_and_missing_categories() -> None:
    value = document()
    value["cases"][1]["id"] = value["cases"][0]["id"]
    with pytest.raises(contracts.ContractError, match="duplicate case id"):
        contracts.validate_document(value, value["skill_name"], tools())

    value = document()
    value["unexpected"] = True
    with pytest.raises(contracts.ContractError, match="fields must be exactly"):
        contracts.validate_document(value, value["skill_name"], tools())

    value = document()
    value["cases"] = [case for case in value["cases"] if case["category"] != "failure"]
    with pytest.raises(contracts.ContractError, match="required categories"):
        contracts.validate_document(value, value["skill_name"], tools())


def test_schema_rejects_invalid_tool_arguments_and_rule_kinds() -> None:
    value = document()
    call = next(call for call in value["cases"][0]["reference_trace"]["calls"] if call["tool"] == "catalog_search")
    call["arguments"]["url"] = "https://example.invalid"
    with pytest.raises(contracts.ContractError, match="unexpected fields"):
        contracts.validate_document(value, value["skill_name"], tools())

    value = document()
    value["cases"][0]["rules"][0]["kind"] = "llm_judge"
    with pytest.raises(contracts.ContractError, match="unrecognized rule kind"):
        contracts.validate_document(value, value["skill_name"], tools())

    value = document()
    value["cases"][0]["rules"][0]["unexpected"] = True
    with pytest.raises(contracts.ContractError, match="fields must be exactly"):
        contracts.validate_document(value, value["skill_name"], tools())


def test_mutant_must_violate_its_declared_stable_rule() -> None:
    value = document()
    case = value["cases"][0]
    case["mutants"][0]["trace"] = copy.deepcopy(case["reference_trace"])
    with pytest.raises(contracts.ContractError, match="expected rule was not violated"):
        contracts.validate_document(value, value["skill_name"], tools())


def test_installed_inventory_rejects_a_missing_skill(tmp_path: Path) -> None:
    for source in (ROOT / "skills").glob("geonemo-*"):
        if source.name != "geonemo-report-generation":
            (tmp_path / source.name).symlink_to(source, target_is_directory=True)
    report = contracts.run_contracts(
        tmp_path, ROOT / "contracts/geonemo-services-tools.json"
    )
    missing = next(
        item for item in report["skills"]
        if item["skill"] == "geonemo-report-generation"
    )
    assert missing["status"] == "contract_failure"
    assert missing["error"] == "expected installed skill is missing"


def test_script_failures_distinguish_contract_and_infrastructure() -> None:
    assert contracts._script_failure_status("assertion failed") == "contract_failure"
    assert (
        contracts._script_failure_status("failed to download dependency")
        == "infrastructure_error"
    )


def test_managed_host_overlay_preserves_direct_detection_contract() -> None:
    catalog = json.loads((ROOT / "contracts/geonemo-services-tools.json").read_text())
    direct = next(item["input_schema"] for item in catalog["tools"] if item["name"] == "sentinel_1_vessel_detection_start")
    assert direct["required"] == ["collection", "record_id", "idempotency_key"]
    assert "work_id" not in direct["properties"]
    schema = tools()["sentinel_1_vessel_detection_start"]
    contracts.validate_json_value({"collection": "scenes", "record_id": "scene", "work_id": "assigned"}, schema, "managed")
    contracts.validate_json_value({"collection": "scenes", "record_id": "scene", "idempotency_key": "interactive"}, schema, "interactive")
    with pytest.raises(contracts.ContractError, match="no anyOf branch"):
        contracts.validate_json_value({"collection": "scenes", "record_id": "scene"}, schema, "missing-work-or-key")


def test_host_overlay_rejects_unknown_or_duplicate_tool_identity(tmp_path: Path) -> None:
    catalog = json.loads((ROOT / "contracts/geonemo-services-tools.json").read_text())
    catalog["host_tool_overrides"][0]["name"] = "private_reset"
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(catalog))
    with pytest.raises(contracts.ContractError, match="one deployed tool"):
        contracts.load_tool_catalog(path)
