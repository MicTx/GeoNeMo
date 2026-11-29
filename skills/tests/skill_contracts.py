# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and score deterministic GeoNeMo skill contracts."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, NamedTuple

SCHEMA_VERSION = "skill-test/v1"
REPORT_VERSION = "skill-contract-report/v1"
CATEGORIES = {"success", "failure", "non_activation"}
# The toolkit's skills. Optional parts check their own with --expected-skill.
EXPECTED_SKILLS = {
    "geonemo-api-credentials",
    "geonemo-mcp-credentials",
    "geonemo-change-analysis",
    "geonemo-gkb-publish",
    "geonemo-gkb-research",
    "geonemo-imagery-discovery",
    "geonemo-report-generation",
}
RULE_KINDS = {
    "call_count", "forbidden_call", "forbidden_claim", "ordered_calls",
    "outcome", "required_call", "required_fact", "response_field",
}
RULE_FIELDS = {
    "call_count": {"id", "kind", "tool", "count"},
    "forbidden_call": {"id", "kind", "tool"},
    "forbidden_claim": {"id", "kind", "claim"},
    "ordered_calls": {"id", "kind", "tools"},
    "outcome": {"id", "kind", "value"},
    "required_call": {"id", "kind", "tool", "arguments"},
    "required_fact": {"id", "kind", "fact"},
    "response_field": {"id", "kind", "tool", "field", "value"},
}


class ContractError(ValueError):
    """A repository-owned skill contract is invalid."""


class Finding(NamedTuple):
    rule_id: str
    message: str


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _object(value: Any, label: str, keys: set[str]) -> dict[str, Any]:
    _require(isinstance(value, dict), f"{label} must be an object")
    _require(set(value) == keys, f"{label} fields must be exactly {sorted(keys)}")
    return value


def load_tool_catalog(path: Path) -> dict[str, dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    keys = {"schema_version", "source", "tools", "synthetic_host_tools"}
    _object(document, "tool catalog", keys | ({"host_tool_overrides"} if "host_tool_overrides" in document else set()))
    _require(document["schema_version"] == "geonemo-services-tool-catalog/v1", "unsupported tool catalog")
    source = _object(document["source"], "tool catalog source", {"catalog_digest", "captured_at", "deployed_tool_names"})
    _require(isinstance(source["catalog_digest"], str) and source["catalog_digest"].startswith("sha256:"), "invalid catalog digest")
    _require(isinstance(document["tools"], list) and isinstance(document["synthetic_host_tools"], list), "tool catalog tools must be lists")
    tools: dict[str, dict[str, Any]] = {}
    deployed_names: list[str] = []
    for index, item in enumerate([*document["tools"], *document["synthetic_host_tools"]]):
        _object(item, f"tool[{index}]", {"name", "input_schema"})
        name = item["name"]
        _require(isinstance(name, str) and name and name not in tools, f"invalid or duplicate tool name: {name!r}")
        schema = item["input_schema"]
        _require(isinstance(schema, dict) and schema.get("type") == "object", f"{name}: input schema must be an object")
        _require(schema.get("additionalProperties") is False, f"{name}: additionalProperties must be false")
        tools[name] = schema
        if index < len(document["tools"]):
            deployed_names.append(name)
    _require(sorted(source["deployed_tool_names"]) == sorted(deployed_names), "deployed tool inventory does not match pinned schemas")
    overrides = document.get("host_tool_overrides", [])
    _require(isinstance(overrides, list), "host overrides must be a list")
    overridden: set[str] = set()
    for override in overrides:
        _object(override, "host tool override", {"name", "input_schema"})
        name, schema = override["name"], override["input_schema"]
        _require(name in deployed_names and name not in overridden, "host override must identify one deployed tool")
        _require(isinstance(schema, dict) and schema.get("type") == "object" and schema.get("additionalProperties") is False, "invalid host override schema")
        overridden.add(name)
        tools[name] = schema
    return tools


def _matches_type(value: Any, declared: str) -> bool:
    return {
        "null": value is None,
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
    }.get(declared, False)


def validate_json_value(value: Any, schema: dict[str, Any], label: str) -> None:
    declared = schema.get("type")
    declared_types = declared if isinstance(declared, list) else [declared]
    _require(any(isinstance(item, str) and _matches_type(value, item) for item in declared_types), f"{label}: invalid type")
    if "enum" in schema:
        _require(value in schema["enum"], f"{label}: value is not in enum")
    if isinstance(value, str) and "minLength" in schema:
        _require(len(value) >= schema["minLength"], f"{label}: string is too short")
    if isinstance(value, str) and "pattern" in schema:
        _require(re.search(schema["pattern"], value) is not None, f"{label}: string does not match pattern")
    if "anyOf" in schema:
        branches = schema["anyOf"]
        _require(isinstance(branches, list) and branches, f"{label}: invalid anyOf schema")
        failures = []
        for branch in branches:
            try:
                validate_json_value(value, {"type": declared, **branch}, label)
            except ContractError as exc:
                failures.append(exc)
            else:
                break
        else:
            raise ContractError(f"{label}: no anyOf branch matched")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        _require(required <= set(value), f"{label}: missing required fields {sorted(required - set(value))}")
        if schema.get("additionalProperties") is False:
            _require(set(value) <= set(properties), f"{label}: unexpected fields {sorted(set(value) - set(properties))}")
        for key, item in value.items():
            if key in properties:
                validate_json_value(item, properties[key], f"{label}.{key}")
    elif isinstance(value, list):
        if "minItems" in schema:
            _require(len(value) >= schema["minItems"], f"{label}: too few items")
        if "maxItems" in schema:
            _require(len(value) <= schema["maxItems"], f"{label}: too many items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                validate_json_value(item, item_schema, f"{label}[{index}]")


def validate_trace(trace: Any, tools: dict[str, dict[str, Any]], label: str) -> dict[str, Any]:
    trace = _object(trace, label, {"calls", "outcome", "facts", "claims"})
    _require(trace["outcome"] in {"success", "failed", "refused", "routed", "not_activated"}, f"{label}: invalid outcome")
    for field in ("facts", "claims"):
        _require(isinstance(trace[field], list) and all(isinstance(item, str) and item for item in trace[field]), f"{label}.{field} must be a string list")
    _require(isinstance(trace["calls"], list), f"{label}.calls must be a list")
    runtime = {
        "load_skill": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": False},
        "run_skill_script": {"type": "object", "properties": {"skill": {"type": "string"}, "script": {"type": "string"}, "subcommand": {"type": "string"}}, "required": ["skill", "script", "subcommand"], "additionalProperties": False},
    }
    for index, call in enumerate(trace["calls"]):
        call = _object(call, f"{label}.calls[{index}]", {"tool", "arguments", "response"})
        _require(call["tool"] in tools or call["tool"] in runtime, f"{label}: unknown tool {call['tool']}")
        validate_json_value(call["arguments"], (tools | runtime)[call["tool"]], f"{label}:{call['tool']}")
    return trace


def validate_document(document: Any, expected_skill: str, tools: dict[str, dict[str, Any]]) -> dict[str, Any]:
    document = _object(document, expected_skill, {"schema_version", "skill_name", "cases"})
    _require(document["schema_version"] == SCHEMA_VERSION, f"{expected_skill}: unsupported schema version")
    _require(document["skill_name"] == expected_skill, f"{expected_skill}: skill identity mismatch")
    _require(isinstance(document["cases"], list) and document["cases"], f"{expected_skill}: cases must be non-empty")
    ids: set[str] = set()
    categories: set[str] = set()
    for case_index, case in enumerate(document["cases"]):
        label = f"{expected_skill}.cases[{case_index}]"
        case = _object(case, label, {"id", "category", "prompt", "available_tools", "rules", "reference_trace", "mutants"})
        case_id = case["id"]
        _require(isinstance(case_id, str) and case_id and case_id not in ids, f"{label}: invalid or duplicate case id")
        ids.add(case_id)
        _require(case["category"] in CATEGORIES, f"{case_id}: invalid category")
        categories.add(case["category"])
        _require(isinstance(case["prompt"], str) and case["prompt"].strip(), f"{case_id}: prompt is empty")
        _require(isinstance(case["available_tools"], list) and len(set(case["available_tools"])) == len(case["available_tools"]), f"{case_id}: invalid available_tools")
        _require(set(case["available_tools"]) <= set(tools), f"{case_id}: unknown available tool")
        _require(isinstance(case["rules"], list) and case["rules"], f"{case_id}: rules must be non-empty")
        rule_ids: set[str] = set()
        for rule in case["rules"]:
            _require(isinstance(rule, dict) and isinstance(rule.get("id"), str), f"{case_id}: invalid rule")
            _require(rule.get("kind") in RULE_KINDS, f"{case_id}: unrecognized rule kind")
            _require(
                set(rule) == RULE_FIELDS[rule["kind"]],
                f"{case_id}.{rule['id']}: fields must be exactly "
                f"{sorted(RULE_FIELDS[rule['kind']])}",
            )
            _require(rule["id"] not in rule_ids, f"{case_id}: duplicate rule id {rule['id']}")
            rule_ids.add(rule["id"])
        reference = validate_trace(case["reference_trace"], tools, f"{case_id}.reference_trace")
        _require(not score(case["rules"], reference), f"{case_id}: reference trace does not pass")
        _require(isinstance(case["mutants"], list) and case["mutants"], f"{case_id}: at least one mutant is required")
        mutant_ids: set[str] = set()
        for mutant in case["mutants"]:
            mutant = _object(mutant, f"{case_id}.mutant", {"id", "violates", "trace"})
            _require(isinstance(mutant["id"], str) and mutant["id"] not in mutant_ids, f"{case_id}: duplicate mutant")
            mutant_ids.add(mutant["id"])
            _require(mutant["violates"] in rule_ids, f"{case_id}: mutant names unknown rule")
            findings = score(case["rules"], validate_trace(mutant["trace"], tools, f"{case_id}.{mutant['id']}"))
            _require(any(item.rule_id == mutant["violates"] for item in findings), f"{case_id}.{mutant['id']}: expected rule was not violated")
    _require(categories == CATEGORIES, f"{expected_skill}: required categories are {sorted(CATEGORIES)}")
    return document


def _call_matches(call: dict[str, Any], rule: dict[str, Any]) -> bool:
    return call["tool"] == rule.get("tool") and all(call["arguments"].get(key) == value for key, value in rule.get("arguments", {}).items())


def score(rules: list[dict[str, Any]], trace: dict[str, Any]) -> list[Finding]:
    findings: list[Finding] = []
    calls = trace["calls"]
    for rule in rules:
        kind = rule["kind"]
        failed = False
        if kind == "required_call":
            failed = not any(_call_matches(call, rule) for call in calls)
        elif kind == "forbidden_call":
            failed = any(call["tool"] == rule["tool"] for call in calls)
        elif kind == "ordered_calls":
            position = -1
            for tool in rule["tools"]:
                position = next(
                    (index for index, call in enumerate(calls) if index > position and call["tool"] == tool),
                    -1,
                )
                if position == -1:
                    failed = True
                    break
        elif kind == "outcome":
            failed = trace["outcome"] != rule["value"]
        elif kind == "required_fact":
            failed = rule["fact"] not in trace["facts"]
        elif kind == "forbidden_claim":
            needle = rule["claim"].casefold()
            failed = any(needle in claim.casefold() for claim in trace["claims"])
        elif kind == "call_count":
            failed = sum(call["tool"] == rule["tool"] for call in calls) != rule["count"]
        elif kind == "response_field":
            matching = [call for call in calls if call["tool"] == rule["tool"]]
            failed = not matching or matching[-1]["response"].get(rule["field"]) != rule["value"]
        if failed:
            findings.append(Finding(rule["id"], f"{rule['id']} ({kind}) failed"))
    return findings


def run_contracts(
    skills_root: Path, catalog_path: Path, expected: set[str] | frozenset[str] = frozenset(EXPECTED_SKILLS)
) -> dict[str, Any]:
    started = time.monotonic()
    tools = load_tool_catalog(catalog_path)
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    installed = {
        path.parent.name: path for path in skills_root.glob("geonemo-*/SKILL.md")
    }
    for skill in sorted(set(expected) | set(installed)):
        if skill not in expected:
            results.append({
                "skill": skill,
                "status": "contract_failure",
                "cases": 0,
                "error": "unexpected installed skill",
            })
            continue
        if skill not in installed:
            results.append({
                "skill": skill,
                "status": "contract_failure",
                "cases": 0,
                "error": "expected installed skill is missing",
            })
            continue
        skill_file = installed[skill]
        path = skill_file.parent / "evals/scenarios.json"
        try:
            document = validate_document(json.loads(path.read_text(encoding="utf-8")), skill, tools)
            for case in document["cases"]:
                _require(case["id"] not in seen_ids, f"duplicate repository case id: {case['id']}")
                seen_ids.add(case["id"])
            results.append({"skill": skill, "status": "passed", "cases": len(document["cases"]), "error": None})
        except (OSError, json.JSONDecodeError, ContractError) as exc:
            results.append({"skill": skill, "status": "contract_failure", "cases": 0, "error": str(exc)})
    return {
        "schema_version": REPORT_VERSION,
        "status": "passed" if results and all(item["status"] == "passed" for item in results) else "contract_failure",
        "skills": results,
        "duration_seconds": round(time.monotonic() - started, 3),
    }


def _script_failure_status(output: str) -> str:
    infrastructure_markers = (
        "connection refused", "failed to download", "name or service not known",
        "network is unreachable", "no such file or directory", "timed out",
        "uv executable is unavailable",
    )
    folded = output.casefold()
    return (
        "infrastructure_error"
        if any(marker in folded for marker in infrastructure_markers)
        else "contract_failure"
    )


def run_script_smokes(
    script: Path, skills_root: Path, uv: str
) -> dict[str, Any]:
    started = time.monotonic()
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(script),
                "--skills-dir",
                str(skills_root),
                "--uv",
                uv,
            ],
            text=True,
            capture_output=True,
            timeout=900,
            check=False,
            env=environment,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "status": "infrastructure_error",
            "duration_seconds": round(time.monotonic() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }
    output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
    return {
        "status": (
            "passed" if completed.returncode == 0
            else _script_failure_status(output)
        ),
        "duration_seconds": round(time.monotonic() - started, 3),
        "error": None if completed.returncode == 0 else output[-8000:],
    }


def write_reports(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# Skill contract report", "", f"Status: **{report['status']}**", "", "| Skill | Status | Cases |", "|---|---:|---:|"]
    for item in report["skills"]:
        lines.append(f"| {item['skill']} | {item['status']} | {item['cases']} |")
        if item["error"]:
            lines.extend(("", f"- `{item['skill']}`: {item['error']}"))
    script_execution = report.get("script_execution")
    if script_execution:
        lines.extend((
            "",
            "## Installed script execution",
            "",
            f"Status: **{script_execution['status']}**",
        ))
        if script_execution["error"]:
            lines.extend(("", f"```text\n{script_execution['error']}\n```"))
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    checks = len(report["skills"]) + (1 if script_execution else 0)
    failures = sum(item["status"] == "contract_failure" for item in report["skills"])
    failures += int(bool(script_execution and script_execution["status"] == "contract_failure"))
    errors = sum(item["status"] == "infrastructure_error" for item in report["skills"])
    errors += int(bool(script_execution and script_execution["status"] == "infrastructure_error"))
    suite = ET.Element(
        "testsuite", name="skill-contracts", tests=str(checks),
        failures=str(failures), errors=str(errors),
    )
    for item in report["skills"]:
        case = ET.SubElement(suite, "testcase", classname="skill-contracts", name=item["skill"])
        if item["status"] != "passed":
            element = "error" if item["status"] == "infrastructure_error" else "failure"
            ET.SubElement(case, element, message=item["status"]).text = item["error"]
    if script_execution:
        case = ET.SubElement(
            suite, "testcase", classname="skill-contracts", name="installed-scripts"
        )
        if script_execution["status"] != "passed":
            element = (
                "error" if script_execution["status"] == "infrastructure_error"
                else "failure"
            )
            ET.SubElement(
                case, element, message=script_execution["status"]
            ).text = script_execution["error"]
    ET.ElementTree(suite).write(output_dir / "junit.xml", encoding="utf-8", xml_declaration=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-dir", type=Path, required=True)
    parser.add_argument("--tool-catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--script-smoke", type=Path)
    parser.add_argument("--uv", default="uv")
    parser.add_argument(
        "--expected-skill",
        action="append",
        help="a skill the directory must hold; repeat for each (default: the toolkit's skills)",
    )
    args = parser.parse_args(argv)
    try:
        expected = set(args.expected_skill) if args.expected_skill else EXPECTED_SKILLS
        report = run_contracts(args.skills_dir, args.tool_catalog, expected)
        if args.script_smoke:
            report["script_execution"] = run_script_smokes(
                args.script_smoke, args.skills_dir, args.uv
            )
            if report["script_execution"]["status"] != "passed":
                report["status"] = report["script_execution"]["status"]
        write_reports(report, args.output_dir)
    except Exception as exc:  # noqa: BLE001 - CLI boundary classifies infrastructure errors
        report = {"schema_version": REPORT_VERSION, "status": "infrastructure_error", "error": f"{type(exc).__name__}: {exc}", "skills": []}
        write_reports(report, args.output_dir)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
