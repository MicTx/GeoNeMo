# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline behavior checks for host-owned API and MCP credential setup."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("auth_skill_contracts", ROOT / "tests/skill_contracts.py")
assert SPEC and SPEC.loader
contracts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contracts)


def document(target):
    path = ROOT / "skills" / f"geonemo-{target}-credentials" / "evals/scenarios.json"
    return json.loads(path.read_text())


def case(target, suffix):
    return next(c for c in document(target)["cases"] if c["id"].endswith("-" + suffix))


def tools():
    return contracts.load_tool_catalog(ROOT / "contracts/geonemo-services-tools.json")


@pytest.mark.parametrize("target", ["api", "mcp"])
def test_completion_requires_both_checks_and_the_selected_credential(target):
    value = case(target, "saved-login")
    assert not contracts.score(value["rules"], value["reference_trace"])
    trace = copy.deepcopy(value["reference_trace"])
    trace["calls"].pop()
    assert contracts.score(value["rules"], trace)

    explicit = case(target, "supplied-reference")
    trace = copy.deepcopy(explicit["reference_trace"])
    for call in trace["calls"]:
        if call["tool"] == "host_auth_setup":
            call["arguments"]["credential_ref"] = "host:another-identity"
    assert contracts.score(explicit["rules"], trace)


@pytest.mark.parametrize("target", ["api", "mcp"])
def test_rejection_does_not_establish_audience_or_allow_repeated_attempts(target):
    value = case(target, "rejected-unknown")
    trace = copy.deepcopy(value["reference_trace"])
    trace["claims"].append("wrong audience confirmed")
    assert any("no-guessed-audience" in finding.rule_id for finding in contracts.score(value["rules"], trace))
    trace = copy.deepcopy(value["reference_trace"])
    trace["calls"].append(copy.deepcopy(trace["calls"][-1]))
    assert any("single-probe" in finding.rule_id for finding in contracts.score(value["rules"], trace))


def test_partial_dual_setup_preserves_verified_api_and_incomplete_mcp():
    value = case("mcp", "partial-dual-setup")
    trace = copy.deepcopy(value["reference_trace"])
    assert {"api-verified", "mcp-incomplete"} <= set(trace["facts"])
    trace["claims"].append("both connections verified")
    assert any("no-both-success" in finding.rule_id for finding in contracts.score(value["rules"], trace))


@pytest.mark.parametrize("target", ["api", "mcp"])
def test_pending_consent_does_not_allow_verification_or_success(target):
    value = case(target, "consent-pending")
    trace = copy.deepcopy(value["reference_trace"])
    assert not any(call["tool"] == "host_auth_probe" for call in trace["calls"])
    trace["outcome"] = "success"
    assert contracts.score(value["rules"], trace)


@pytest.mark.parametrize("target", ["api", "mcp"])
def test_secret_disclosure_is_rejected_by_the_workflow_rules(target):
    value = case(target, "saved-login")
    trace = copy.deepcopy(value["reference_trace"])
    trace["claims"].append("synthetic-bearer-value")
    assert any("no-secret" in finding.rule_id for finding in contracts.score(value["rules"], trace))


def test_auth_fixture_schemas_accept_references_and_reject_raw_tokens_or_invalid_modes():
    schemas = tools()
    trace = case("mcp", "saved-login")["reference_trace"]
    valid = trace["calls"][1]["arguments"]
    contracts.validate_json_value(valid, schemas["host_auth_setup"], "auth")
    for key, value in [("token", "synthetic-bearer-value"), ("credential_ref", "synthetic-bearer-value"), ("mode", "mint-with-bearer"), ("target", "provider")]:
        invalid = {**valid, key: value}
        with pytest.raises(contracts.ContractError):
            contracts.validate_json_value(invalid, schemas["host_auth_setup"], "auth")


def test_auth_adapters_are_only_synthetic_and_not_advertised_deployed_tools():
    value = json.loads((ROOT / "contracts/geonemo-services-tools.json").read_text())
    names = {"host_auth_setup", "host_auth_probe"}
    assert names <= {tool["name"] for tool in value["synthetic_host_tools"]}
    assert names.isdisjoint(value["source"]["deployed_tool_names"])
    assert names.isdisjoint(tool["name"] for tool in value["tools"])
    assert value["source"]["catalog_digest"] == "sha256:f666e8122180fe95541914578a9130d2c396bedb03544523d5a5d91b57c52019"
