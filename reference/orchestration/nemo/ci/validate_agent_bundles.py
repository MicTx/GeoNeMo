#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate materialized GeoNeMo bundles against the released Platform contract."""

from __future__ import annotations

import argparse
from pathlib import Path

from geonemo_services_client import AgentScopeV1, AgentScopeV2, AgentScopeV3
from nemo_agents_plugin.agent_config import TelemetryConfig, load_agent_config
from nemo_agents_plugin.fabric.translator import translate_agent_config

from geonemo_agents.native import COLLECTION_TOOLS, SUPPORTED_TOOLS

EXPECTED_BLOCKED = {
    "task",
    "execute",
    "ls",
    "write_file",
    "edit_file",
    "glob",
    "grep",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundles-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if "opentelemetry" not in TelemetryConfig.model_fields:
        raise RuntimeError(
            "installed NeMo Platform package lacks the reviewed "
            "telemetry.opentelemetry contract"
        )

    bundles_root = args.bundles_root.resolve()
    actual_names: set[str] = set()
    for config_path in sorted(bundles_root.glob("*/agent.yaml")):
        config = load_agent_config(config_path)
        if config.name in actual_names:
            raise ValueError(f"duplicate agent name {config.name}")
        actual_names.add(config.name)
        revision = (config_path.parent / "REVISION").read_text(encoding="utf-8").strip()
        if revision != scope_revision(config_path.parent):
            raise ValueError(f"{config.name} has a mismatched installed skills revision")
        if (
            not (config_path.parent / "pyproject.toml").is_file()
            or not (config_path.parent / "src" / "geonemo_agents" / "mcp_server.py").is_file()
        ):
            raise ValueError(f"{config.name} bundle does not contain the geonemo-tools project")
        wheels = tuple((config_path.parent / "vendor").glob("*.whl"))
        if (
            len(wheels) != 1
            or wheels[0].name != "geonemo_services_client-0.3.0-py3-none-any.whl"
        ):
            raise ValueError(
                f"{config.name} does not contain the reviewed Services client wheel"
            )
        if config.default_harness != "deepagents" or set(config.harnesses) != {"deepagents"}:
            raise ValueError(f"{config.name} must expose only the DeepAgents harness")
        model = config.models.get("default")
        if (
            model is None
            or model.api_key_env != "NVIDIA_API_KEY"
            or model.base_url is None
            or "/apis/inference-gateway/" not in model.base_url
        ):
            raise ValueError(f"{config.name} must route its model through Platform")
        if config.tools is None or set(config.tools.blocked) != EXPECTED_BLOCKED:
            raise ValueError(f"{config.name} has an unexpected blocked-tools policy")
        runtime_bounds = {
            "regional-eo-observer": (240, 12),
            "eo-vessel-observer": (300, 32),
            "sar-vessel-observer": (900, 128),
        }.get(config.name, (300, 24))
        if (config.runtime.timeout_seconds, config.runtime.max_turns) != runtime_bounds:
            raise ValueError(f"{config.name} must bound runtime duration and agent turns")

        server = config.mcp.servers.get("geonemo") if config.mcp else None
        if (
            server is None
            or server.transport != "stdio"
            or server.url != "geonemo-tools"
            or server.env != {}
            or server.args != ["--scope-file", "/tmp/nemo/geonemo-scope.json"]
            or server.allowed_tools not in (None, [])
        ):
            raise ValueError(f"{config.name} must use the geonemo-tools stdio MCP server")
        scope_path = config_path.parent / "geonemo-scope.json"
        raw = scope_path.read_text(encoding="utf-8")
        model_type = (
            AgentScopeV3
            if "geonemo-agent-scope/v3" in raw
            else (AgentScopeV2 if "collection_work_get" in raw else AgentScopeV1)
        )
        scope = model_type.from_file(scope_path.resolve())
        allowed_tools = scope.allowed_tools
        assigned_skills = scope.skills
        if scope.agent_name != config.name or not set(allowed_tools).issubset(SUPPORTED_TOOLS):
            raise ValueError(f"{config.name} has an unexpected immutable MCP scope contract")
        if scope.skills_root != "/tmp/nemo/workspace/skills":
            raise ValueError(f"{config.name} has an invalid immutable skills path")
        needs_collections = bool(set(allowed_tools).intersection(COLLECTION_TOOLS))
        if bool(scope.allowed_collections) != needs_collections:
            raise ValueError(f"{config.name} has an invalid materialized collection allowlist")
        if scope.vision_base_url and scope.vision_base_url != model.base_url:
            raise ValueError(f"{config.name} vision provider does not use the Platform gateway")

        skill_paths = config.skills.paths if config.skills else []
        expected_skill_paths = [f"./workspace/skills/{name}" for name in assigned_skills]
        if skill_paths != expected_skill_paths:
            raise ValueError(
                f"{config.name} must enumerate its exact bundle-local skill directories"
            )
        skill_names: set[str] = set()
        for configured_path in skill_paths:
            skill_root = (config_path.parent / configured_path).resolve()
            if not skill_root.is_relative_to(config_path.parent.resolve()):
                raise ValueError(f"{config.name} skill source escapes its bundle")
            if not (skill_root / "SKILL.md").is_file():
                raise ValueError(
                    f"{config.name} skill source has no manifest: {configured_path}"
                )
            skill_names.add(skill_root.name)
        if skill_names != set(assigned_skills):
            raise ValueError(
                f"{config.name} has an unexpected skill set: {sorted(skill_names)}"
            )

        opentelemetry = config.telemetry.opentelemetry
        endpoints = opentelemetry.get("endpoints") if isinstance(opentelemetry, dict) else None
        endpoint = endpoints[0] if isinstance(endpoints, list) and len(endpoints) == 1 else None
        if (
            not config.telemetry.enabled
            or config.telemetry.provider != "relay"
            or not isinstance(opentelemetry, dict)
            or opentelemetry.get("enabled") is not True
            or not isinstance(endpoint, dict)
            or endpoint.get("type") != "openinference"
            or endpoint.get("transport") != "grpc"
            or endpoint.get("service_name") != config.name
            or endpoint.get("service_namespace") != "geonemo"
            or endpoint.get("service_version") != revision
            or endpoint.get("resource_attributes")
            != {
                "geonemo.agent.name": config.name,
                "geonemo.skills.revision": revision,
            }
        ):
            raise ValueError(
                f"{config.name} does not have the required Relay OpenInference endpoint"
            )
        fabric_config = translate_agent_config(config)
        if fabric_config.environment.env.get("NVIDIA_API_KEY") != "not-used":
            raise ValueError(f"{config.name} lacks the Platform gateway credential placeholder")
        relay = fabric_config.relay
        observability = relay.observability if relay is not None else None
        translated_otel = observability.opentelemetry if observability is not None else None
        translated_endpoints = translated_otel.endpoints if translated_otel is not None else []
        if (
            not translated_otel
            or not translated_otel.enabled
            or len(translated_endpoints) != 1
            or translated_endpoints[0].type != "openinference"
            or translated_endpoints[0].transport != "grpc"
        ):
            raise ValueError(
                f"{config.name} Relay OpenInference endpoint was not translated into Fabric"
            )

    if not actual_names:
        raise ValueError("no agent bundles were found")
    return 0


def scope_revision(bundle_root: Path) -> str:
    scope_path = bundle_root / "geonemo-scope.json"
    if not scope_path.is_file():
        raise ValueError("agent has no immutable GeoNeMo scope file")
    return __import__("json").loads(scope_path.read_text(encoding="utf-8"))["skills_revision"]


if __name__ == "__main__":
    raise SystemExit(main())
