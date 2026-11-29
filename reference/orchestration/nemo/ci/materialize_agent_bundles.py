#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build scoped, commit-pinned NeMo Platform agent packaging contexts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from geonemo_services_client import AgentScopeV1, AgentScopeV2, AgentScopeV3

from geonemo_agents.native import COLLECTION_TOOLS, load_native_agent
from geonemo_agents.packaging import bind_bundled_pyproject

FULL_SHA = re.compile(r"[0-9a-f]{40}")
PROJECT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repository-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--skills-root", type=Path, required=True)
    parser.add_argument("--services-client-wheel", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--services-url", required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--observer-collections-json", required=True)
    parser.add_argument("--phoenix-otlp-endpoint", required=True)
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--agent-base-url", required=True)
    parser.add_argument("--vision-model", default="")
    parser.add_argument("--vision-base-url", default="")
    parser.add_argument(
        "--agent-dir",
        action="append",
        type=Path,
        help="native agent directory to materialize; defaults to every agent root's agents",
    )
    return parser.parse_args()


def http_url(value: str, label: str, *, root_only: bool = False) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
        raise ValueError(f"{label} must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f"{label} must not contain credentials, a query, or a fragment")
    if root_only and parsed.path not in {"", "/"}:
        raise ValueError(f"{label} is a gRPC endpoint and must not contain a path")
    return value.rstrip("/")


def collection_allowlist(raw: str, *, required: bool) -> str:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"collections-json is invalid JSON: {error}") from error
    if not isinstance(value, list) or len(value) > 64 or (required and not value):
        raise ValueError(
            "observer-collections-json must be an array containing 1 to 64 collection names"
        )
    if any(not isinstance(item, str) or not item or len(item) > 256 for item in value):
        raise ValueError(
            "each collection name must be a non-empty string of at most 256 characters"
        )
    if len(set(value)) != len(value):
        raise ValueError("collections-json must not contain duplicate collection names")
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def checkout_revision(skills_root: Path) -> str:
    marker = skills_root / "REVISION"
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    result = subprocess.run(
        ["git", "-C", str(skills_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def copy_skill_license_files(skills_root: Path, packaged_skill: Path) -> None:
    """Give a packaged skill the pinned Skills source's license and notice.

    A skill is deployed on its own, so it carries the license it was published under.
    A skill that already holds an identical copy keeps it; otherwise the copy is named
    GEONEMO-LICENSE or GEONEMO-NOTICE beside the skill's own files.
    """
    for name in ("LICENSE", "NOTICE"):
        source = skills_root / name
        if name == "NOTICE" and not source.exists():
            continue
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"missing regular skill license input: {source}")
        existing = packaged_skill / name
        if (
            existing.is_file()
            and not existing.is_symlink()
            and existing.read_bytes() == source.read_bytes()
        ):
            continue
        destination = packaged_skill / f"GEONEMO-{name}"
        if destination.exists():
            raise ValueError(f"skill license destination already exists: {destination}")
        shutil.copy2(source, destination)


def render(
    template: str,
    *,
    agent_model: str,
    agent_base_url: str,
    phoenix_otlp_endpoint: str,
) -> str:
    """Inject deployment-only endpoints into a copy of the native definition."""

    value = yaml.safe_load(template)
    if not isinstance(value, dict):
        raise ValueError("agent.yaml must contain an object")
    models = value.get("models")
    default_model = models.get("default") if isinstance(models, dict) else None
    if not isinstance(default_model, dict):
        raise ValueError("agent.yaml must contain models.default")
    default_model["model"] = agent_model
    default_model["base_url"] = agent_base_url
    mcp = value.get("mcp")
    servers = mcp.get("servers") if isinstance(mcp, dict) else None
    geonemo_server = servers.get("geonemo") if isinstance(servers, dict) else None
    if not isinstance(geonemo_server, dict) or not geonemo_server.pop("allowed_tools", None):
        raise ValueError("source agent must declare geonemo allowed_tools")
    telemetry = value.get("telemetry")
    opentelemetry = telemetry.get("opentelemetry") if isinstance(telemetry, dict) else None
    endpoints = opentelemetry.get("endpoints") if isinstance(opentelemetry, dict) else None
    if not isinstance(endpoints, list) or not endpoints:
        raise ValueError("agent.yaml must contain at least one telemetry OTLP endpoint")
    for endpoint in endpoints:
        if isinstance(endpoint, dict) and endpoint.get("type") == "openinference":
            endpoint["endpoint"] = phoenix_otlp_endpoint
    return yaml.safe_dump(value, sort_keys=False, width=96)


def main() -> int:
    args = parse_args()
    repository_root = args.repository_root.resolve()
    skills_root = args.skills_root.resolve()
    services_client_wheel = args.services_client_wheel.resolve()
    output_root = args.output_root.resolve()
    if output_root in {Path("/"), repository_root, skills_root}:
        raise ValueError("output-root must be a dedicated staging directory")

    pinned_revision = (repository_root / "skills.commit").read_text(encoding="utf-8").strip()
    if FULL_SHA.fullmatch(pinned_revision) is None:
        raise ValueError("skills.commit must contain exactly one lowercase full commit SHA")
    actual_revision = checkout_revision(skills_root)
    if actual_revision != pinned_revision:
        raise ValueError(
            f"skills checkout is {actual_revision}; expected pinned revision {pinned_revision}"
        )

    platform_lock = tomllib.loads(
        (repository_root / "nvidia-platform.lock.toml").read_text(encoding="utf-8")
    )
    expected_wheel = "geonemo_services_client-0.3.0-py3-none-any.whl"
    if (
        services_client_wheel.name != expected_wheel
        or not services_client_wheel.is_file()
        or services_client_wheel.is_symlink()
        or services_client_wheel.stat().st_size > 16 * 1024 * 1024
    ):
        raise ValueError("services-client-wheel is not the reviewed 0.3.0 wheel")
    wheel_digest = hashlib.sha256(services_client_wheel.read_bytes()).hexdigest()
    if wheel_digest != platform_lock["services_client_sha256"]:
        raise ValueError("services-client-wheel digest does not match the reviewed lock")

    if PROJECT_ID.fullmatch(args.project_id) is None:
        raise ValueError("project-id must match [A-Za-z0-9][A-Za-z0-9._-]{0,127}")
    agent_model = args.agent_model.strip()
    vision_model = args.vision_model.strip()
    if not agent_model or len(agent_model) > 256:
        raise ValueError("agent-model must be a non-empty string of at most 256 characters")
    if bool(vision_model) != bool(args.vision_base_url.strip()):
        raise ValueError("vision-model and vision-base-url must be configured together")
    phoenix_otlp_endpoint = http_url(
        args.phoenix_otlp_endpoint, "phoenix-otlp-endpoint", root_only=True
    )
    agent_base_url = http_url(args.agent_base_url, "agent-base-url")
    services_url = http_url(args.services_url, "services-url")
    vision_base_url = http_url(args.vision_base_url, "vision-base-url") if vision_model else ""

    output_root.mkdir(parents=True, exist_ok=True)
    if args.agent_dir:
        source_specs = [path.resolve() for path in args.agent_dir]
    else:
        from validate_agent_catalog import agent_definitions

        source_specs = agent_definitions(repository_root)
    if not source_specs:
        raise ValueError("no native agent directories were selected")
    destinations: set[str] = set()
    for source_spec in source_specs:
        definition = load_native_agent(source_spec)
        skill_names = definition.skills
        template_path = source_spec / "agent.yaml"
        if source_spec.name in destinations:
            raise ValueError(f"duplicate agent directory name: {source_spec.name}")
        destinations.add(source_spec.name)
        destination = output_root / source_spec.name
        if destination.exists():
            shutil.rmtree(destination)
        packaged_skills = destination / "workspace" / "skills"
        packaged_skills.mkdir(parents=True)
        rendered = render(
            template_path.read_text(encoding="utf-8"),
            agent_model=agent_model,
            agent_base_url=agent_base_url,
            phoenix_otlp_endpoint=phoenix_otlp_endpoint,
        )
        (destination / "agent.yaml").write_text(rendered, encoding="utf-8")
        needs_collections = bool(set(definition.allowed_tools).intersection(COLLECTION_TOOLS))
        allowed_collections = (
            collection_allowlist(args.observer_collections_json, required=True)
            if needs_collections
            else "[]"
        )
        scope_model = (
            AgentScopeV3
            if "agent_task_get" in definition.allowed_tools
            else (
                AgentScopeV2
                if "collection_work_get" in definition.allowed_tools
                else AgentScopeV1
            )
        )
        scope_args = {
            "services_url": services_url,
            "project_id": args.project_id,
            "allowed_collections": tuple(json.loads(allowed_collections)),
            "allowed_tools": definition.allowed_tools,
            "skills": definition.skills,
            "skills_revision": pinned_revision,
            "skills_root": "/tmp/nemo/workspace/skills",
            "agent_name": definition.name,
            "agent_revision": "sha256:"
            + hashlib.sha256(template_path.read_bytes()).hexdigest(),
        }
        if scope_model is AgentScopeV3:
            scope_args.update(instance_id="ci-instance", capabilities=("gkb.write",))
        if scope_model is AgentScopeV2:
            # Isolated direct invocation only; release trees contain no runtime bindings.
            scope_args.update(
                instance_id="ci-instance",
                workflow_id="ci-workflow",
                capabilities=("gkb.write",),
            )
        if "ship_analyze" in definition.allowed_tools and vision_model:
            scope_args.update(vision_base_url=vision_base_url, vision_model=vision_model)
        (destination / "geonemo-scope.json").write_bytes(
            scope_model(**scope_args).to_json_bytes()
        )
        # SkillCatalog verifies this marker beside the confined skills directory.
        (packaged_skills.parent / "REVISION").write_text(
            f"{pinned_revision}\n", encoding="utf-8"
        )
        # Bundle validation also authenticates the complete staged artifact at its root.
        (destination / "REVISION").write_text(f"{pinned_revision}\n", encoding="utf-8")
        for project_file in (
            "pyproject.toml",
            "nvidia-platform.lock.toml",
            "README.md",
            "LICENSE",
            "NOTICE",
        ):
            source_file = repository_root / project_file
            if not source_file.is_file():
                raise ValueError(f"missing package input: {source_file}")
            shutil.copy2(source_file, destination / project_file)
        shutil.copytree(
            repository_root / "src",
            destination / "src",
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        vendor = destination / "vendor"
        vendor.mkdir()
        shutil.copy2(services_client_wheel, vendor / expected_wheel)
        bundled_pyproject = destination / "pyproject.toml"
        original_project = bundled_pyproject.read_text(encoding="utf-8")
        project_text = bind_bundled_pyproject(
            original_project,
            services_wheel=expected_wheel,
        )
        bundled_pyproject.write_text(project_text, encoding="utf-8")

        for skill_name in skill_names:
            source_skill = skills_root / "skills" / skill_name
            if not (source_skill / "SKILL.md").is_file():
                raise ValueError(f"pinned checkout is missing {source_skill / 'SKILL.md'}")
            shutil.copytree(
                source_skill,
                packaged_skills / skill_name,
                symlinks=False,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
            copy_skill_license_files(skills_root, packaged_skills / skill_name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
