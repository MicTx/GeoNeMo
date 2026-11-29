#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize one portable, endpoint-free native agent release tree."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tomllib
from pathlib import Path

from materialize_agent_bundles import FULL_SHA, checkout_revision, copy_skill_license_files

from geonemo_agents.native import load_native_agent
from geonemo_agents.packaging import bind_bundled_pyproject


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repository-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--source-revision", help="Immutable producer source commit for CI release identity"
    )
    parser.add_argument("--agent-dir", type=Path, required=True)
    parser.add_argument("--skills-root", type=Path, required=True)
    parser.add_argument("--services-client-wheel", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def _regular_file(path: Path, label: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{label} must be a regular non-symlink file: {path}")


def main() -> int:
    args = parse_args()
    repository_root = args.repository_root.resolve()
    source_root = args.agent_dir.resolve()
    skills_root = args.skills_root.resolve()
    services_wheel = args.services_client_wheel.resolve()
    output_root = args.output_root.resolve()
    if output_root in {Path("/"), repository_root, source_root, skills_root}:
        raise ValueError("output-root must be a dedicated staging directory")

    if args.source_revision is not None and FULL_SHA.fullmatch(args.source_revision) is None:
        raise ValueError("source-revision must contain one lowercase full commit SHA")

    definition = load_native_agent(source_root)
    pinned_revision = (repository_root / "skills.commit").read_text(encoding="utf-8").strip()
    if FULL_SHA.fullmatch(pinned_revision) is None:
        raise ValueError("skills.commit must contain one lowercase full commit SHA")
    actual_revision = checkout_revision(skills_root)
    if actual_revision != pinned_revision:
        raise ValueError(
            f"skills checkout is {actual_revision}; expected pinned revision {pinned_revision}"
        )

    lock = tomllib.loads(
        (repository_root / "nvidia-platform.lock.toml").read_text(encoding="utf-8")
    )
    expected_wheel = "geonemo_services_client-0.3.0-py3-none-any.whl"
    _regular_file(services_wheel, "services-client-wheel")
    if (
        services_wheel.name != expected_wheel
        or services_wheel.stat().st_size > 16 * 1024 * 1024
    ):
        raise ValueError("services-client-wheel is not the reviewed 0.3.0 wheel")
    if (
        hashlib.sha256(services_wheel.read_bytes()).hexdigest()
        != lock["services_client_sha256"]
    ):
        raise ValueError("services-client-wheel digest does not match the reviewed lock")

    if output_root.exists():
        shutil.rmtree(output_root)
    packaged_skills = output_root / "workspace" / "skills"
    packaged_skills.mkdir(parents=True)

    # The native definition is copied byte-for-byte. Deployment scope, model routing,
    # credentials, and telemetry destinations are intentionally absent from this tree.
    shutil.copy2(source_root / "agent.yaml", output_root / "agent.yaml")
    for optional in ("ETHOS.md", "AGENT-SPEC.md"):
        candidate = source_root / optional
        if candidate.exists():
            _regular_file(candidate, optional)
            shutil.copy2(candidate, output_root / optional)
    if args.source_revision is not None:
        (output_root / "SOURCE_REVISION").write_text(
            f"{args.source_revision}\n", encoding="utf-8"
        )
    (output_root / "REVISION").write_text(f"{pinned_revision}\n", encoding="utf-8")
    (output_root / "workspace" / "REVISION").write_text(
        f"{pinned_revision}\n", encoding="utf-8"
    )
    for skill_name in definition.skills:
        source_skill = skills_root / "skills" / skill_name
        _regular_file(source_skill / "SKILL.md", f"skill {skill_name}")
        shutil.copytree(
            source_skill,
            packaged_skills / skill_name,
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        copy_skill_license_files(skills_root, packaged_skills / skill_name)

    for project_file in (
        "pyproject.toml",
        "nvidia-platform.lock.toml",
        "README.md",
        "LICENSE",
        "NOTICE",
    ):
        source_file = repository_root / project_file
        _regular_file(source_file, project_file)
        shutil.copy2(source_file, output_root / project_file)
    shutil.copytree(
        repository_root / "src",
        output_root / "src",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    vendor = output_root / "vendor"
    vendor.mkdir()
    shutil.copy2(services_wheel, vendor / expected_wheel)
    pyproject = output_root / "pyproject.toml"
    pyproject.write_text(
        bind_bundled_pyproject(
            pyproject.read_text(encoding="utf-8"),
            services_wheel=expected_wheel,
        ),
        encoding="utf-8",
    )
    load_native_agent(output_root, require_packaged_skills=True)
    print(output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
