#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a credential-bearing ephemeral bundle and invoke it directly."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import yaml


def invocation_command(config_path: Path, prompt: str) -> list[str]:
    """Build argv without allowing prompt text to be parsed as another option."""
    return [
        "nemo",
        "agents",
        "invoke",
        "--agent-config",
        str(config_path),
        f"--input={prompt}",
    ]


def prepare_bundle(source_root: Path, output_root: Path, provider_key: str) -> Path:
    """Copy a bundle and bind invocation paths; credentials stay in process memory."""
    if (
        not provider_key
        or provider_key != provider_key.strip()
        or any(marker in provider_key for marker in ("\x00", "\n", "\r"))
    ):
        raise ValueError("NVIDIA_API_KEY must be a non-empty single-line secret")

    source_root = source_root.resolve(strict=True)
    output_root = output_root.resolve()
    if not source_root.is_dir():
        raise ValueError(f"bundle source is not a directory: {source_root}")
    if output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        raise ValueError(
            f"ephemeral bundle destination is not an empty directory: {output_root}"
        )
    if output_root.is_relative_to(source_root):
        raise ValueError("ephemeral bundle destination must be outside its source")

    shutil.copytree(source_root, output_root, dirs_exist_ok=True)
    config_path = output_root / "agent.yaml"
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("agent.yaml must contain a mapping")

    name = payload.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("agent.yaml lacks an agent name")
    try:
        server = payload["mcp"]["servers"]["geonemo"]
    except (KeyError, TypeError) as exc:
        raise ValueError("agent.yaml lacks the geonemo MCP server") from exc
    if not isinstance(server, dict):
        raise ValueError("agent.yaml geonemo MCP server must be a mapping")

    configured_env = server.get("env")
    if configured_env not in (None, {}):
        raise ValueError("source MCP environment must not contain credentials")
    server["args"] = ["--scope-file", str(output_root / "geonemo-scope.json")]

    scope_path = output_root / "geonemo-scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    if not isinstance(scope, dict):
        raise ValueError("geonemo-scope.json must contain an object")
    allowed_tools = scope.get("allowed_tools")
    if not isinstance(allowed_tools, list) or not allowed_tools:
        raise ValueError("geonemo-scope.json must declare allowed_tools")
    # Materialization moves the role allowlist into the immutable bridge scope;
    # allowed_tools is not part of the Platform MCP server schema.
    declared_tools = server.pop("allowed_tools", None)
    if declared_tools is not None and declared_tools != allowed_tools:
        raise ValueError("agent.yaml allowed_tools must match geonemo-scope.json")
    scope["skills_root"] = str(output_root / "workspace" / "skills")
    scope_path.write_text(
        json.dumps(scope, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    rendered = yaml.safe_dump(payload, sort_keys=False)
    descriptor = os.open(config_path, os.O_WRONLY | os.O_TRUNC)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            descriptor = -1
            stream.write(rendered)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    return config_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    config_path = prepare_bundle(
        args.source_root,
        args.output_root,
        os.environ.get("NVIDIA_API_KEY", ""),
    )
    os.chdir(args.output_root)
    os.execvp("nemo", invocation_command(config_path, args.input))


if __name__ == "__main__":
    raise SystemExit(main())
