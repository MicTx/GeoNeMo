#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline dependency and import checks for the runtime-only Platform image."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import json
import re
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

FORBIDDEN = {
    "openai-codex",
    "openai-codex-cli-bin",
    "claude-agent-sdk",
    "hf-xet",
    "nemo-fabric-adapters-claude",
    "nemo-fabric-adapters-codex",
    "nemo-fabric-adapters-hermes",
    "kubernetes",
    "pyarrow",
    "scipy",
    "nvidia-nat-config-optimizer",
    "nvidia-nat-eval",
}


def verify(lock: Path | None = None) -> dict[str, str]:
    installed = {
        canonicalize_name(d.metadata["Name"]): d.version for d in metadata.distributions()
    }
    forbidden = FORBIDDEN.intersection(installed)
    if forbidden:
        raise ValueError(f"unused agent dependencies installed: {sorted(forbidden)}")
    if lock is not None:
        for name, version in re.findall(
            r"^([a-zA-Z0-9_.-]+)==([^\s\\]+)", lock.read_text(), re.M
        ):
            if installed.get(canonicalize_name(name)) != version:
                raise ValueError(f"runtime lock mismatch for {name}=={version}")
    # Upstream Platform deliberately bundles CLI, SDK, and service self-extras.
    # Only that distribution bypasses resolution; verify all other runtime edges.
    for distribution in metadata.distributions():
        if canonicalize_name(distribution.metadata["Name"]) == "nemo-platform":
            continue
        for text in distribution.requires or []:
            requirement = Requirement(text)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            version = installed.get(canonicalize_name(requirement.name))
            if version is None or not requirement.specifier.contains(version, prereleases=True):
                raise ValueError(f"{distribution.metadata['Name']} requires {requirement}")
    expected = {
        "nemo-platform": "0.5.0",
        "nemo-fabric": "0.3.0b1",
        "nemo-fabric-adapters-deepagents": "0.3.0b1",
        "nemo-relay": "0.7.3",
        "grpcio": "1.83.0",
        "opentelemetry-exporter-otlp-proto-grpc": "1.43.0",
        "opentelemetry-proto": "1.43.0",
        "opentelemetry-sdk": "1.43.0",
        "protobuf": "6.33.6",
        "geonemo-services-client": "0.3.0",
        "langchain-openai": "1.6.7",
        "openai": "2.54.0",
        "httpx": "0.28.1",
    }
    for name, version in expected.items():
        if installed.get(name) != version:
            raise ValueError(f"runtime contract requires {name}=={version}")
    for module in (
        "nemo_agents_plugin.fabric.server",
        "nemo_agents_plugin.fabric.translator",
        "nemo_fabric_adapters.deepagents.adapter",
        "nemo_relay",
        "geonemo_agents.mcp_server",
        "rasterio",
        "shapely",
        "PIL",
    ):
        importlib.import_module(module)
    return installed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.lock), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
