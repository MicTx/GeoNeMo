#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate one source agent through GeoNeMo and the exact installed Platform schema."""

from __future__ import annotations

import argparse
from pathlib import Path

from nemo_agents_plugin.agent_config import load_agent_config

from geonemo_agents.native import load_native_agent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-dir", type=Path, required=True)
    args = parser.parse_args()

    definition = load_native_agent(args.agent_dir)
    platform_config = load_agent_config(definition.root / "agent.yaml")
    if platform_config.name != definition.name:
        raise ValueError("Platform and native validation derived different agent names")
    print(f"valid native agent: {definition.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
