#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the throwaway compatibility context required by locked Platform 0.5."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from geonemo_agents.native import load_native_agent
from geonemo_agents.packaging import render_package_projection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    release_root = args.release_root.resolve()
    output_root = args.output_root.resolve()
    if output_root in {Path("/"), release_root}:
        raise ValueError("output-root must be a separate throwaway directory")
    load_native_agent(release_root, require_packaged_skills=True)
    if output_root.exists():
        shutil.rmtree(output_root)
    shutil.copytree(release_root, output_root, symlinks=False)

    render_package_projection(output_root / "agent.yaml")
    print(output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
