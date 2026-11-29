# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check every use case's tool requirements, reference/*/*/tool-requirements.yaml.

Every file must match contracts/schemas/tool-requirements/tool-requirements-v1.schema.json
(decision P104). Its lists may name only the tools the file adds (`tools`), which the
schema cannot say. The agent service's loader checks the rest when it loads the file
(reference/orchestration/agent-service/tool_requirements.py): that no tool is admitted
twice, and that `tool` and `routes_of` name tools the service admits.

    python3 ci/check_tool_requirements.py            # every file
    python3 ci/check_tool_requirements.py FILE...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Path("contracts/schemas/tool-requirements/tool-requirements-v1.schema.json")
FILE_NAME = "tool-requirements.yaml"


def files(root: Path = ROOT) -> list[Path]:
    return sorted([*root.glob(f"reference/*/*/{FILE_NAME}"), *root.glob(f"packs/*/{FILE_NAME}")])


def check(path: Path, root: Path = ROOT) -> list[str]:
    shown = path.relative_to(root) if path.is_relative_to(root) else path
    try:
        schema = json.loads((root / SCHEMA).read_text(encoding="utf-8"))
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [f"{shown}: unreadable: {exc}"]
    problems = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(data),
        key=lambda error: list(error.absolute_path),
    )
    if problems:
        return [
            f"{shown}: {'/'.join(map(str, error.absolute_path)) or '(document)'}: {error.message}"
            for error in problems
        ]
    own = set(data["tools"])
    named = {
        *data.get("collection_tools", []),
        *data.get("vision_tools", []),
        *data.get("retired_tools", []),
        *(tool for item in data.get("requirements", []) for tool in item["tools"]),
        *(tool for item in data.get("route_grants", []) for tool in item["tools"]),
    }
    if named - own:
        return [f"{shown}: names tools that it does not add: {sorted(named - own)}"]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args(argv)
    checked = [path.resolve() for path in args.files] or files()
    errors = [error for path in checked for error in check(path)]
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"tool requirements: {len(checked)} checked")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
