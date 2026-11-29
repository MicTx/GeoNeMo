#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the reviewed lifecycle catalogs against native agent definitions.

The native agent definitions live outside this runtime folder, in the reference
orchestration's agent roots: domain-neutral templates and the maritime use case's agents.
Each root holds its own ``catalog.yaml`` and ``*-spec/agent.yaml`` definitions. A root that
is missing is skipped, so removing a use case leaves the templates releasable.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

LIFECYCLES = {"active", "deprecated", "archived"}
INTERACTION_MODES = {"chat"}
COMPONENT_ROOT = Path(__file__).resolve().parents[1]
# Relative to this runtime folder (reference/orchestration/nemo), in release order.
AGENT_ROOTS = ("../templates/agents", "../maritime/agents")


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_catalog(catalog_path: Path, agents_root: Path) -> dict[str, dict[str, Any]]:
    document = _mapping(yaml.safe_load(catalog_path.read_text(encoding="utf-8")), "catalog")
    if document.get("schema_version") != 1:
        raise ValueError("catalog schema_version must be 1")
    entries = document.get("agents")
    if not isinstance(entries, list) or not entries:
        raise ValueError("catalog agents must be a non-empty list")

    catalog: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(entries):
        entry = _mapping(raw, f"catalog agents[{index}]")
        unknown = set(entry) - {"name", "lifecycle", "interaction_modes"}
        if unknown:
            raise ValueError(f"catalog entry has unsupported fields: {sorted(unknown)}")
        name = entry.get("name")
        lifecycle = entry.get("lifecycle")
        modes = entry.get("interaction_modes")
        if not isinstance(name, str) or not name:
            raise ValueError("catalog agent name must be a non-empty string")
        if name in catalog:
            raise ValueError(f"catalog agent {name!r} is duplicated")
        if lifecycle not in LIFECYCLES:
            raise ValueError(f"catalog agent {name!r} has an invalid lifecycle")
        if not isinstance(modes, list) or any(mode not in INTERACTION_MODES for mode in modes):
            raise ValueError(f"catalog agent {name!r} has invalid interaction modes")
        if len(set(modes)) != len(modes):
            raise ValueError(f"catalog agent {name!r} repeats an interaction mode")
        catalog[name] = {
            "name": name,
            "lifecycle": lifecycle,
            "interaction_modes": list(modes),
        }

    definitions: dict[str, Path] = {}
    for definition in sorted(agents_root.glob("*/agent.yaml")):
        config = _mapping(
            yaml.safe_load(definition.read_text(encoding="utf-8")), str(definition)
        )
        name = config.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{definition} has no agent name")
        if name in definitions:
            raise ValueError(f"agent definition name {name!r} is duplicated")
        definitions[name] = definition

    missing = sorted(set(definitions) - set(catalog))
    unknown = sorted(set(catalog) - set(definitions))
    if missing or unknown:
        raise ValueError(
            f"catalog must exactly match definitions; missing={missing}, unknown={unknown}"
        )
    return catalog


def agent_roots(component_root: Path = COMPONENT_ROOT) -> list[Path]:
    """The agent roots that exist, relative to ``component_root`` as given."""
    roots = [component_root / relative for relative in AGENT_ROOTS]
    present = [root for root in roots if root.is_dir()]
    if not present:
        raise ValueError("no native agent root exists")
    return present


def agent_definitions(component_root: Path = COMPONENT_ROOT) -> list[Path]:
    """Every native agent directory, ordered by its key (the directory name)."""
    directories = [
        definition.parent
        for root in agent_roots(component_root)
        for definition in root.glob("*/agent.yaml")
    ]
    keys = [directory.name for directory in directories]
    if len(set(keys)) != len(keys):
        raise ValueError("native agent directory names must be unique across agent roots")
    return sorted(directories, key=lambda directory: directory.name)


def load_catalogs(roots: Iterable[Path]) -> dict[str, dict[str, Any]]:
    """Load each root's catalog against its definitions and merge them."""
    merged: dict[str, dict[str, Any]] = {}
    for root in roots:
        catalog = load_catalog(root / "catalog.yaml", root)
        duplicated = sorted(set(catalog) & set(merged))
        if duplicated:
            raise ValueError(f"catalog agents are duplicated across agent roots: {duplicated}")
        merged.update(catalog)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, help="validate one catalog (with --agents-root)"
    )
    parser.add_argument("--agents-root", type=Path)
    parser.add_argument(
        "--paths",
        action="store_true",
        help="print every agent.yaml, ordered by agent key, after validating every catalog",
    )
    args = parser.parse_args()
    if (args.catalog is None) != (args.agents_root is None):
        parser.error("--catalog and --agents-root go together")
    if args.catalog is not None:
        load_catalog(args.catalog, args.agents_root)
        return
    component_root = Path(".")
    load_catalogs(agent_roots(component_root))
    if args.paths:
        for directory in agent_definitions(component_root):
            print((directory / "agent.yaml").as_posix())


if __name__ == "__main__":
    main()
