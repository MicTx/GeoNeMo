# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the workflow recipes, reference/*/*/recipes/*.yaml and packs/*/recipes/*.yaml.

Every recipe must match contracts/schemas/recipe/recipe-v1.schema.json (design section
6.5). A recipe describes how roles that the orchestration already releases run a workflow,
so it may not differ from them:

- each role is an agent definition (``agents/<name>-spec/agent.yaml``) that its folder's
  ``agents/catalog.yaml`` lists as active;
- the role's tools are the definition's allowed tools, and its skills are the definition's
  skills;
- a published document's tool is one of the roles' tools, and a known publishing tool
  produces the kind, document type and extension the recipe says;
- a GKB project event needs ``gkb_read``, as the agent service requires for that wake;
- recipe names are unique within their orchestration (the folder that holds ``recipes/``).

    python3 ci/check_recipes.py            # every recipe
    python3 ci/check_recipes.py FILE...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Path("contracts/schemas/recipe/recipe-v1.schema.json")
# What the publishing tools publish: (kind, document type, extension). The ship finding is
# the agent bridge's ship_finding_publish (geonemo.packs.maritime.client.ship.DETECTION);
# the regional assessment is regional_assessment_publish (regional_evidence.NAMESPACE).
# gkb_publish publishes any document, so it is not listed.
PUBLISHES = {
    "ship_finding_publish": ("observation", "finding", "geonemo.ship-detection/v4"),
    "regional_assessment_publish": (
        "inference",
        "summary",
        "geonemo.regional-ship-assessment/v1",
    ),
}


def recipes(root: Path = ROOT) -> list[Path]:
    return sorted(
        [*root.glob("reference/*/*/recipes/*.yaml"), *root.glob("packs/*/recipes/*.yaml")]
    )


def _definition(recipe: Path, role: str) -> tuple[Path, Path]:
    """The role's agent definition and its catalog, beside the recipes folder."""
    agents = recipe.parent.parent / "agents"
    return agents / f"{role}-spec" / "agent.yaml", agents / "catalog.yaml"


def role_errors(recipe: Path, role: dict) -> list[str]:
    name = role["name"]
    spec_path, catalog_path = _definition(recipe, name)
    if not spec_path.is_file():
        return [f"role {name}: no agent definition at {spec_path.name} beside the recipes"]
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    catalog = (
        yaml.safe_load(catalog_path.read_text(encoding="utf-8")) if catalog_path.is_file() else {}
    )
    errors = []
    active = {
        entry.get("name")
        for entry in (catalog or {}).get("agents", [])
        if entry.get("lifecycle") == "active"
    }
    if name not in active:
        errors.append(f"role {name}: not an active agent in {catalog_path.name}")
    tools = spec.get("mcp", {}).get("servers", {}).get("geonemo", {}).get("allowed_tools", [])
    if role["tools"] != tools:
        errors.append(f"role {name}: tools differ from the agent definition's allowed tools")
    skills = [PurePosixPath(path).name for path in spec.get("skills", {}).get("paths", [])]
    if role["skills"] != skills:
        errors.append(f"role {name}: skills differ from the agent definition's skills")
    return errors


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
    errors = [f"{shown}: {error}" for role in data["roles"] for error in role_errors(path, role)]
    tools = {tool for role in data["roles"] for tool in role["tools"]}
    for trigger in data["triggers"]:
        if trigger.get("source") == "gkb_project" and "gkb_read" not in tools:
            errors.append(f"{shown}: a GKB project event needs a role with gkb_read")
    for document in data["produces"]:
        tool = document["tool"]
        if tool not in tools:
            errors.append(f"{shown}: produces: {tool} is not one of the roles' tools")
        expected = PUBLISHES.get(tool)
        found = (document["kind"], document["document_type"], document.get("extension"))
        if expected is not None and found != expected:
            errors.append(f"{shown}: produces: {tool} publishes {'/'.join(expected)}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args(argv)
    files = [path.resolve() for path in args.files] or recipes()
    if not files:
        print("no recipes found", file=sys.stderr)
        return 1
    errors = [error for path in files for error in check(path)]
    names: dict[tuple[Path, str], Path] = {}
    for path in files:
        try:
            name = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("name")
        except (OSError, yaml.YAMLError):
            continue
        key = (path.parent.parent, name)
        if key in names:
            errors.append(f"recipe name {name} is used by {names[key].name} and {path.name}")
        names.setdefault(key, path)
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"recipes: {len(files)} checked")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
