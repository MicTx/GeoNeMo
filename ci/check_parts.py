# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check each deployment's parts list, deploy/<environment>/parts.yaml.

Every file must match contracts/schemas/configuration/parts-v1.schema.json (design rules
R3 and R4, decision L18). Then:

- each part's module exists in a scanned package and belongs to a pack or a reference
  part, and each part is listed once;
- a pack's required packs are listed too, as its package dependencies declare them;
- the provider bindings agree with the parts: NeMo orchestration needs the reference
  orchestration, and the NeMo Platform Jobs detector runtime needs the maritime pack;
- the provider files exist, and every embedding profile names a registered gateway;
- each part's skills folder and Compose overlay exist (decision P137);
- the deploy scripts' YAML-free reader (deploy/parts_list.py) reads the file exactly as
  PyYAML does, since the production host and the skills catalog job have no PyYAML.

    python3 ci/check_parts.py              # every deploy/*/parts.yaml
    python3 ci/check_parts.py FILE...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jsonschema
import yaml

try:
    from ci import import_rules
except ModuleNotFoundError:  # run as a script
    import import_rules

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))
import parts_list  # noqa: E402 - deploy/parts_list.py, standard library only

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Path("contracts/schemas/configuration/parts-v1.schema.json")
# A provider binding and the part tier it needs. "none" needs that tier to be absent.
NEEDS = {
    ("agent_orchestration", "nemo"): "reforch",
    ("detector_runtime", "nemo-platform-jobs"): "pack:maritime",
}


def environments(root: Path = ROOT) -> list[Path]:
    return sorted((root / "deploy").glob("*/parts.yaml"))


def module_file(config: import_rules.Config, module: str, root: Path = ROOT) -> Path | None:
    """The repository-relative file of a dotted module name, if a scanned package has it."""
    names = module.split(".")
    for scan in config.roots:
        if len(names) <= len(scan.prefix) or names[: len(scan.prefix)] != scan.prefix:
            continue
        stem = root / scan.folder / Path(*names[len(scan.prefix) :])
        for candidate in (stem.with_suffix(".py"), stem / "__init__.py"):
            if candidate.is_file():
                return candidate.relative_to(root)
    return None


def gateway_errors(gateways: object, profiles: object) -> list[str]:
    """Every embedding profile must name a gateway from the gateways file."""
    if not isinstance(gateways, dict) or not isinstance(gateways.get("gateways"), list):
        return ["the model gateways file has no gateways list"]
    if not isinstance(profiles, dict) or not isinstance(profiles.get("profiles"), list):
        return ["the embedding profiles file has no profiles list"]
    known = {g.get("id") for g in gateways["gateways"] if isinstance(g, dict)}
    return [
        f"embedding profile {p.get('id')!r} names unknown gateway {p.get('gateway_id')!r}"
        for p in profiles["profiles"]
        if isinstance(p, dict) and p.get("gateway_id") not in known
    ]


def check(path: Path, root: Path = ROOT) -> list[str]:
    try:
        shown = path.resolve().relative_to(root).as_posix()
    except ValueError:
        shown = str(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return [f"{shown}: unreadable: {exc}"]
    schema = json.loads((root / SCHEMA).read_text(encoding="utf-8"))
    invalid = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(data),
        key=lambda error: [str(part) for part in error.absolute_path],
    )
    if invalid:
        return [
            f"{shown}: {'/'.join(map(str, e.absolute_path)) or '(top level)'}: {e.message}"
            for e in invalid
        ]

    config = import_rules.load(root)
    errors: list[str] = []
    tiers: dict[str, str] = {}
    modules: set[str] = set()
    for part in data["parts"]:
        name, module = part["name"], part["module"]
        if name in tiers or module in modules:
            errors.append(f"{shown}: part {name!r} ({module}) is listed twice")
            continue
        modules.add(module)
        file = module_file(config, module, root)
        if file is None:
            errors.append(f"{shown}: part {name!r}: module {module} does not exist")
            continue
        tier = import_rules.label(config, file.as_posix())
        if tier is None or not (tier.startswith("pack:") or tier in import_rules.REFERENCE):
            errors.append(f"{shown}: part {name!r}: {module} is {tier}, not an optional part")
            continue
        tiers[name] = tier

    listed = set(tiers.values())
    for name, tier in tiers.items():
        if tier.startswith("pack:"):
            for required in config.packs.get(tier.split(":", 1)[1], []):
                if f"pack:{required}" not in listed:
                    errors.append(f"{shown}: part {name!r} requires the {required} pack")

    providers = data["providers"]
    for (key, value), tier in NEEDS.items():
        if providers[key] == value and tier not in listed:
            errors.append(f"{shown}: providers.{key} {value} needs a {tier} part")
        if providers[key] == "none" and tier in listed:
            errors.append(f"{shown}: providers.{key} is none, but a {tier} part is listed")

    for part in data["parts"]:
        # A part's Compose files follow its folder (deploy/compose_files.py), not the list.
        if part.get("skills") and not (root / part["skills"]).is_dir():
            errors.append(
                f"{shown}: part {part['name']!r}: skills {part['skills']} is not a folder"
            )
    try:
        simple = parts_list.load(path)
    except ValueError as exc:
        simple = f"unreadable ({exc})"
    if simple != data:
        errors.append(f"{shown}: deploy/parts_list.py reads it differently: use the plain format")

    documents = {}
    for key in ("model_gateways", "embedding_profiles"):
        try:
            documents[key] = yaml.safe_load((root / providers[key]).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            errors.append(f"{shown}: providers.{key}: unreadable: {exc}")
    if len(documents) == 2:
        errors += [
            f"{shown}: {error}"
            for error in gateway_errors(
                documents["model_gateways"], documents["embedding_profiles"]
            )
        ]
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args(argv)
    files = args.files or environments()
    if not files:
        print("no deploy/*/parts.yaml found", file=sys.stderr)
        return 1
    errors = [error for path in files for error in check(path)]
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"parts lists: {len(files)} checked")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
