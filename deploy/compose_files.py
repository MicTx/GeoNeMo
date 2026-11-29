#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print the Compose files of one stack, combining overlays from its parts list.

    python3 deploy/compose_files.py [--require] [--absolute] ENVIRONMENT [OVERLAY ...]

ENVIRONMENT names deploy/ENVIRONMENT/parts.yaml (design section 2.8, decision P53). The
output is one argument per line, for `docker compose`:

1. -f deploy/compose.yml, the toolkit stack;
2. for each folder of an optional part that the list names, in list order, its
   compose/compose.yml: packs/<name>/ for a pack, reference/<area>/ for a reference part;
3. each OVERLAY in order. An overlay under deploy/ is followed by each listed part's
   mirror of it: deploy/production/compose.yml by <part>/compose/production/compose.yml,
   deploy/media.yml by <part>/compose/media.yml. An overlay inside a part, such as
   packs/clay/compose/production.yml, is added as it is.

Every file is added only when it exists. A listed part whose module is missing is
skipped with a note, as development and CI tooling require (section 2.7); with
--require it is an error, so production fails before it deploys anything. Paths are
relative to the repository root, or absolute with --absolute.

This runs before anything else is installed, so it uses only the standard library.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "deploy/compose.yml"
# Where an optional part's import package lives: geonemo.packs.<name> is packs/<name>/, and
# geonemo.reference.<area> is reference/<area>/.
PART_PACKAGES = ("packs", "reference")


class StackError(Exception):
    pass


def _scalar(value: str) -> str:
    value = value.split(" #", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    return value


def _entry_value(value: str) -> str | list[str]:
    """A part entry's value: a scalar, or a one-line flow list such as ``services``."""
    value = value.split(" #", 1)[0].strip()
    if value.startswith("[") and value.endswith("]"):
        return [_scalar(item) for item in value[1:-1].split(",") if item.strip()]
    return _scalar(value)


def read_parts(path: Path) -> list[dict[str, str | list[str]]]:
    """The parts of a parts.yaml (the block-style subset parts-v1 files use)."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise StackError(f"{path}: unreadable: {exc}") from exc
    parts: list[dict[str, str]] = []
    inside = False
    for number, raw in enumerate(lines, 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        line = raw.rstrip()
        if not line.startswith(" "):
            inside = line.split(":", 1)[0].strip() == "parts"
            if inside and _scalar(line.split(":", 1)[1]):
                raise StackError(f"{path}:{number}: write parts as a block list")
            continue
        if not inside:
            continue
        item = line.strip()
        if item.startswith("- "):
            parts.append({})
            item = item[2:].strip()
        if not parts or ":" not in item:
            raise StackError(f"{path}:{number}: unexpected parts entry {raw.strip()!r}")
        key, value = item.split(":", 1)
        parts[-1][key.strip()] = _entry_value(value)
    for part in parts:
        if not part.get("name") or not part.get("module"):
            raise StackError(f"{path}: every part needs a name and a module")
    return parts


def module_file(module: str, root: Path = ROOT) -> Path | None:
    """A part module's file, where a folder may spell an underscore as a hyphen."""
    names = module.split(".")
    if len(names) < 3 or names[0] != "geonemo" or names[1] not in PART_PACKAGES:
        return None
    folder = root
    for name in names[1:-1]:
        for candidate in (name, name.replace("_", "-")):
            if (folder / candidate).is_dir():
                folder = folder / candidate
                break
        else:
            return None
    for candidate in (folder / f"{names[-1]}.py", folder / names[-1] / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def part_folder(module: str) -> str:
    """The folder that holds a part's Compose overlays: packs/<name> or reference/<area>."""
    names = module.split(".")
    if len(names) < 3 or names[0] != "geonemo" or names[1] not in PART_PACKAGES:
        raise StackError(f"part module {module} is not in a pack or a reference part")
    return f"{names[1]}/{names[2].replace('_', '-')}"


def stack(
    environment: str,
    overlays: list[str] = (),
    *,
    require: bool = False,
    root: Path = ROOT,
    warn=lambda message: None,
) -> list[str]:
    """The stack's Compose files, relative to the repository root."""
    parts_file = root / "deploy" / environment / "parts.yaml"
    if "/" in environment or not parts_file.is_file():
        raise StackError(f"no parts list for environment {environment!r}: {parts_file}")
    folders: list[str] = []
    missing: list[str] = []
    for part in read_parts(parts_file):
        folder = part_folder(part["module"])
        if module_file(part["module"], root) is None:
            missing.append(f"{part['name']} ({part['module']})")
            continue
        if folder not in folders:
            folders.append(folder)
    if missing and require:
        raise StackError(
            f"deploy/{environment}/parts.yaml lists parts that are missing: {', '.join(missing)}"
        )
    for name in missing:
        warn(f"skipping missing part {name}")

    files = [BASE]
    files += [
        f"{f}/compose/compose.yml" for f in folders if (root / f / "compose/compose.yml").is_file()
    ]
    for overlay in overlays:
        path = Path(overlay)
        if path.is_absolute() or ".." in path.parts:
            raise StackError(f"overlay {overlay} must be a path inside the repository")
        if path.parts[0] == "deploy":
            if not (root / path).is_file():
                raise StackError(f"no such overlay: {overlay}")
            mirror = path.relative_to("deploy").as_posix()
            files.append(path.as_posix())
            files += [
                f"{f}/compose/{mirror}"
                for f in folders
                if (root / f / "compose" / mirror).is_file()
            ]
        elif path.parts[0] in PART_PACKAGES and len(path.parts) > 2:
            if (root / path).is_file():
                files.append(path.as_posix())
            elif require or (root / path.parts[0] / path.parts[1]).is_dir():
                raise StackError(f"no such overlay: {overlay}")
            else:
                warn(f"skipping {overlay}: its part is missing")
        else:
            raise StackError(f"overlay {overlay} is neither in deploy/ nor in a part")
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--require", action="store_true", help="fail on a missing listed part")
    parser.add_argument("--absolute", action="store_true", help="print absolute paths")
    parser.add_argument("environment", help="development, disposable or production")
    parser.add_argument("overlays", nargs="*", help="repository paths of further overlays")
    args = parser.parse_args(argv)

    def warn(message: str) -> None:
        print(f"compose_files.py: {message}", file=sys.stderr)

    try:
        files = stack(args.environment, args.overlays, require=args.require, warn=warn)
    except StackError as exc:
        print(f"compose_files.py: {exc}", file=sys.stderr)
        return 1
    for file in files:
        print("-f")
        print(ROOT / file if args.absolute else file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
