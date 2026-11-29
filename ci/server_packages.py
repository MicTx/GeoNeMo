# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The import packages each server distribution builds from its folders (phase 5, #88).

The server and its parts use setuptools with ``package-dir``: each folder is its import
package, so ``core/api/app.py`` is ``geonemo.core.api.app``. setuptools needs the full list
of packages; this module derives it from the folders, and ``tests/test_packaging.py`` fails
when a ``pyproject.toml`` disagrees.

    python3 ci/server_packages.py              # print each distribution's expected packages
    python3 ci/server_packages.py --link DIR   # lay the source out as import packages in DIR

The --link tree (symbolic links to the folders) serves jobs and images that put the server
source on PYTHONPATH instead of installing it.

Standard library only.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Folders inside a package folder that are never part of the package.
SKIP = {"tests", "script_tests", "__pycache__"}


def configured(pyproject: Path) -> tuple[dict[str, str], list[str]]:
    """(package-dir, packages) from a pyproject's [tool.setuptools] table."""
    table = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["setuptools"]
    return dict(table["package-dir"]), list(table["packages"])


def expected(pyproject: Path) -> list[str]:
    """Every package below each mapped folder: directories with an __init__.py."""
    package_dir, _ = configured(pyproject)
    found = []
    for name, folder in package_dir.items():
        top = (pyproject.parent / folder).resolve()
        if not (top / "__init__.py").is_file():
            raise ValueError(f"{pyproject}: {folder} is not a package")
        stack = [(top, name)]
        while stack:
            directory, dotted = stack.pop()
            found.append(dotted)
            for child in directory.iterdir():
                if child.is_dir() and child.name not in SKIP and (child / "__init__.py").is_file():
                    stack.append((child, f"{dotted}.{child.name}"))
    return sorted(found)


def distributions(root: Path = ROOT) -> list[Path]:
    """Every pyproject in the server's workspace that builds with package-dir."""
    out = []
    for pyproject in [root / "pyproject.toml", *sorted(root.glob("*/*/pyproject.toml")),
                      *sorted(root.glob("*/*/*/pyproject.toml"))]:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        if "package-dir" in data.get("tool", {}).get("setuptools", {}):
            out.append(pyproject)
    return out


def layout(root: Path = ROOT) -> dict[str, Path]:
    """Import name -> folder for every package-dir entry of the server's distributions."""
    out = {}
    for pyproject in distributions(root):
        package_dir, _ = configured(pyproject)
        for name, folder in package_dir.items():
            out[name] = (pyproject.parent / folder).resolve()
    return out


def link(target: Path, root: Path = ROOT) -> None:
    """Create TARGET/<import path> links to each folder; parents are namespace folders."""
    for name, folder in sorted(layout(root).items()):
        path = target.joinpath(*name.split("."))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink() or path.exists():
            path.unlink()
        path.symlink_to(folder, target_is_directory=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--link"] and len(argv) == 2:
        link(Path(argv[1]).resolve())
        return 0
    for pyproject in distributions():
        print(pyproject.relative_to(ROOT))
        for name in expected(pyproject):
            print(f"    {name!r},")
    return 0


if __name__ == "__main__":
    sys.exit(main())
