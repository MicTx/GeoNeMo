#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail when the repository uses a third-party package that nobody approved.

Every package any environment installs is read from the locks, as ci/sbom.py reads them:
each uv.lock, each skill script's lock, the Console's npm lock and the agent runtime's
platform lock, plus the S2 worker's requirements file. Each package must be listed in
ci/dependencies.toml, either in its frozen baseline or in an [[approved]] entry that names
the issue that records its approval and why. Versions do not matter: upgrading an
approved package needs no approval, but a new package does, including one that an upgrade
pulls in. See docs/contribute/dependencies.md.

    python3 ci/check_dependencies.py [--base SHA]

With --base (the merge request's base commit), the baseline must not have grown since that
commit: a new package goes in an [[approved]] entry, never in the baseline. The packages
approved in the change are printed for the reviewer. Needs uv, which exports the locks.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = "ci/dependencies.toml"
ECOSYSTEMS = ("generic", "npm", "pypi")
REQUIRED_FIELDS = ("ecosystem", "name", "issue", "reason")
REQUIREMENT_NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


def _sbom():
    spec = importlib.util.spec_from_file_location("sbom", ROOT / "ci/sbom.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


def key(ecosystem: str, name: str) -> tuple[str, str]:
    """Python names compare normalized (PEP 503); npm and generic names as written."""
    if ecosystem == "pypi":
        name = re.sub(r"[-_.]+", "-", name).lower()
    return ecosystem, name


def requirements_files() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*requirements*.txt"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    return [ROOT / name.decode() for name in listed.split(b"\0") if name]


def requirement_names(text: str) -> set[str]:
    names = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = REQUIREMENT_NAME.match(line)
        if match:
            names.add(match.group(1))
    return names


def used_packages() -> dict[tuple[str, str], set[str]]:
    """Every third-party package any environment uses -> the environments that use it."""
    sbom = _sbom()
    used: dict[tuple[str, str], set[str]] = {}
    for source in sbom.all_sources():
        for package in sbom.read(source):
            used.setdefault(key(package.ecosystem, package.name), set()).add(source.environment)
    for path in requirements_files():
        environment = path.relative_to(ROOT).as_posix()
        for name in requirement_names(path.read_text(encoding="utf-8")):
            used.setdefault(key("pypi", name), set()).add(environment)
    return used


def baseline(document: dict) -> set[tuple[str, str]]:
    section = document.get("baseline", {})
    return {key(ecosystem, name) for ecosystem in ECOSYSTEMS for name in section.get(ecosystem, [])}


def approvals(document: dict) -> dict[tuple[str, str], dict]:
    return {
        key(str(entry.get("ecosystem", "")), str(entry.get("name", ""))): entry
        for entry in document.get("approved", [])
    }


def entry_template(package: tuple[str, str]) -> str:
    ecosystem, name = package
    return (
        "[[approved]]\n"
        f'ecosystem = "{ecosystem}"\n'
        f'name = "{name}"\n'
        "issue = 0  # the issue that asks for it and records its approval\n"
        'reason = ""  # what needs it, and why no approved package does\n'
    )


def evaluate(
    used: dict[tuple[str, str], set[str]],
    document: dict,
    base: dict | None,
) -> tuple[list[str], list[str]]:
    """The errors that fail the check, and notes for the reviewer."""
    errors: list[str] = []
    notes: list[str] = []
    frozen = baseline(document)
    approved = approvals(document)
    unknown = set(document.get("baseline", {})) - set(ECOSYSTEMS)
    if unknown:
        errors.append(f"{LIST}: unknown baseline ecosystems {sorted(unknown)}")
    for package, entry in sorted(approved.items()):
        missing = [field for field in REQUIRED_FIELDS if not entry.get(field)]
        if package[0] not in ECOSYSTEMS:
            errors.append(f"{LIST}: approved entry {package[1]!r} has an unknown ecosystem")
        elif missing:
            errors.append(
                f"{LIST}: approved entry {package[0]}:{package[1]} lacks {', '.join(missing)}"
            )
    for package in sorted(set(used) - frozen - set(approved)):
        environments = ", ".join(sorted(used[package]))
        errors.append(
            f"{package[0]}:{package[1]} is used ({environments}) but not approved. "
            "Do not add a dependency without the owner's approval. Once approved, add to "
            f"{LIST}:\n\n{entry_template(package)}"
        )
    if base is not None:
        grown = frozen - baseline(base)
        for package in sorted(grown):
            errors.append(
                f"{package[0]}:{package[1]} was added to the baseline in {LIST}, which is "
                "frozen; approve it in an [[approved]] entry instead"
            )
        for package in sorted(set(approved) - set(approvals(base))):
            entry = approved[package]
            notes.append(
                f"approved in this change: {package[0]}:{package[1]} "
                f"(issue #{entry.get('issue')}): {entry.get('reason')}"
            )
    unused = sorted((frozen | set(approved)) - set(used))
    if unused:
        notes.append(
            f"{len(unused)} listed packages are no longer used; they may be removed from {LIST}"
        )
    return errors, notes


def base_document(ref: str) -> dict | None:
    """The list at the merge request's base commit; None when that commit has none."""

    def have_commit() -> bool:
        command = ["git", "cat-file", "-e", f"{ref}^{{commit}}"]
        return subprocess.run(command, cwd=ROOT, capture_output=True).returncode == 0

    if not have_commit():
        # A shallow clone may not have the base commit; fetch it alone.
        command = ["git", "fetch", "--quiet", "--depth=1", "origin", ref]
        subprocess.run(command, cwd=ROOT, check=False)
        if not have_commit():
            raise SystemExit(f"base commit {ref} is unavailable, so the baseline cannot be checked")
    command = ["git", "show", f"{ref}:{LIST}"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    return tomllib.loads(result.stdout) if result.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="", help="the merge request's base commit")
    args = parser.parse_args()
    document = tomllib.loads((ROOT / LIST).read_text(encoding="utf-8"))
    base = None
    if args.base:
        base = base_document(args.base)
        if base is None:
            print(f"{LIST} is new in this change; the baseline is not compared")
    errors, notes = evaluate(used_packages(), document, base)
    for note in notes:
        print(note)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        print(
            f"\n{len(errors)} dependency problem(s). See docs/contribute/dependencies.md.",
            file=sys.stderr,
        )
        return 1
    print("dependencies: every package is approved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
