# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the restructure's dependency rules (design rule R1) against the current code.

`ci/boundaries/tiers.toml` gives every module in the scanned Python packages a tier label
through path rules (the longest matching rule wins). `ci/boundaries/allowlist.txt` lists the
imports that break the rules today. The check fails when:

- a scanned module matches no path rule;
- an import breaks a rule and is not in the allowlist;
- an allowlist entry no longer occurs, so the list can only shrink;
- the allowlist is longer than `allowlist_max` in `tiers.toml`;
- a file imports an old package name (decision P3) and is not on the old-name exemption list.

The rules (see docs/contribute/import-rules.md):

- the toolkit (core, knowledge, tools, skills, contracts) never imports packs or reference;
- core imports only contracts; knowledge and tools import only core and contracts, never each
  other; contracts imports nothing else in the toolkit;
- a pack may import any toolkit folder and the packs it requires. The requirements are the
  packs' package dependencies in `packs/<name>/pyproject.toml` (section 6.6);
- the reference application and reference orchestration import only contracts and core's
  router extension (`router_extension` in `tiers.toml`), never each other.

Modules marked `split` mix tiers today. They follow the toolkit's rules for imports into
packs and reference, as the design diagrams do.

The scripts and tests of each scanned folder (its `scripts/` and `tests/`) are checked too,
with their folder's tier, for imports of code in `packs/` and `reference/`: a required
folder's scripts and tests never import either, a pack's never import reference or packs it
does not require, and a reference part's never import the other reference part. They may
import any required folder, since they exercise the composed server. Their imports of other
scripts and test modules by name (pytest's `pythonpath`) count, and so do path strings that
name a module in `packs/` or `reference/`.

A folder that is missing, such as a deleted optional part, is skipped (section 2.7).

    python3 ci/import_rules.py                     # check; exit 1 on a problem
    python3 ci/import_rules.py --write-allowlist   # rewrite the allowlist after fixes

Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("ci/boundaries/tiers.toml")
ALLOWLIST = Path("ci/boundaries/allowlist.txt")
PACKS = Path("packs")
PACK_DISTRIBUTION = "geonemo-pack-"

TOOLKIT = {"core", "knowledge", "tools", "skills", "contracts"}
REFERENCE = {"refapp", "reforch"}
# The toolkit folders each toolkit folder may import (besides itself).
LAYER_ALLOWS = {
    "contracts": set(),
    "core": {"contracts"},
    "knowledge": {"core", "contracts"},
    "tools": {"core", "contracts"},
    "skills": {"contracts"},
}
SKIP_DIRS = {
    "tests",
    "test",
    "script_tests",
    "node_modules",
    "__pycache__",
    ".next",
    "e2e",
    "fixtures",
    "generated",
    "site",
}
# Each scanned folder's scripts and tests, checked with the folder's tier.
SUPPORT_DIRS = ("scripts", "tests")
# Folders that hold no source of this repository.
NOT_SOURCE = {".git", ".venv", "node_modules", "__pycache__", ".next", "build", "dist", ".build"}
# The folders of the optional parts.
PART_FOLDERS = ("packs/", "reference/")
# A path string that names a module in an optional part, such as "packs/clay/scripts/x.py".
PART_PATH = re.compile(r"^(?:packs|reference)/\S+\.py$")


def is_test(path: Path) -> bool:
    name = path.name
    return name.startswith("test_") or name == "conftest.py" or name.endswith("_test.py")


@dataclass(frozen=True)
class ScanRoot:
    """A scanned package: its folder and its import name (with / between parts).

    ``folder`` holds the package's own files. In the server's layout the folder is the
    package (``core/`` is ``geonemo.core``), so only folders with an ``__init__.py`` are
    scanned; other roots scan every module below their folder.
    """

    folder: str
    package: str
    packages_only: bool = False

    @property
    def prefix(self) -> list[str]:
        return self.package.split("/")

    @property
    def component(self) -> str:
        """The folder that holds the package's scripts/ and tests/."""
        if self.packages_only:
            return self.folder
        base = self.folder[: -len(self.package)].rstrip("/")
        return base[: -len("/src")] if base.endswith("/src") else base


@dataclass
class Config:
    roots: list[ScanRoot]
    rules: dict[str, str]
    packs: dict[str, list[str]]
    allowlist_max: int
    # Old import names kept for one release, mapped to the new names (decision P3).
    aliases: dict[str, str] = field(default_factory=dict)
    # The core modules a reference part may import to attach to the toolkit (rule R1).
    router_extension: frozenset[str] = frozenset()
    # Old package names (P3), and the files that may still import them.
    old_names: tuple[str, ...] = ()
    old_name_exempt: tuple[str, ...] = ()
    # Folders where scripts and tests find each other by module name (pytest pythonpath).
    pythonpath: tuple[str, ...] = ()


@dataclass
class Result:
    unlabeled: list[str] = field(default_factory=list)
    new: list[tuple[str, str]] = field(default_factory=list)
    stale: list[tuple[str, str]] = field(default_factory=list)
    allowlist: list[tuple[str, str]] = field(default_factory=list)
    violations: list[tuple[str, str, str, str]] = field(default_factory=list)
    allowlist_max: int = 0
    old_names: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            not self.unlabeled
            and not self.new
            and not self.stale
            and not self.old_names
            and len(self.allowlist) <= self.allowlist_max
        )


def pack_requirements(root: Path = ROOT) -> dict[str, list[str]]:
    """Each pack's required packs: its geonemo-pack-* package dependencies (section 6.6)."""
    packs = {}
    folder = root / PACKS
    for project in sorted(folder.glob("*/pyproject.toml")) if folder.is_dir() else []:
        rel = project.relative_to(root).as_posix()
        data = tomllib.loads(project.read_text(encoding="utf-8"))
        if data["project"]["name"] != PACK_DISTRIBUTION + project.parent.name:
            raise ValueError(f"{rel}: a pack's package is {PACK_DISTRIBUTION}<folder>")
        requires = []
        for dependency in data["project"].get("dependencies", []):
            match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", dependency)
            dist = match.group(1).lower().replace("_", "-") if match else ""
            if dist.startswith(PACK_DISTRIBUTION):
                requires.append(dist[len(PACK_DISTRIBUTION) :])
        packs[project.parent.name] = sorted(requires)
    for name, requires in packs.items():
        missing = sorted(set(requires) - set(packs))
        if missing:
            raise ValueError(f"pack {name} requires packs that are not here: {missing}")
    return packs


def _pytest_pythonpath(root: Path) -> tuple[str, ...]:
    project = root / "pyproject.toml"
    if not project.is_file():
        return ()
    data = tomllib.loads(project.read_text(encoding="utf-8"))
    options = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
    return tuple(options.get("pythonpath", []))


def load(root: Path = ROOT) -> Config:
    data = tomllib.loads((root / CONFIG).read_text(encoding="utf-8"))
    roots = [
        ScanRoot(r["dir"], r["package"], packages_only=True)
        if "dir" in r
        else ScanRoot(f"{r['base']}/{r['package']}", r["package"])
        for r in data["scan"]
    ]
    rules = {r["path"]: r["tier"] for r in data["rule"]}
    packs = pack_requirements(root)
    for path, tier in rules.items():
        if tier in TOOLKIT | REFERENCE | {"split"}:
            continue
        name = tier.split(":", 1)[1] if tier.startswith("pack:") else None
        # A pack whose folder is not here (a deleted optional part) is skipped, not unknown.
        if name is None or (name not in packs and (root / PACKS / name).exists()):
            raise ValueError(f"{CONFIG}: unknown tier {tier!r} for {path}")
    old = data.get("old_names", {})
    return Config(
        roots,
        rules,
        packs,
        int(data["allowlist_max"]),
        dict(data.get("aliases", {})),
        router_extension=frozenset(data.get("router_extension", {}).get("modules", [])),
        old_names=tuple(old.get("names", [])),
        old_name_exempt=tuple(old.get("exempt", [])),
        pythonpath=_pytest_pythonpath(root),
    )


def label(config: Config, rel_path: str) -> str | None:
    """The tier of a repository-relative file: the longest matching path rule wins."""
    best = None
    for path, tier in config.rules.items():
        matches = rel_path == path or (path.endswith("/") and rel_path.startswith(path))
        if matches and (best is None or len(path) > len(best[0])):
            best = (path, tier)
    return best[1] if best else None


def _pack_forbidden(config: Config, src: str, dst: str) -> bool:
    name = src.split(":", 1)[1]
    if dst in REFERENCE:
        return True
    if dst.startswith("pack:") and name in config.packs:
        # A pack that is not here has no requirements to read; its modules are skipped.
        other = dst.split(":", 1)[1]
        return other != name and other not in config.packs[name]
    return False


def forbidden(config: Config, src: str, dst: str, target: str | None = None) -> bool:
    """Whether a module labelled `src` may not import one labelled `dst`.

    ``target`` is the imported file's repository path: a reference part may import a core
    module only when it is on the router extension list.
    """
    if dst in REFERENCE or dst.startswith("pack:"):
        if src in TOOLKIT or src == "split":
            return True
    if src in TOOLKIT:
        return dst != src and dst in TOOLKIT and dst not in LAYER_ALLOWS[src]
    if src.startswith("pack:"):
        return _pack_forbidden(config, src, dst)
    if src in REFERENCE:
        if dst in {src, "contracts"}:
            return False
        if dst in {"core", "split"}:
            return target not in config.router_extension
        return True  # the other reference part, a pack, knowledge, tools or skills
    return False


def support_forbidden(config: Config, src: str, dst: str) -> bool:
    """Whether a script or test in a folder labelled `src` may not import `dst`.

    Scripts and tests exercise the composed server, so they may import any required
    folder. For the optional parts' folders they follow their folder's rules.
    """
    if dst in REFERENCE or dst.startswith("pack:"):
        if src in TOOLKIT or src == "split":
            return True
    if src.startswith("pack:"):
        return _pack_forbidden(config, src, dst)
    if src in REFERENCE and dst in REFERENCE:
        return src != dst
    return False


def _package_files(folder: Path) -> list[Path]:
    """Modules of a folder that is a package, and of its subpackages only."""
    out, stack = [], [folder]
    while stack:
        directory = stack.pop()
        for child in sorted(directory.iterdir()):
            if child.is_dir() and child.name not in SKIP_DIRS and (child / "__init__.py").is_file():
                stack.append(child)
            elif child.suffix == ".py":
                out.append(child)
    return sorted(out)


def scanned_files(config: Config, root: Path = ROOT) -> list[tuple[ScanRoot, Path]]:
    """(scan root, file) for every non-test module in the scanned packages."""
    out = []
    for scan in config.roots:
        folder = root / scan.folder
        if not folder.is_dir():
            continue  # an optional part that is not here
        files = _package_files(folder) if scan.packages_only else sorted(folder.rglob("*.py"))
        for f in files:
            parts = f.relative_to(folder).parts
            if not any(p in SKIP_DIRS for p in parts) and not is_test(f):
                out.append((scan, f))
    return out


def support_files(config: Config, root: Path = ROOT) -> list[tuple[ScanRoot, Path]]:
    """(scan root, file) for every script and test of the scanned folders that are here."""
    out, seen = [], set()
    for scan in config.roots:
        for name in SUPPORT_DIRS:
            folder = root / scan.component / name
            if not folder.is_dir():
                continue
            for f in sorted(folder.rglob("*.py")):
                skipped = {"node_modules", "__pycache__", ".venv"}
                if f not in seen and not skipped & set(f.relative_to(folder).parts):
                    seen.add(f)
                    out.append((scan, f))
    return out


def module_name(scan: ScanRoot, root: Path, f: Path) -> str:
    """Dotted name of a scanned file; a package's __init__ keeps its "__init__" part."""
    return ".".join([*scan.prefix, *f.relative_to(root / scan.folder).with_suffix("").parts])


def resolve_alias(config: Config, module: str) -> str:
    for old, new in config.aliases.items():
        if module == old or module.startswith(f"{old}."):
            return new + module[len(old) :]
    return module


def module_file(config: Config, root: Path, module: str) -> Path | None:
    parts = resolve_alias(config, module).split(".")
    for scan in config.roots:
        prefix = scan.prefix
        if parts[: len(prefix)] != prefix:
            continue
        rest = parts[len(prefix) :]
        for i in range(len(rest), -1, -1):
            cand = (root / scan.folder).joinpath(*rest[:i])
            if i and cand.with_suffix(".py").exists():
                return cand.with_suffix(".py")
            if (cand / "__init__.py").exists() and i == len(rest):
                return cand / "__init__.py"
    return None


def _parse(f: Path) -> ast.AST | None:
    try:
        return ast.parse(f.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return None


def imports_of(config: Config, root: Path, scan: ScanRoot, f: Path) -> list[str]:
    """Imported first-party modules, including imports inside functions."""
    packages = {s.prefix[0] for s in config.roots} | set(config.aliases)
    tree = _parse(f)
    if tree is None:
        return []
    in_package = f.is_relative_to(root / scan.folder)
    rel_mod = module_name(scan, root, f) if in_package else ""
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                if not in_package:
                    continue
                parts = rel_mod.split(".")
                parts = parts[: len(parts) - node.level]
                mod = ".".join(parts + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if mod.split(".")[0] not in packages:
                continue
            for alias in node.names:
                sub = module_file(config, root, f"{mod}.{alias.name}")
                whole = module_file(config, root, mod)
                targets.append(f"{mod}.{alias.name}" if sub and sub != whole else mod)
        elif isinstance(node, ast.Import):
            targets += [a.name for a in node.names if a.name.split(".")[0] in packages]
    return targets


def _top_level_imports(tree: ast.AST) -> list[str]:
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names.append(node.module)
        elif isinstance(node, ast.Import):
            names += [a.name for a in node.names]
    return names


def local_imports(config: Config, root: Path, f: Path) -> list[tuple[str, Path]]:
    """A script's or test's imports of other scripts and test modules by module name.

    They resolve beside the file, then on pytest's ``pythonpath``, as when the tests run.
    """
    tree = _parse(f)
    if tree is None:
        return []
    folders = [f.parent] + [root / p for p in config.pythonpath]
    out = []
    for name in _top_level_imports(tree):
        if "." in name:
            continue
        for folder in folders:
            candidate = folder / f"{name}.py"
            if candidate.is_file():
                if candidate != f:
                    out.append((name, candidate))
                break
    return out


def part_paths(f: Path) -> list[str]:
    """Path strings that name a module in an optional part, such as "packs/clay/x.py"."""
    tree = _parse(f)
    if tree is None:
        return []
    return sorted(
        {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and PART_PATH.match(node.value)
        }
    )


def violations(
    config: Config, root: Path = ROOT, *, support: bool = False
) -> tuple[list, list[str]]:
    """Rule-breaking imports as (file, module, source tier, target tier), and unlabeled files.

    With ``support``, the scanned folders' scripts and tests are checked too.
    """
    found, unlabeled = set(), []
    for scan, f in scanned_files(config, root):
        rel = f.relative_to(root).as_posix()
        src = label(config, rel)
        if src is None:
            unlabeled.append(rel)
            continue
        for target in imports_of(config, root, scan, f):
            tf = module_file(config, root, target)
            if tf is None or tf == f:
                continue
            trel = tf.relative_to(root).as_posix()
            dst = label(config, trel)
            if dst and forbidden(config, src, dst, trel):
                found.add((rel, target, src, dst))
    if support:
        found |= support_violations(config, root)
    return sorted(found), sorted(unlabeled)


def support_violations(config: Config, root: Path = ROOT) -> set[tuple[str, str, str, str]]:
    """Scripts' and tests' imports and part paths that break their folder's rules.

    Only imports of code in an optional part's folder (packs/, reference/) count: that is
    the code a deployment without the part does not have. The client's area modules that the
    tier map gives to a part live in contracts/ and are checked as package modules.
    """
    found = set()
    for scan, f in support_files(config, root):
        rel = f.relative_to(root).as_posix()
        src = label(config, rel)
        if src is None:
            continue
        targets = [(t, module_file(config, root, t)) for t in imports_of(config, root, scan, f)]
        targets += local_imports(config, root, f)
        located = [(t, tf.relative_to(root).as_posix()) for t, tf in targets if tf and tf != f]
        located += [(path, path) for path in part_paths(f)]
        for target, trel in located:
            # Only code in an optional part's folder counts: what is missing without it.
            dst = label(config, trel) if trel.startswith(PART_FOLDERS) else None
            if dst and support_forbidden(config, src, dst):
                found.add((rel, target, src, dst))
    return found


def _source_files(root: Path) -> list[Path]:
    out, stack = [], [root]
    while stack:
        directory = stack.pop()
        for child in sorted(directory.iterdir()):
            if child.is_dir():
                if child.name not in NOT_SOURCE and not child.name.endswith(".egg-info"):
                    stack.append(child)
            elif child.suffix == ".py":
                out.append(child)
    return sorted(out)


def old_name_imports(config: Config, root: Path = ROOT) -> list[tuple[str, str]]:
    """Imports of the old package names (P3) in files that are not exempt."""
    found = set()
    for f in _source_files(root) if config.old_names else []:
        rel = f.relative_to(root).as_posix()
        if any(
            rel == path or (path.endswith("/") and rel.startswith(path))
            for path in config.old_name_exempt
        ):
            continue
        tree = _parse(f)
        for name in _top_level_imports(tree) if tree is not None else []:
            if name.split(".")[0] in config.old_names:
                found.add((rel, name))
    return sorted(found)


def _read_entries(root: Path) -> list[tuple[str, str, str]]:
    """(file, module, note) per allowlist line; the note follows a "#"."""
    entries = []
    for line in (root / ALLOWLIST).read_text(encoding="utf-8").splitlines():
        entry, _, note = line.partition("#")
        if entry.strip():
            path, module = entry.split()
            entries.append((path, module, note.strip()))
    return entries


def read_allowlist(root: Path = ROOT) -> list[tuple[str, str]]:
    return [(path, module) for path, module, _ in _read_entries(root)]


def write_allowlist(found: list, root: Path = ROOT) -> None:
    notes = {}
    if (root / ALLOWLIST).is_file():
        notes = {(path, module): note for path, module, note in _read_entries(root)}
    lines = [
        "# Imports that break the restructure's dependency rules today (rule R1).",
        "# Generated by `python3 ci/import_rules.py --write-allowlist`. The list may only",
        "# shrink: fix an import, then rewrite this file. Never add an entry by hand.",
        "# Format: <importing file> <imported module>  # <follow-up issue>",
    ]
    for path, module, _, _ in found:
        note = notes.get((path, module))
        lines.append(f"{path} {module}" + (f"  # {note}" if note else ""))
    (root / ALLOWLIST).write_text("\n".join(lines) + "\n", encoding="utf-8")


def rewrite_allowlist(root: Path = ROOT) -> list[tuple[str, str]]:
    """Rewrite the allowlist with the current imports, which must all be on it already.

    Returns the rule-breaking imports that are not on the allowlist; when there are any,
    the file is left unchanged, so the list can only shrink.
    """
    config = load(root)
    found, unlabeled = violations(config, root, support=True)
    if unlabeled:
        raise ValueError("assign these modules a tier first: " + ", ".join(unlabeled))
    new = sorted({(path, module) for path, module, _, _ in found} - set(read_allowlist(root)))
    if not new:
        write_allowlist(found, root)
    return new


def _absent(config: Config, root: Path, rel: str) -> bool:
    """Whether a file belongs to a scanned folder that is not here (a deleted part)."""
    return any(
        rel.startswith(scan.component + "/") and not (root / scan.component).is_dir()
        for scan in config.roots
    )


def check(root: Path = ROOT) -> Result:
    config = load(root)
    found, unlabeled = violations(config, root, support=True)
    allowed = read_allowlist(root)
    current = {(path, module) for path, module, _, _ in found}
    return Result(
        unlabeled=unlabeled,
        new=sorted(current - set(allowed)),
        # The entries of a part that is not here (a deleted optional part) are not stale.
        stale=sorted(e for e in set(allowed) - current if not _absent(config, root, e[0])),
        allowlist=allowed,
        violations=found,
        allowlist_max=config.allowlist_max,
        old_names=old_name_imports(config, root),
    )


def report(result: Result) -> str:
    lines = []
    if result.unlabeled:
        lines.append("modules that match no rule in ci/boundaries/tiers.toml:")
        lines += [f"  {p}" for p in result.unlabeled]
    if result.new:
        by_key = {(p, m): (s, d) for p, m, s, d in result.violations}
        lines.append("new imports that break the dependency rules (design rule R1):")
        lines += [
            f"  {p} -> {m} [{by_key[(p, m)][0]} -> {by_key[(p, m)][1]}]" for p, m in result.new
        ]
    if result.stale:
        lines.append("allowlist entries that no longer occur; remove them:")
        lines += [f"  {p} {m}" for p, m in result.stale]
    if len(result.allowlist) > result.allowlist_max:
        lines.append(
            f"the allowlist has {len(result.allowlist)} entries, more than allowlist_max "
            f"({result.allowlist_max}); it may only shrink"
        )
    if result.old_names:
        lines.append(
            "imports of an old package name (decision P3); import the new name, or exempt "
            "the file in [old_names] of ci/boundaries/tiers.toml when it runs in the previous "
            "release's image (P71):"
        )
        lines += [f"  {p} -> {m}" for p, m in result.old_names]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write-allowlist",
        action="store_true",
        help="rewrite the allowlist from the current rule-breaking imports",
    )
    args = parser.parse_args()
    if args.write_allowlist:
        try:
            new = rewrite_allowlist()
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        if new:
            print(
                "not rewritten: these imports break the rules and are not allowlisted; fix them "
                "first:\n  " + "\n  ".join(f"{p} {m}" for p, m in new),
                file=sys.stderr,
            )
            return 1
        print(f"wrote {ALLOWLIST} with {len(read_allowlist())} entries")
        return 0
    result = check()
    if not result.ok:
        print(report(result), file=sys.stderr)
        return 1
    print(f"import rules: {len(result.allowlist)} allowlisted imports, no new ones")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
