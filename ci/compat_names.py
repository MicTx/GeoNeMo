# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the old ``geonemo_services`` module names table (decision P63).

``core/compat/geonemo_services/_names.py`` maps each module of the server package before
the split (phase 5, #88) to the module it became. Phase 5 generated it; no generator was
kept. This one rebuilds the same table, so a change that removes a module (such as #91)
regenerates the table instead of editing it by hand:

- the old names are the Python modules under ``services/src/geonemo_services/`` in the
  tree before the split (``9b704f0^``);
- each old file maps through ``ci/path_moves.toml`` (longest match) to its new file, and
  the new file to its import name through ``ci/server_packages.layout`` and the client's
  and MCP server's source packages (a module may have moved to the client, P103);
- an old package whose own module did not move maps to ``None``;
- an old module whose new file no longer exists, or whose path the table lists as
  ``[[removed]]``, is left out, so its old name is missing too, like a part that is not
  installed.

Existing rows keep their order; new rows (none expected) are appended sorted.

    python3 ci/compat_names.py           # rewrite the table
    python3 ci/compat_names.py --check   # fail when the table differs

It reads Git history, so it needs a clone with commit 9b704f0's parent. Standard library
only.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci"))
import server_packages  # noqa: E402

TABLE = ROOT / "core/compat/geonemo_services/_names.py"
BEFORE_SPLIT = "9b704f0^"
OLD_PACKAGE = "services/src/geonemo_services/"


def old_files() -> list[str]:
    listing = subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", BEFORE_SPLIT, OLD_PACKAGE],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return [path for path in listing if path.endswith(".py")]


def moved(path: str, moves: list[dict]) -> str | None:
    best = None
    for move in moves:
        source = move["from"]
        if path == source or (source.endswith("/") and path.startswith(source)):
            if best is None or len(source) > len(best["from"]):
                best = move
    if best is None:
        return None
    if best["from"].endswith("/"):
        return best["to"] + path[len(best["from"]) :]
    return best["to"]


def import_name(path: Path, layout: dict[str, Path]) -> str | None:
    path = path.resolve()
    best = None
    for name, folder in layout.items():
        try:
            relative = path.relative_to(folder)
        except ValueError:
            continue
        if best is None or len(folder.parts) > len(best[1].parts):
            best = (name, folder, relative)
    if best is None:
        return None
    name, _, relative = best
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join([name, *parts])


def generate() -> dict[str, str | None]:
    table_file = tomllib.loads((ROOT / "ci/path_moves.toml").read_text(encoding="utf-8"))
    moves = table_file["move"]
    # Files deleted rather than moved (#91): their old names go.
    removed = {item["path"] for item in table_file.get("removed", [])}
    layout = server_packages.layout(ROOT) | {
        "geonemo.client": ROOT / "contracts/client/src/geonemo/client",
        "geonemo.mcp": ROOT / "core/mcp/src/geonemo/mcp",
    }
    files = old_files()
    packages = {
        "geonemo_services." + path[len(OLD_PACKAGE) : -len("/__init__.py")].replace("/", ".")
        for path in files
        if path.endswith("/__init__.py")
    }
    table: dict[str, str | None] = {}
    for path in files:
        old = "geonemo_services." + path[len(OLD_PACKAGE) : -3].replace("/", ".")
        old = old.removesuffix(".__init__")
        if old == "geonemo_services" or path in removed:
            continue
        target = moved(path, moves)
        if target is None or not (ROOT / target).exists():
            if old in packages:
                table[old] = None
            elif target is None:
                raise ValueError(f"{path} has no entry in ci/path_moves.toml")
            continue  # The module was removed since the split.
        name = import_name(ROOT / target, layout)
        if name is None:
            # A moved module keeps its old name; it must not drop out silently.
            raise ValueError(f"{path} moved to {target}, which has no import name")
        table[old] = name
    return table


def current() -> list[str]:
    tree = ast.parse(TABLE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "NAMES":
            return [key.value for key in node.value.keys]
    raise ValueError(f"{TABLE} has no NAMES table")


def render(table: dict[str, str | None]) -> str:
    text = TABLE.read_text(encoding="utf-8")
    head = text[: text.index("NAMES: dict")]
    existing = current()
    order = [key for key in existing if key in table] + sorted(set(table) - set(existing))
    rows = [
        f'    "{key}": {"None" if table[key] is None else chr(34) + table[key] + chr(34)},'
        for key in order
    ]
    return head + "NAMES: dict[str, str | None] = {\n" + "\n".join(rows) + "\n}\n"


def main() -> int:
    text = render(generate())
    if "--check" in sys.argv[1:]:
        if TABLE.read_text(encoding="utf-8") != text:
            print(f"{TABLE.relative_to(ROOT)} differs; run python3 ci/compat_names.py")
            return 1
        return 0
    TABLE.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
