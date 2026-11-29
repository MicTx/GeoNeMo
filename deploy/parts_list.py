# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a deployment's parts list on a host without PyYAML (decision P137).

The deploy scripts run with the host's Python, which has no YAML library, so this reads
the plain subset of YAML that the parts lists use: comments, ``key: value`` pairs, the
``parts`` list of mappings (one key per line, or one-line ``- {key: value, ...}``) with
flow lists such as ``services: [a, b]``, and the ``providers`` mapping.
``ci/check_parts.py`` checks that it reads every ``deploy/*/parts.yaml`` exactly as PyYAML
does.

    python3 deploy/parts_list.py skills deploy/production/parts.yaml
        # "<name> <skills folder>" for each part with skills

Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_PAIR = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):(?:\s+(.*))?$")


def _value(raw: str):
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        return [item.strip() for item in raw[1:-1].split(",") if item.strip()]
    if raw in ("", "null", "~"):
        return None
    if raw in ("true", "false"):
        return raw == "true"
    return raw


def _items(body: str) -> list[str]:
    """The comma-separated items of a one-line mapping, keeping flow lists whole."""
    items, depth, start = [], 0, 0
    for index, character in enumerate(body):
        if character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
        elif character == "," and depth == 0:
            items.append(body[start:index])
            start = index + 1
    items.append(body[start:])
    return items


def parse(text: str) -> dict:
    """The parts list in ``text``; ValueError for anything outside the supported subset."""
    document: dict = {}
    section = None
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.split(" #", 1)[0].rstrip() if not line.lstrip().startswith("#") else ""
        if not stripped:
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        body = stripped.strip()
        if indent == 0:
            match = _PAIR.match(body)
            if not match:
                raise ValueError(f"line {number}: expected key: value")
            key, value = match.group(1), match.group(2)
            if value is None:
                section = key
                document[key] = [] if key == "parts" else {}
            else:
                section = None
                document[key] = _value(value)
        elif section == "parts" and indent == 2 and body.startswith("- {") and body.endswith("}"):
            # A one-line entry, such as - {name: sentinel, module: pkg.sentinel.part}.
            entry = {}
            for item in _items(body[3:-1]):
                match = _PAIR.match(item.strip())
                if not match or match.group(2) is None:
                    raise ValueError(f"line {number}: expected - {{key: value, ...}}")
                entry[match.group(1)] = _value(match.group(2))
            document["parts"].append(entry)
        elif section == "parts" and indent == 2 and body.startswith("- "):
            match = _PAIR.match(body[2:].strip())
            if not match or match.group(2) is None:
                raise ValueError(f"line {number}: expected - key: value")
            document["parts"].append({match.group(1): _value(match.group(2))})
        elif section == "parts" and indent == 4 and document["parts"]:
            match = _PAIR.match(body)
            if not match or match.group(2) is None:
                raise ValueError(f"line {number}: expected key: value")
            document["parts"][-1][match.group(1)] = _value(match.group(2))
        elif section == "providers" and indent == 2:
            match = _PAIR.match(body)
            if not match or match.group(2) is None:
                raise ValueError(f"line {number}: expected key: value")
            document["providers"][match.group(1)] = _value(match.group(2))
        else:
            raise ValueError(f"line {number}: unsupported parts list syntax")
    return document


def load(path: Path) -> dict:
    return parse(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "skills":
        print("usage: parts_list.py skills PARTS_FILE", file=sys.stderr)
        return 2
    document = load(Path(argv[1]))
    lines = [
        f"{part['name']} {part['skills']}"
        for part in document.get("parts") or ()
        if part.get("skills")
    ]
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
