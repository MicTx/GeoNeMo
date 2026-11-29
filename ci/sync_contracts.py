# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the contract list, contracts/copies.toml.

Each contract exists once, under contracts/, and readers use it there (phase 5, #88,
decisions P54 and P69). The list names every contract. Phase 2 kept byte-identical copies
at pre-restructure paths as [[copy]] entries; none remains, and the root test fails on one.
A copy is never written from here.

    python3 ci/sync_contracts.py   # exit 1 when a contract is missing or a copy differs

Standard library only.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = Path("contracts/copies.toml")


def sources(root: Path = ROOT) -> list[Path]:
    """Every listed contract, with or without a copy."""
    data = tomllib.loads((root / MAP).read_text(encoding="utf-8"))
    out = []
    for entry in data.get("contract", []) + data.get("copy", []):
        source = Path(entry["source"])
        if source.parts[0] != "contracts":
            raise ValueError(f"{MAP}: source {source} is not under contracts/")
        out.append(source)
    return out


def pairs(root: Path = ROOT) -> list[tuple[Path, Path]]:
    """(source, copy) for every contract that a reader still reads elsewhere."""
    data = tomllib.loads((root / MAP).read_text(encoding="utf-8"))
    sources(root)  # validates every listed source path
    return [(Path(entry["source"]), Path(entry["copy"])) for entry in data.get("copy", [])]


def drift(root: Path = ROOT) -> list[str]:
    """Listed contracts that are missing, and copies that are missing or differ."""
    problems = [
        f"missing contract {source}" for source in sources(root) if not (root / source).is_file()
    ]
    for source, copy in pairs(root):
        if not (root / copy).is_file():
            problems.append(f"missing copy {copy} of {source}")
        elif (root / source).is_file() and (root / source).read_bytes() != (
            root / copy
        ).read_bytes():
            problems.append(f"{copy} differs from {source}")
    return problems


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    problems = drift()
    if problems:
        print(
            "contracts/copies.toml: edit the source under contracts/, then copy it over:\n  "
            + "\n  ".join(problems),
            file=sys.stderr,
        )
        return 1
    copies = len(pairs())
    print(f"contracts: {len(sources())} listed, {copies} cop{'y' if copies == 1 else 'ies'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
