#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the publishable archive set with the candidate Services runtime verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from geonemo.reference.orchestration.agent_service.admission import (
    MAX_ARCHIVE_BYTES,
    _read_tree,
    verify_runtime_transport,
)


def verify(root, catalog, revision):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["source_revision"] != revision:
        raise ValueError("release manifest is not from this pipeline revision")
    expected = {row["name"] for row in yaml.safe_load(catalog.read_text())["agents"]}
    entries = manifest["agents"]
    if (
        not expected
        or len(entries) != len(expected)
        or {row["agent_name"] for row in entries} != expected
    ):
        raise ValueError("release manifest does not cover the complete agent catalog")
    checked = []
    for entry in entries:
        path = Path(entry["archive_path"])
        if path.parts != (".build", "exports", entry["key"] + "-runtime.tar.gz"):
            raise ValueError("unexpected runtime archive path")
        archive = root / path.name
        if archive.is_symlink() or not 0 < archive.stat().st_size <= MAX_ARCHIVE_BYTES:
            raise ValueError("missing, linked or oversized runtime archive")
        data = archive.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["archive_sha256"]:
            raise ValueError("runtime archive differs from publication manifest")
        if _read_tree(data).get("SOURCE_REVISION") != (revision + "\n").encode():
            raise ValueError("runtime archive source revision differs")
        contract = verify_runtime_transport(data)
        checked.append(
            {"name": entry["agent_name"], "sha256": entry["archive_sha256"], "contract": contract}
        )
    return {"status": "passed", "source_revision": revision, "agents": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.catalog, args.revision)))


if __name__ == "__main__":
    main()
