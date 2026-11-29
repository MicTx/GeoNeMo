# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the Services contract against the monorepo MR base when it exists."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# The contract's path: in contracts/ since phase 2 of the restructure, in services/ before it.
BASELINE_PATHS = (b"contracts/openapi/v1.json", b"services/openapi/v1.json")


def baseline_blob(repository, tree) -> bytes:
    """The base commit's OpenAPI blob ID, from the first path that exists there."""
    for path in BASELINE_PATHS:
        try:
            return tree.lookup_path(repository.__getitem__, path)[1]
        except KeyError:
            continue
    raise ValueError("Base commit has no OpenAPI contract")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, default=Path("artifacts/migration/openapi.json"))
    parser.add_argument(
        "--baseline", type=Path, default=Path("artifacts/migration/openapi-base.json")
    )
    args = parser.parse_args()
    base = os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA")
    if not base:
        print("No MR base; generated OpenAPI equality was checked against the snapshot.")
        return
    if len(base) != 40 or any(char not in "0123456789abcdef" for char in base):
        raise ValueError("MR base must be a full commit SHA")
    # The locked Python image includes Dulwich, but no Git executable. Read the
    # existing checkout directly, as the original component baseline helper does.
    from dulwich.repo import Repo

    with Repo(str(ROOT)) as repository:
        commit = repository[base.encode("ascii")]
        tree = repository[commit.tree]
        if b"services" not in tree and b"contracts" not in tree:
            print("Initial snapshot import: target has no Services contract yet.")
            return
        data = repository[baseline_blob(repository, tree)].data
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("Base OpenAPI snapshot exceeds the size limit")
    document = json.loads(data)
    if not isinstance(document, dict) or not isinstance(document.get("paths"), dict):
        raise ValueError("Base OpenAPI snapshot is not an OpenAPI document")
    target = ROOT / args.baseline
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    subprocess.run(
        [
            sys.executable,
            "contracts/tools/check-openapi-compatibility.py",
            str(target),
            str(args.generated),
            "contracts/openapi/direct-inference-api-transition.json",
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
