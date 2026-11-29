# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch the merge-request base OpenAPI snapshot through GitLab's job-token API."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from geonemo.core.openapi_baseline import read_baseline


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: fetch_openapi_baseline.py OUTPUT", file=sys.stderr)
        return 2
    content = read_baseline(
        repository_root=Path.cwd(),
        ref=os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA", ""),
    )
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
