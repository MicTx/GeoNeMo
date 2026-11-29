#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that each packaged role reuses the exact runtime layers and size budget."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

MAX_IMAGE_BYTES = 1200 * 1024 * 1024
MAX_ROLE_BYTES = 64 * 1024 * 1024


def inspect_image(reference: str) -> dict[str, Any]:
    result = subprocess.run(
        ["docker", "image", "inspect", reference], check=False, capture_output=True, text=True
    )
    if result.returncode:
        raise ValueError(f"cannot inspect image {reference}: {result.stderr.strip()}")
    return json.loads(result.stdout)[0]


def verify_image(base: dict[str, Any], image: dict[str, Any], reference: str) -> dict[str, Any]:
    base_layers = base["RootFS"]["Layers"]
    if image["RootFS"]["Layers"][: len(base_layers)] != base_layers:
        raise ValueError("role image does not reuse the shared runtime layers")
    if image["Config"]["Labels"].get("com.geonemo.agent.runtime-image") != reference:
        raise ValueError("role image runtime digest does not match the supplied base")
    size, role_bytes = image["Size"], image["Size"] - base["Size"]
    if size > MAX_IMAGE_BYTES or role_bytes > MAX_ROLE_BYTES:
        raise ValueError(f"agent size budget exceeded: image={size}, role={role_bytes}")
    return {
        "runtime_image": reference,
        "runtime_bytes": base["Size"],
        "image_bytes": size,
        "role_bytes": role_bytes,
        "shared_layer_count": len(base_layers),
        "max_image_bytes": MAX_IMAGE_BYTES,
        "max_role_bytes": MAX_ROLE_BYTES,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify_image(inspect_image(args.base), inspect_image(args.image), args.base)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
