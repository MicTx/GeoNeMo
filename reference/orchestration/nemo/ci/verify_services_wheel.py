#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the reviewed GeoNeMo Services client wheel artifact."""

from __future__ import annotations

import argparse
import hashlib
import tomllib
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository-root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()

    expected_name = "geonemo_services_client-0.3.0-py3-none-any.whl"
    wheel = args.wheel.resolve()
    if wheel.name != expected_name or not wheel.is_file() or wheel.is_symlink():
        raise ValueError("wheel must be the reviewed GeoNeMo Services client 0.3.0 artifact")
    lock = tomllib.loads(
        (args.repository_root.resolve() / "nvidia-platform.lock.toml").read_text(
            encoding="utf-8"
        )
    )
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != lock["services_client_sha256"]:
        raise ValueError("Services client wheel digest does not match the reviewed lock")
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
