#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the exact NeMo Platform wheel used by control-plane and agent images."""

from __future__ import annotations

import argparse
import hashlib
import re
import tomllib
import zipfile
from pathlib import Path

WHEEL_NAME = re.compile(r"nemo_platform-(?P<version>[0-9A-Za-z.!+_-]+)-py3-none-any\.whl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("nvidia-platform.lock.toml"))
    return parser.parse_args()


def verify(wheel: Path, lock_path: Path) -> None:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    release = lock["platform_release"]
    expected_digest = lock["platform_wheel_sha256"]
    expected_name = f"nemo_platform-{release}-py3-none-any.whl"
    if wheel.name != expected_name or WHEEL_NAME.fullmatch(wheel.name) is None:
        raise ValueError(f"expected the reviewed Platform wheel {expected_name}")
    if not wheel.is_file() or wheel.is_symlink() or wheel.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Platform wheel must be a bounded regular file")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != expected_digest:
        raise ValueError("Platform wheel digest does not match nvidia-platform.lock.toml")
    metadata_path = f"nemo_platform-{release}.dist-info/METADATA"
    with zipfile.ZipFile(wheel) as archive:
        metadata = archive.read(metadata_path).decode("utf-8")
    if f"Name: nemo-platform\nVersion: {release}\n" not in metadata:
        raise ValueError("Platform wheel metadata does not match the reviewed release")


def main() -> int:
    args = parse_args()
    verify(args.wheel, args.lock)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
