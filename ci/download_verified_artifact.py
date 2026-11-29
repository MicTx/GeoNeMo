#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download one pinned HTTPS artifact atomically with size and SHA-256 checks."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen


def _matches(path: Path, *, expected_size: int, expected_sha256: str) -> bool:
    if not path.is_file() or path.is_symlink() or path.stat().st_size != expected_size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected_sha256


def download(url: str, destination: Path, *, expected_size: int, expected_sha256: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("artifact URL must be absolute HTTPS")
    if expected_size <= 0 or len(expected_sha256) != 64:
        raise ValueError("artifact size and SHA-256 must be pinned")
    int(expected_sha256, 16)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.resolve() != destination.parent.absolute():
        raise ValueError("artifact destination parent must not contain symbolic links")
    if _matches(destination, expected_size=expected_size, expected_sha256=expected_sha256):
        return
    partial = destination.with_name(f"{destination.name}.part")
    if destination.is_symlink() or partial.is_symlink():
        raise ValueError("artifact destination must not be a symbolic link")
    digest = hashlib.sha256()
    written = 0
    try:
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:  # noqa: S310
            while chunk := response.read(1024 * 1024):
                written += len(chunk)
                if written > expected_size:
                    raise ValueError("artifact exceeds its pinned size")
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if written != expected_size or digest.hexdigest() != expected_sha256:
            raise ValueError("artifact does not match its pinned size and SHA-256")
        os.replace(partial, destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("destination", type=Path)
    parser.add_argument("expected_size", type=int)
    parser.add_argument("expected_sha256")
    args = parser.parse_args()
    download(
        args.url,
        args.destination,
        expected_size=args.expected_size,
        expected_sha256=args.expected_sha256,
    )


if __name__ == "__main__":
    main()
