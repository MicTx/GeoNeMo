# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared recovery manifest and filesystem safety helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


class RecoveryError(RuntimeError):
    """A backup, verification, or restore safety check failed."""


def require_new_or_empty_directory(path: Path) -> None:
    """Create ``path`` or reject it when it already contains state."""
    if path.exists():
        if path.is_symlink() or not path.is_dir():
            raise RecoveryError(f"destination is not a directory: {path}")
        if any(path.iterdir()):
            raise RecoveryError(f"destination must be new or empty: {path}")
    else:
        path.mkdir(parents=True, mode=0o700)
    path.chmod(0o700)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            os.chmod(temporary, 0o600)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def read_manifest(path: Path, *, kind: str) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecoveryError(f"cannot read recovery manifest: {path}") from exc
    if not isinstance(document, dict) or document.get("kind") != kind:
        raise RecoveryError(f"not a {kind} recovery manifest: {path}")
    if document.get("schema_version") != "1.0":
        raise RecoveryError("unsupported recovery manifest schema")
    return document


def manifest_file(root: Path, name: object) -> Path:
    """Resolve a manifest-owned file without allowing directory traversal."""
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise RecoveryError("recovery manifest contains an unsafe file name")
    path = root / name
    if path.is_symlink():
        raise RecoveryError("recovery manifest file may not be a symbolic link")
    return path
