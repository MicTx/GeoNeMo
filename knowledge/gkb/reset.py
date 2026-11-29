# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guarded clean-slate reset for the artifact-only GKB."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path

from .catalog import PostgresArtifactCatalog
from .repository import (
    ROOT_SENTINEL,
    ROOT_SENTINEL_CONTENT,
    FilesystemKnowledgeRepository,
    UnsafeRepositoryPathError,
)

CONFIRMATION = "DISCARD-ALL-GKB-DATA"
CONTAINER_GKB_ROOT = Path("/gkb")


@dataclass(frozen=True)
class ResetResult:
    root: str
    database_reset: bool
    filesystem_entries_removed: int


def _is_narrow_reset_root(resolved: Path) -> bool:
    """Accept normal nested roots plus the dedicated production container mount."""

    return len(resolved.parts) >= 3 or resolved == CONTAINER_GKB_ROOT


def validate_reset_root(root: str | Path) -> Path:
    """Resolve an initialized GKB root and reject broad or ambiguous targets."""

    raw = Path(root).expanduser()
    if raw.is_symlink():
        raise UnsafeRepositoryPathError("refusing to reset a symlinked GKB root")
    try:
        resolved = raw.resolve(strict=True)
    except FileNotFoundError as exc:
        raise UnsafeRepositoryPathError(
            f"refusing uninitialized GKB root without a valid {ROOT_SENTINEL}: {raw}"
        ) from exc
    forbidden = {
        Path("/").resolve(),
        Path.home().resolve(),
        Path.cwd().resolve(),
    }
    if resolved in forbidden or not _is_narrow_reset_root(resolved):
        raise UnsafeRepositoryPathError(f"refusing unsafe GKB reset root: {resolved}")
    sentinel = resolved / ROOT_SENTINEL
    if (
        not sentinel.is_file()
        or sentinel.is_symlink()
        or sentinel.read_text(encoding="utf-8") != ROOT_SENTINEL_CONTENT
    ):
        raise UnsafeRepositoryPathError(
            f"refusing uninitialized GKB root without a valid {ROOT_SENTINEL}: {resolved}"
        )
    return resolved


def reset_gkb(
    root: str | Path,
    database_url: str,
    *,
    confirmation: str,
    catalog: PostgresArtifactCatalog | None = None,
    repository_factory: Callable[[Path], object] | None = None,
    writer_access: Callable[[], AbstractContextManager[object]] | None = None,
) -> ResetResult:
    """Delete all GKB state without touching any non-GKB service data."""

    if confirmation != CONFIRMATION:
        raise ValueError(f"confirmation must exactly equal {CONFIRMATION!r}")
    access = writer_access() if writer_access is not None else nullcontext()
    with access:
        resolved = validate_reset_root(root)
        removed = 0
        for child in list(resolved.iterdir()):
            # The lease directory and its locked inode are the active fence.
            # Removing them would let a competitor create a second lock domain
            # while this destructive operation is still in progress.
            if child.name in {ROOT_SENTINEL, ".writer-set"}:
                continue
            if child.is_symlink():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed += 1
        descriptor = os.open(resolved, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        catalog = catalog or PostgresArtifactCatalog(database_url)
        catalog.reset_all_gkb_state()
        if repository_factory is None:
            FilesystemKnowledgeRepository(resolved, writer_access=writer_access)
        else:
            repository_factory(resolved)
    return ResetResult(
        root=str(resolved),
        database_reset=True,
        filesystem_entries_removed=removed,
    )
