# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable, checksum-verified visual reports included in operational GKB backups."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from geonemo.packs.maritime.vessel_detection.visual_report import (
    VesselVisualReportError,
    _sha256_file,
)


class RetainedShipAssets:
    def __init__(self, runtime: Any) -> None:
        self.guard = threading.RLock()
        self.runtime = runtime
        self.root = runtime.settings.gkb_root / ".operations" / "ship-assets"
        self.verified: dict[Path, tuple] = {}
        self.index: dict[str, tuple[str, Path]] = {}
        self.index_stamp: tuple | None = None

    def _access(self):
        repository = getattr(self.runtime, "repository", None)
        writer = getattr(repository, "writer_access", None)
        if writer is None:
            writer = getattr(getattr(self.runtime, "knowledge_sink", None), "writer_access", None)
        return writer() if writer else nullcontext()

    def directory(self, content_hash: str, revision: str) -> Path:
        identity = hashlib.sha256(f"{content_hash}:{revision}".encode()).hexdigest()
        return self.root / identity

    @staticmethod
    def _entries(directory: Path) -> list[Path]:
        entries = sorted(directory.rglob("*"))
        if directory.is_symlink() or any(path.is_symlink() for path in entries):
            raise ValueError("unsafe retained assets")
        return [path for path in entries if path.is_file()]

    @staticmethod
    def _stamp(paths):
        values = []
        for path in paths:
            if path.is_symlink():
                raise ValueError("unsafe retained assets")
            info = path.stat()
            values.append(
                (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            )
        return tuple(values)

    def verify(self, directory: Path, content_hash: str) -> dict:
        with self.guard:
            return self._verify(directory, content_hash)

    def _verify(self, directory: Path, content_hash: str) -> dict:
        try:
            prior = self.verified.get(directory)
            if prior and prior[1]["content_hash"] == content_hash:
                try:
                    if self._stamp(prior[2]) == prior[0]:
                        return copy.deepcopy(prior[1])
                except OSError:
                    pass
            paths = [directory, *sorted(directory.rglob("*"))]
            stamp = self._stamp(paths)
            files = [path for path in paths[1:] if path.is_file()]
            manifest = json.loads((directory / ".retained.json").read_text())
            if manifest["content_hash"] != content_hash or manifest["schema"] != "ship-assets/v1":
                raise ValueError("retained identity mismatch")
            expected = manifest["files"]
            actual = {p.relative_to(directory).as_posix() for p in files} - {".retained.json"}
            if actual != set(expected):
                raise ValueError("retained resource inventory mismatch")
            for name, declaration in expected.items():
                path = directory / name
                if path.stat().st_size != declaration["bytes"] or (
                    _sha256_file(path) != declaration["sha256"]
                ):
                    raise ValueError("retained resource checksum mismatch")
            if self._stamp(paths) != stamp:
                raise ValueError("retained resources changed during verification")
            if len(self.verified) >= 64:
                self.verified.clear()
            self.verified[directory] = (stamp, manifest, paths)
            return copy.deepcopy(manifest)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.verified.pop(directory, None)
            raise VesselVisualReportError(
                "RETAINED_ASSETS_INVALID", "retained report failed verification", retryable=True
            ) from exc

    def find(self, content_hash: str) -> tuple[str, Path] | None:
        if not self.root.is_dir():
            return None
        if self.root.is_symlink():
            raise VesselVisualReportError("RETAINED_ASSETS_INVALID", "retained store is unsafe")
        info = self.root.stat()
        stamp = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
        if stamp != self.index_stamp:
            index = {}
            for path in sorted(self.root.iterdir()):
                if not path.is_dir() or path.name.startswith("."):
                    continue
                try:
                    manifest = json.loads((path / ".retained.json").read_text())
                    index[manifest["content_hash"]] = (manifest["renderer_revision"], path)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            self.index, self.index_stamp = index, stamp
        found = self.index.get(content_hash)
        if found is not None:
            self.verify(found[1], content_hash)
        return found

    def retain(self, artifact: Any, revision: str, cache: Path) -> Path:
        import fcntl

        with self._access():
            if self.root.parent.is_symlink() or self.root.is_symlink():
                raise VesselVisualReportError("RETAINED_ASSETS_INVALID", "retained store is unsafe")
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self.root.is_symlink():
                raise VesselVisualReportError("RETAINED_ASSETS_INVALID", "retained store is unsafe")
            # Quota checks and promotion share one host-local lock across workflows.
            with (self.root / ".lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                target = self.directory(artifact.content_hash, revision)
                if target.exists():
                    self.verify(target, artifact.content_hash)
                    return target
                files = self._entries(cache)
                original = {
                    p.relative_to(cache).as_posix(): {
                        "bytes": p.stat().st_size,
                        "sha256": _sha256_file(p),
                    }
                    for p in files
                }
                required = sum(p.stat().st_size for p in files)
                used = sum(p.stat().st_size for p in self._entries(self.root))
                settings = self.runtime.settings
                quota = getattr(settings, "vessel_report_retained_max_bytes", 50 * 1024**3)
                reserve = getattr(settings, "vessel_report_retained_min_free_bytes", 1024**3)
                if (
                    used + required > quota
                    or shutil.disk_usage(self.root).free < required + reserve
                ):
                    raise VesselVisualReportError(
                        "REPORT_STORAGE_FULL", "retained report storage is full", retryable=True
                    )
                with tempfile.TemporaryDirectory(prefix=".promotion-", dir=self.root) as scratch:
                    staged = Path(scratch) / "report"
                    shutil.copytree(cache, staged)
                    inventory = {
                        p.relative_to(staged).as_posix(): {
                            "bytes": p.stat().st_size,
                            "sha256": _sha256_file(p),
                        }
                        for p in self._entries(staged)
                    }
                    if inventory != original:
                        raise VesselVisualReportError(
                            "RETAINED_ASSETS_INVALID",
                            "report changed during promotion",
                            retryable=True,
                        )
                    manifest = {
                        "schema": "ship-assets/v1",
                        "artifact_id": artifact.artifact_id,
                        "content_hash": artifact.content_hash,
                        "renderer_revision": revision,
                        "files": inventory,
                    }
                    (staged / ".retained.json").write_text(json.dumps(manifest, sort_keys=True))
                    retained_size = sum(p.stat().st_size for p in self._entries(staged))
                    if used + retained_size > quota:
                        raise VesselVisualReportError(
                            "REPORT_STORAGE_FULL", "retained report storage is full", retryable=True
                        )
                    self.verify(staged, artifact.content_hash)
                    # Flush every resource before the only visibility-changing operation.
                    for path in self._entries(staged):
                        with path.open("rb") as stream:
                            os.fsync(stream.fileno())
                    for directory in [
                        *sorted((p for p in staged.rglob("*") if p.is_dir()), reverse=True),
                        staged,
                    ]:
                        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                        try:
                            os.fsync(descriptor)
                        finally:
                            os.close(descriptor)
                    os.replace(staged, target)
                    descriptor = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
                self.verify(target, artifact.content_hash)
                return target


def verify_retained(gkb_root: Path) -> None:
    """Check every retained report against its manifest, for GKB backup and restore."""
    retained = RetainedShipAssets(SimpleNamespace(settings=SimpleNamespace(gkb_root=gkb_root)))
    if retained.root.is_symlink():
        raise ValueError("unsafe retained assets")
    if retained.root.is_dir():
        for directory in retained.root.iterdir():
            if directory.is_dir() and not directory.name.startswith("."):
                manifest = json.loads((directory / ".retained.json").read_text())
                retained.verify(directory, manifest["content_hash"])


def backup_skips(parts: tuple[str, ...]) -> bool:
    """Backups leave out lock files and unfinished promotions."""
    return parts[-1] == ".lock" or any(part.startswith(".promotion-") for part in parts[:-1])
