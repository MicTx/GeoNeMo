# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private filesystem state for host-local Sentinel collection operations.

The destination owns both the published ``source/`` tree and a private
``.sentinel/`` control directory.  Staging beneath that control
directory guarantees that publishing a completed SAFE directory is one rename
on the destination filesystem.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

STATE_SCHEMA = "geonemo-sentinel-state/v1"
PRODUCT_RECEIPT_SCHEMA = "geonemo-sentinel-product/v1"
OPERATION_RECEIPT_SCHEMA = "geonemo-sentinel-operation/v1"
CONTROL_DIRECTORY = ".sentinel"

_SAFE_SEGMENT = re.compile(r"[^A-Za-z0-9._-]+")


class StateError(RuntimeError):
    """Managed Sentinel state is missing, inconsistent, or unsafe."""


class UnsafeDestinationError(StateError):
    """A caller-supplied destination could escape the managed root."""


def canonical_json_bytes(value: Any) -> bytes:
    """Return the stable JSON bytes used for fingerprints and receipts."""

    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def fsync_directory(path: str | Path) -> None:
    """Durably persist directory entry changes on POSIX filesystems."""

    descriptor = os.open(Path(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_json(
    path: str | Path,
    value: Mapping[str, Any],
    *,
    mode: int = 0o600,
) -> None:
    """Write one JSON mapping with a unique temp file, rename, and fsync."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            os.chmod(temporary, mode)
            stream.write(canonical_json_bytes(dict(value)))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        os.chmod(target, mode)
        fsync_directory(target.parent)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StateError(f"cannot read Sentinel state: {Path(path).name}") from exc
    if not isinstance(value, dict):
        raise StateError(f"Sentinel state is not a JSON mapping: {Path(path).name}")
    return value


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative_path(value: str | os.PathLike[str]) -> Path:
    """Validate a portable, non-empty path relative to a managed root.

    Backslashes are rejected even on POSIX so a receipt cannot change meaning on
    another host.  Empty, dot, parent, absolute, NUL, and overlong components are
    rejected before any filesystem lookup occurs.
    """

    raw = os.fspath(value)
    if (
        not raw
        or "\x00" in raw
        or "\\" in raw
        or raw.startswith("/")
        or re.match(r"^[A-Za-z]:", raw)
        or len(raw.encode("utf-8")) > 4096
    ):
        raise UnsafeDestinationError("destination path must be a safe relative POSIX path")
    parts = raw.split("/")
    if any(not part or part in {".", ".."} or len(part.encode("utf-8")) > 255 for part in parts):
        raise UnsafeDestinationError("destination path contains an unsafe component")
    return Path(*parts)


def resolve_destination(root: str | Path, relative: str | os.PathLike[str]) -> Path:
    """Resolve ``relative`` beneath ``root`` while rejecting every symlink hop."""

    configured = Path(root)
    if configured.is_symlink():
        raise UnsafeDestinationError("managed destination root may not be a symbolic link")
    try:
        resolved_root = configured.resolve(strict=True)
    except OSError as exc:
        raise UnsafeDestinationError("managed destination root does not exist") from exc
    if not resolved_root.is_dir():
        raise UnsafeDestinationError("managed destination root is not a directory")

    portable = safe_relative_path(relative)
    current = resolved_root
    for part in portable.parts:
        current = current / part
        if current.is_symlink():
            raise UnsafeDestinationError("destination path may not traverse a symbolic link")
    resolved = current.resolve(strict=False)
    if resolved != resolved_root and not resolved.is_relative_to(resolved_root):
        raise UnsafeDestinationError("destination path escapes the managed root")
    return resolved


def safe_segment(value: object, *, fallback: str = "item", limit: int = 120) -> str:
    cleaned = _SAFE_SEGMENT.sub("-", str(value)).strip(".-")
    return (cleaned or fallback)[:limit]


def product_key(collection: object, provider_item_id: object) -> str:
    if not str(collection) or not str(provider_item_id):
        raise ValueError("Sentinel collection and provider item ID are required")
    return f"{collection}:{provider_item_id}"


def revision_key(collection: object, provider_item_id: object, inventory_hash: object) -> str:
    revision = str(inventory_hash)
    if not re.fullmatch(r"[0-9a-fA-F]{16,128}", revision):
        raise ValueError("Sentinel inventory hash must contain 16-128 hexadecimal characters")
    return f"{product_key(collection, provider_item_id)}:{revision.lower()}"


def asset_identity(collection: object, provider_item_id: object, asset_key: object) -> str:
    if not str(asset_key):
        raise ValueError("Sentinel asset key is required")
    return f"{product_key(collection, provider_item_id)}:{asset_key}"


def fsync_tree(path: str | Path) -> None:
    """Flush a staged regular-file tree before its publication rename."""

    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise StateError("staged SAFE must be a regular directory")
    directories: list[Path] = []
    for directory, names, files in os.walk(root, topdown=True, followlinks=False):
        current = Path(directory)
        directories.append(current)
        for name in [*names, *files]:
            item = current / name
            if item.is_symlink():
                raise StateError("staged SAFE may not contain symbolic links")
        for name in files:
            item = current / name
            if not item.is_file():
                raise StateError("staged SAFE may contain only regular files")
            descriptor = os.open(item, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    for directory in reversed(directories):
        fsync_directory(directory)


def atomic_publish_directory(staging: str | Path, destination: str | Path) -> None:
    """Publish one complete directory without replacing an existing product."""

    staged = Path(staging)
    final = Path(destination)
    if final.exists() or final.is_symlink():
        raise StateError("Sentinel SAFE destination already exists")
    final.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if staged.stat().st_dev != final.parent.stat().st_dev:
        raise StateError("Sentinel staging and destination must share a filesystem")
    fsync_tree(staged)
    os.rename(staged, final)
    fsync_directory(final.parent)


class StateStore:
    """Durable receipts and same-filesystem staging for one destination root."""

    def __init__(self, destination: str | Path) -> None:
        requested = Path(destination).expanduser()
        if requested.is_symlink():
            raise UnsafeDestinationError("managed destination may not be a symbolic link")
        requested.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.destination = requested.resolve(strict=True)
        if not self.destination.is_dir():
            raise UnsafeDestinationError("managed destination must be a directory")
        self.root = self.destination / CONTROL_DIRECTORY
        self.collection_file = self.root / "collection.json"
        self.requests = self.root / "requests"
        self.plans = self.root / "plans"
        self.items = self.root / "items"
        self.runs = self.root / "runs"
        self.staging = self.root / "staging"
        self.locks = self.root / "locks"
        self.prune_receipts = self.root / "prune-receipts"
        for path in (
            self.root,
            self.requests,
            self.plans,
            self.items,
            self.runs,
            self.locks,
            self.prune_receipts,
            self.staging,
        ):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            if path.is_symlink() or not path.is_dir():
                raise StateError("Sentinel control paths must be regular directories")
            os.chmod(path, 0o700)
        if self.collection_file.exists():
            collection = read_json(self.collection_file)
            if collection.get("schema") != STATE_SCHEMA:
                raise StateError("unsupported Sentinel collection state schema")
        else:
            atomic_write_json(
                self.collection_file,
                {
                    "schema": STATE_SCHEMA,
                    "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                },
            )

    @staticmethod
    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def destination_path(self, relative: str | os.PathLike[str]) -> Path:
        return resolve_destination(self.destination, relative)

    def owned_relative_path(
        self,
        collection: object,
        provider_item_id: object,
        *,
        acquired_at: datetime | date | str,
        inventory_hash: str,
        safe_name: object,
    ) -> Path:
        collection_name = safe_segment(collection, fallback="sentinel")
        item_name = safe_segment(provider_item_id, fallback="item")
        when = _acquisition_date(acquired_at)
        revision = str(inventory_hash).lower()
        if not re.fullmatch(r"[0-9a-f]{16,128}", revision):
            raise ValueError("Sentinel inventory hash must contain 16-128 hexadecimal characters")
        raw_name = str(safe_name)
        if raw_name.casefold().endswith(".safe"):
            raw_name = raw_name[:-5]
        name = safe_segment(raw_name, fallback="product")
        return safe_relative_path(
            f"source/{collection_name}/{when.year:04d}/{when.month:02d}/{when.day:02d}/"
            f"{item_name}/{revision}/{name}.SAFE"
        )

    def product_receipt_path(self, key: str) -> Path:
        return self.items / f"{self._digest(key)}.json"

    def read_product_receipt(self, key: str) -> dict[str, Any] | None:
        path = self.product_receipt_path(key)
        if not path.is_file():
            return None
        value = read_json(path)
        if value.get("schema") != PRODUCT_RECEIPT_SCHEMA or value.get("product_key") != key:
            raise StateError("Sentinel product receipt identity mismatch")
        return value

    def write_product_receipt(self, receipt: Mapping[str, Any]) -> Path:
        key = receipt.get("product_key")
        if not isinstance(key, str) or not key:
            raise StateError("Sentinel product receipt requires product_key")
        value = {**dict(receipt), "schema": PRODUCT_RECEIPT_SCHEMA}
        path = self.product_receipt_path(key)
        atomic_write_json(path, value)
        return path

    def iter_product_receipts(self) -> Iterator[dict[str, Any]]:
        for path in sorted(self.items.glob("*.json")):
            value = read_json(path)
            if value.get("schema") != PRODUCT_RECEIPT_SCHEMA:
                raise StateError(f"unexpected Sentinel product receipt: {path.name}")
            yield value

    def staging_path(self, key: str) -> Path:
        return self.staging / self._digest(key)

    def write_operation_receipt(self, kind: str, receipt: Mapping[str, Any]) -> Path:
        operation_id = receipt.get("operation_id")
        if not isinstance(operation_id, str) or not operation_id:
            raise StateError("Sentinel operation receipt requires operation_id")
        name = f"{safe_segment(kind)}-{safe_segment(operation_id, limit=160)}.json"
        root = self.prune_receipts if kind == "prune" else self.runs
        path = root / name
        atomic_write_json(
            path,
            {
                **dict(receipt),
                "schema": OPERATION_RECEIPT_SCHEMA,
                "kind": kind,
            },
        )
        return path

    @contextmanager
    def lock(self, name: str = "operations", *, shared: bool = False) -> Iterator[None]:
        lock_path = self.locks / f"{safe_segment(name)}.lock"
        with lock_path.open("a+b") as stream:
            os.chmod(lock_path, 0o600)
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _acquisition_date(value: datetime | date | str) -> date:
    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            try:
                return date.fromisoformat(value)
            except ValueError as exc:
                raise ValueError("Sentinel acquisition date must be ISO-8601") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).date()
    raise TypeError("Sentinel acquisition date must be a date, datetime, or ISO-8601 string")


__all__ = [
    "CONTROL_DIRECTORY",
    "OPERATION_RECEIPT_SCHEMA",
    "PRODUCT_RECEIPT_SCHEMA",
    "STATE_SCHEMA",
    "StateError",
    "StateStore",
    "UnsafeDestinationError",
    "asset_identity",
    "atomic_publish_directory",
    "atomic_write_json",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "fsync_directory",
    "fsync_tree",
    "product_key",
    "revision_key",
    "read_json",
    "resolve_destination",
    "safe_relative_path",
    "safe_segment",
    "sha256_file",
]
