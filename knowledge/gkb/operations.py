# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable, filesystem-native operational journals for canonical GKB artifacts.

These journals are rebuildable operational metadata, not canonical knowledge. They
keep retry and locator lookup bounded without making PostgreSQL part of the durable
filesystem commit path.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .artifacts import ArtifactDraft, KnowledgeArtifact


class FilesystemIdempotencyConflictError(ValueError):
    """An idempotency key was reused for a different logical request."""

    retryable = False


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _append_fsync(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _json_bytes(value)
    with path.open("ab") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def draft_request_fingerprint(draft: ArtifactDraft) -> str:
    """Hash caller-controlled draft content while excluding server-generated values."""

    artifact = KnowledgeArtifact.from_draft(draft)
    metadata = dict(artifact.metadata)
    metadata.pop("artifact_id", None)
    metadata.pop("created_at", None)
    lines = artifact.markdown.splitlines()
    frontmatter_end = lines.index("---", 1)
    body = "\n".join(lines[frontmatter_end + 1 :]).strip()
    payload = {"metadata": metadata, "body": body}
    return hashlib.sha256(_json_bytes(payload)).hexdigest()


def raw_request_fingerprint(artifact: KnowledgeArtifact) -> str:
    return artifact.content_hash


@dataclass(frozen=True)
class IdempotencyReservation:
    project_id: str
    key_hash: str
    request_fingerprint: str
    artifact_id: str
    created_at: datetime
    state: str
    content_hash: str | None = None
    artifact_uri: str | None = None
    event_sequence: int = 0


class FilesystemIdempotencyJournal:
    """Append-only, 4096-shard idempotency receipts guarded by ``flock``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve() / ".operations" / "idempotency"
        self.shards = self.root / "shards"
        self.locks = self.root / "locks"
        self.shards.mkdir(parents=True, exist_ok=True)
        self.locks.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key_hash(project_id: str, idempotency_key: str) -> str:
        return hashlib.sha256(f"{project_id}\0{idempotency_key}".encode()).hexdigest()

    def _paths(self, key_hash: str) -> tuple[Path, Path]:
        shard = key_hash[:3]
        return self.shards / f"{shard}.jsonl", self.locks / f"{shard}.lock"

    @staticmethod
    def _latest(path: Path, key_hash: str) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        latest = None
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("key_hash") == key_hash:
                    latest = row
        return latest

    @staticmethod
    def _reservation(row: dict[str, Any]) -> IdempotencyReservation:
        return IdempotencyReservation(
            project_id=str(row["project_id"]),
            key_hash=str(row["key_hash"]),
            request_fingerprint=str(row["request_fingerprint"]),
            artifact_id=str(row["artifact_id"]),
            created_at=datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00")),
            state=str(row["state"]),
            content_hash=row.get("content_hash"),
            artifact_uri=row.get("artifact_uri"),
            event_sequence=int(row.get("event_sequence") or 0),
        )

    def reserve(
        self,
        *,
        project_id: str,
        idempotency_key: str,
        request_fingerprint: str,
        artifact_id: str,
        created_at: datetime,
    ) -> IdempotencyReservation:
        key_hash = self.key_hash(project_id, idempotency_key)
        shard_path, lock_path = self._paths(key_hash)
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            existing = self._latest(shard_path, key_hash)
            if existing is not None:
                if existing["request_fingerprint"] != request_fingerprint:
                    raise FilesystemIdempotencyConflictError(
                        "idempotency key was reused with different request content"
                    )
                return self._reservation(existing)
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=UTC)
            row = {
                "schema": "1.0",
                "project_id": project_id,
                "key_hash": key_hash,
                "request_fingerprint": request_fingerprint,
                "artifact_id": artifact_id,
                "created_at": created_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                "state": "reserved",
                "updated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            }
            _append_fsync(shard_path, row)
            return self._reservation(row)

    def finalize(
        self,
        reservation: IdempotencyReservation,
        *,
        content_hash: str,
        artifact_uri: str,
        event_sequence: int,
    ) -> IdempotencyReservation:
        shard_path, lock_path = self._paths(reservation.key_hash)
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            latest = self._latest(shard_path, reservation.key_hash)
            if latest is None or latest["request_fingerprint"] != reservation.request_fingerprint:
                raise FilesystemIdempotencyConflictError(
                    "idempotency reservation disappeared or changed"
                )
            row = {
                **latest,
                "state": "committed",
                "content_hash": content_hash,
                "artifact_uri": artifact_uri,
                "event_sequence": int(event_sequence),
                "updated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            }
            _append_fsync(shard_path, row)
            return self._reservation(row)

    def compact(self) -> int:
        compacted = 0
        for shard_path in sorted(self.shards.glob("*.jsonl")):
            lock_path = self.locks / f"{shard_path.stem}.lock"
            with lock_path.open("a+b") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                latest: dict[str, dict[str, Any]] = {}
                for line in shard_path.read_text(encoding="utf-8").splitlines():
                    if line:
                        row = json.loads(line)
                        latest[str(row["key_hash"])] = row
                data = b"".join(_json_bytes(latest[key]) for key in sorted(latest))
                _atomic_write(shard_path, data)
                compacted += 1
        return compacted

    def iter_committed(self):
        """Yield the latest finalized receipt from each shard for catalog rebuild."""

        for shard_path in sorted(self.shards.glob("*.jsonl")):
            latest: dict[str, dict[str, Any]] = {}
            with shard_path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        latest[str(row["key_hash"])] = row
            for key_hash in sorted(latest):
                receipt = latest[key_hash]
                if receipt.get("state") == "committed" and receipt.get("content_hash"):
                    yield self._reservation(receipt)


class FilesystemLocatorIndex:
    """A bounded, rebuildable artifact-id to local locator journal."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve() / ".operations" / "locators"
        self._cache = OrderedDict()
        self._cache_lock = threading.RLock()
        self.shards = self.root / "shards"
        self.locks = self.root / "locks"
        self.shards.mkdir(parents=True, exist_ok=True)
        self.locks.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _artifact_hash(artifact_id: str) -> str:
        return hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()

    def _paths(self, artifact_id: str) -> tuple[Path, Path]:
        shard = self._artifact_hash(artifact_id)[:3]
        return self.shards / f"{shard}.jsonl", self.locks / f"{shard}.lock"

    def record(self, artifact_id: str, artifact_uri: str, content_hash: str) -> None:
        shard_path, lock_path = self._paths(artifact_id)
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            _append_fsync(
                shard_path,
                {
                    "schema": "1.0",
                    "artifact_id": artifact_id,
                    "artifact_uri": artifact_uri,
                    "content_hash": content_hash,
                    "updated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                },
            )

    def lookup(self, artifact_id: str) -> dict[str, str] | None:
        shard_path, _ = self._paths(artifact_id)
        if not shard_path.is_file():
            return None
        info = shard_path.stat()
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        with self._cache_lock:
            prior = self._cache.get(shard_path)
            if prior and prior[0] == stamp:
                self._cache.move_to_end(shard_path)
                row = prior[1].get(artifact_id)
                return dict(row) if row else None
        rows = {}
        with shard_path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if info.st_size <= 256 * 1024 or row.get("artifact_id") == artifact_id:
                        rows[row["artifact_id"]] = row
        after = shard_path.stat()
        if stamp != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            row = rows.get(artifact_id)
            return dict(row) if row else None
        # Oversized shards still stream correctly, without retaining their contents.
        if info.st_size <= 256 * 1024:
            with self._cache_lock:
                self._cache[shard_path] = (stamp, rows)
                while len(self._cache) > 16:
                    self._cache.popitem(last=False)
        row = rows.get(artifact_id)
        return dict(row) if row else None

    def compact(self) -> int:
        compacted = 0
        for shard_path in sorted(self.shards.glob("*.jsonl")):
            lock_path = self.locks / f"{shard_path.stem}.lock"
            with lock_path.open("a+b") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                latest: dict[str, dict[str, Any]] = {}
                for line in shard_path.read_text(encoding="utf-8").splitlines():
                    if line:
                        row = json.loads(line)
                        latest[str(row["artifact_id"])] = row
                data = b"".join(_json_bytes(latest[key]) for key in sorted(latest))
                _atomic_write(shard_path, data)
                compacted += 1
        return compacted
