# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable writer-set ownership for a canonical GKB filesystem root."""

from __future__ import annotations

import fcntl
import json
import os
import re
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import local

_SAFE_WRITER_SET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_LEASE_DIRECTORY = ".writer-set"
_LEASE_FILENAME = "lease.json"
_LOCK_FILENAME = "lease.lock"


class WriterSetLeaseError(RuntimeError):
    """The canonical writer-set lease cannot be safely established."""

    retryable = False


class WriterSetConflictError(WriterSetLeaseError):
    """A different, unexpired writer set owns the canonical root."""


@dataclass(frozen=True)
class WriterSetLeaseState:
    writer_set_id: str
    acquired_at: str
    refreshed_at: str
    expires_at: str
    generation: int

    @property
    def expiration(self) -> datetime:
        return _parse_timestamp(self.expires_at)

    def is_active(self, *, now: datetime | None = None) -> bool:
        current = _normalize_time(now or datetime.now(UTC))
        return self.expiration > current


def _normalize_time(value: datetime) -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _timestamp(value: datetime) -> str:
    return _normalize_time(value).isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise WriterSetLeaseError("writer-set lease contains an invalid timestamp") from exc
    return _normalize_time(parsed)


class FilesystemWriterSetLease:
    """Coordinate processes in one writer set without a database dependency.

    The short-lived advisory lock serializes inspection and replacement of the
    durable lease document. It is not held for the lifetime of a process, so
    cooperating API and maintenance processes use the same ``writer_set_id``.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        writer_set_id: str,
        ttl_seconds: float,
        refresh_seconds: float,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not _SAFE_WRITER_SET_ID.fullmatch(writer_set_id):
            raise ValueError(
                "writer_set_id must contain only letters, digits, '.', '_' or '-'"
            )
        if not 5 <= ttl_seconds <= 3600:
            raise ValueError("writer-set lease TTL must be between 5 and 3600 seconds")
        if not 1 <= refresh_seconds < ttl_seconds:
            raise ValueError("writer-set refresh must be at least 1 second and below TTL")
        self.root = Path(root).expanduser().resolve()
        self.writer_set_id = writer_set_id
        self.ttl_seconds = float(ttl_seconds)
        self.refresh_seconds = float(refresh_seconds)
        self.clock = clock or (lambda: datetime.now(UTC))
        self._local = local()

    @property
    def directory(self) -> Path:
        return self.root / _LEASE_DIRECTORY

    @property
    def state_path(self) -> Path:
        return self.directory / _LEASE_FILENAME

    @property
    def lock_path(self) -> Path:
        return self.directory / _LOCK_FILENAME

    @classmethod
    def inspect(cls, root: str | Path) -> WriterSetLeaseState | None:
        """Read lease state without creating or modifying anything."""

        resolved = Path(root).expanduser().resolve()
        state_path = resolved / _LEASE_DIRECTORY / _LEASE_FILENAME
        lock_path = resolved / _LEASE_DIRECTORY / _LOCK_FILENAME
        if lock_path.exists():
            with lock_path.open("rb") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
                try:
                    return cls._read_state(state_path)
                finally:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        # The writer publishes with os.replace(), so a lockless read is still
        # either the complete previous document or the complete next document.
        return cls._read_state(state_path)

    @contextmanager
    def write_access(self):
        """Fence takeover for the duration of one canonical write operation."""

        depth = getattr(self._local, "depth", 0)
        if depth:
            self._local.depth = depth + 1
            try:
                state = self._read_state(self.state_path)
                if state is None or state.writer_set_id != self.writer_set_id:
                    raise WriterSetLeaseError("writer-set ownership changed unexpectedly")
                yield state
            finally:
                self._local.depth = depth
            return

        # An already initialized read-only mount can join a fresh same-set
        # lease without opening the lock inode for writing. This keeps
        # read-only health/status processes compatible with the same runtime
        # composition while still fencing any constructor-time upgrade.
        if self.lock_path.is_file():
            with self.lock_path.open("rb") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
                try:
                    now = _normalize_time(self.clock())
                    current = self._read_state(self.state_path)
                    if self._usable_without_refresh(current, now=now):
                        self._local.depth = 1
                        try:
                            yield current
                        finally:
                            self._local.depth = 0
                        return
                finally:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

        self.directory.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
            try:
                now = _normalize_time(self.clock())
                current = self._read_state(self.state_path)
                if self._usable_without_refresh(current, now=now):
                    self._local.depth = 1
                    try:
                        yield current
                    finally:
                        self._local.depth = 0
                    return
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                state = self._ensure_locked(now=_normalize_time(self.clock()))
                # Downgrading lets same-set writers operate concurrently while
                # preventing another set from taking ownership mid-operation.
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
                self._local.depth = 1
                try:
                    yield state
                finally:
                    self._local.depth = 0
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def ensure_active(self, *, force_refresh: bool = False) -> WriterSetLeaseState:
        """Acquire, refresh, or verify this writer set's exclusive lease."""

        if getattr(self._local, "depth", 0):
            current = self._read_state(self.state_path)
            if current is None or current.writer_set_id != self.writer_set_id:
                raise WriterSetLeaseError("writer-set ownership changed unexpectedly")
            return current

        self.directory.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                return self._ensure_locked(
                    now=_normalize_time(self.clock()),
                    force_refresh=force_refresh,
                )
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _usable_without_refresh(
        self,
        current: WriterSetLeaseState | None,
        *,
        now: datetime,
    ) -> bool:
        if current is None:
            return False
        if current.writer_set_id != self.writer_set_id:
            if current.is_active(now=now):
                raise WriterSetConflictError(
                    f"canonical GKB root is owned by active writer set "
                    f"{current.writer_set_id!r} until {current.expires_at}"
                )
            return False
        return current.is_active(now=now) and now < _parse_timestamp(
            current.refreshed_at
        ) + timedelta(seconds=self.refresh_seconds)

    def _ensure_locked(
        self,
        *,
        now: datetime,
        force_refresh: bool = False,
    ) -> WriterSetLeaseState:
        current = self._read_state(self.state_path)
        if (
            current is not None
            and current.writer_set_id != self.writer_set_id
            and current.is_active(now=now)
        ):
            raise WriterSetConflictError(
                f"canonical GKB root is owned by active writer set "
                f"{current.writer_set_id!r} until {current.expires_at}"
            )
        same_owner = current is not None and current.writer_set_id == self.writer_set_id
        if same_owner and not force_refresh and self._usable_without_refresh(
            current, now=now
        ):
            return current
        generation = current.generation if same_owner else (
            (current.generation + 1) if current is not None else 1
        )
        acquired_at = current.acquired_at if same_owner else _timestamp(now)
        replacement = WriterSetLeaseState(
            writer_set_id=self.writer_set_id,
            acquired_at=acquired_at,
            refreshed_at=_timestamp(now),
            expires_at=_timestamp(now + timedelta(seconds=self.ttl_seconds)),
            generation=generation,
        )
        self._write_state(replacement)
        return replacement

    @staticmethod
    def _read_state(path: Path) -> WriterSetLeaseState | None:
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            state = WriterSetLeaseState(
                writer_set_id=str(raw["writer_set_id"]),
                acquired_at=str(raw["acquired_at"]),
                refreshed_at=str(raw["refreshed_at"]),
                expires_at=str(raw["expires_at"]),
                generation=int(raw["generation"]),
            )
            if not _SAFE_WRITER_SET_ID.fullmatch(state.writer_set_id):
                raise ValueError("invalid writer_set_id")
            if state.generation < 1:
                raise ValueError("invalid generation")
            _parse_timestamp(state.acquired_at)
            _parse_timestamp(state.refreshed_at)
            _parse_timestamp(state.expires_at)
            return state
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise WriterSetLeaseError("writer-set lease is invalid; refusing writes") from exc

    def _write_state(self, state: WriterSetLeaseState) -> None:
        payload = (json.dumps(asdict(state), sort_keys=True, indent=2) + "\n").encode()
        temporary = self.directory / f".{_LEASE_FILENAME}.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.state_path)
            descriptor = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            temporary.unlink(missing_ok=True)
