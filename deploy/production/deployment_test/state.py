# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private, transactional intent/receipt journal and immutable run identity."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import stat
import threading
from datetime import UTC, datetime
from pathlib import Path


class CheckFailed(Exception):
    """A bounded, public check code; never wraps provider/HTTP exception text."""


class Incomplete(Exception):
    """An unresolved operation or an assertion not demonstrated by evidence."""


class AbortRun(Incomplete):
    """Workload ceiling or operational stop rule reached."""


def utc():
    return datetime.now(UTC).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sanitize(value):
    """Discard secret-bearing fields even from private server receipts."""
    if isinstance(value, dict):
        return {
            k: sanitize(v)
            for k, v in value.items()
            if (
                k in {"input_tokens", "output_tokens", "total_tokens", "token_env", "mcp_token_env"}
                or not any(
                    part in k.casefold()
                    for part in (
                        "token",
                        "credential",
                        "password",
                        "api_key",
                        "authorization",
                        "secret",
                    )
                )
            )
            and k not in {"error", "stderr", "logs", "provider_payload"}
        }
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    return value


def private_file(path: Path, content: str):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as destination:
        os.fchmod(destination.fileno(), 0o600)
        destination.write(content)


def private_json(path: Path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor) as source:
        status = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(status.st_mode)
            or status.st_uid != os.getuid()
            or status.st_mode & 0o077
        ):
            raise ValueError("unsafe private JSON file")
        return json.load(source)


class Ledger:
    def __init__(self, root: Path, *, create=False):
        self.root = root.absolute()
        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        status = self.root.lstat()
        if (
            not stat.S_ISDIR(status.st_mode)
            or status.st_uid != os.getuid()
            or status.st_mode & 0o077
        ):
            raise ValueError("run directory must be owned by you, real, and mode 0700")
        self._lock_fd = os.open(
            self.root / "run.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self._lock_fd)
            raise ValueError("another process owns this run") from None
        database = self.root / "ledger.sqlite3"
        if database.exists() or database.is_symlink():
            file_status = database.lstat()
            if (
                not stat.S_ISREG(file_status.st_mode)
                or file_status.st_uid != os.getuid()
                or file_status.st_mode & 0o077
            ):
                self.close()
                raise ValueError("unsafe ledger file")
        else:
            os.close(os.open(database, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        self.db = sqlite3.connect(database, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.mutex = threading.RLock()
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS operations(
                key TEXT PRIMARY KEY, kind TEXT NOT NULL, request TEXT NOT NULL,
                digest TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
                response TEXT, resource_id TEXT);
            CREATE TABLE IF NOT EXISTS resources(
                kind TEXT NOT NULL, id TEXT NOT NULL, operation_key TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active', PRIMARY KEY(kind,id));
            CREATE TABLE IF NOT EXISTS events(
                sequence INTEGER PRIMARY KEY, time TEXT NOT NULL, kind TEXT NOT NULL,
                value TEXT NOT NULL);
        """)

    def close(self):
        if hasattr(self, "db"):
            self.db.close()
        if getattr(self, "_lock_fd", None) is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def meta(self, key, default=None):
        with self.mutex:
            row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else default

    def save(self, key, value):
        with self.mutex, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO meta VALUES(?,?)", (key, json.dumps(sanitize(value)))
            )

    def event(self, kind, value):
        with self.mutex, self.db:
            self.db.execute(
                "INSERT INTO events(time,kind,value) VALUES(?,?,?)",
                (utc(), kind, json.dumps(sanitize(value))),
            )

    def events(self, kind=None):
        with self.mutex:
            rows = self.db.execute(
                "SELECT time,kind,value FROM events "
                + ("WHERE kind=? " if kind else "")
                + "ORDER BY sequence",
                (kind,) if kind else (),
            ).fetchall()
            return [{"time": r[0], "kind": r[1], **json.loads(r[2])} for r in rows]

    def operation(self, key):
        with self.mutex:
            row = self.db.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone()
            if not row:
                return None
            value = dict(row)
            for name in ("request", "response"):
                value[name] = json.loads(value[name]) if value[name] else None
            return value

    def intent(self, key, kind, request, *, maximum):
        with self.mutex, self.db:
            existing = self.operation(key)
            if existing:
                if existing["digest"] != digest(request) or existing["kind"] != kind:
                    raise CheckFailed("operation_request_changed")
                return existing
            count = self.db.execute(
                "SELECT count(*) FROM operations WHERE kind=?", (kind,)
            ).fetchone()[0]
            if count >= maximum:
                raise AbortRun("workload_budget_" + kind)
            self.db.execute(
                "INSERT INTO operations VALUES(?,?,?,?,?,?,NULL,NULL)",
                (key, kind, json.dumps(sanitize(request)), digest(request), "pending", utc()),
            )
            return self.operation(key)

    def receipt(self, key, response, *, resource_id=None):
        with self.mutex, self.db:
            row = self.operation(key)
            self.db.execute(
                "UPDATE operations SET status='complete',response=?,resource_id=? WHERE key=?",
                (json.dumps(sanitize(response)), resource_id, key),
            )
            if resource_id:
                self.db.execute(
                    "INSERT OR IGNORE INTO resources(kind,id,operation_key) VALUES(?,?,?)",
                    (row["kind"], resource_id, key),
                )

    def uncertain(self, key):
        with self.mutex, self.db:
            self.db.execute("UPDATE operations SET status='uncertain' WHERE key=?", (key,))

    def rejected(self, key, status):
        with self.mutex, self.db:
            self.db.execute(
                "UPDATE operations SET status='rejected',response=? WHERE key=?",
                (json.dumps({"http_status": status}), key),
            )

    def absent(self, key, code):
        with self.mutex, self.db:
            self.db.execute(
                "UPDATE operations SET status='absent',response=? WHERE key=?",
                (json.dumps({"code": code}), key),
            )

    def unresolved(self):
        with self.mutex:
            return [
                dict(row)
                for row in self.db.execute(
                    "SELECT key,kind,status,created_at FROM operations "
                    "WHERE status IN ('pending','uncertain')"
                ).fetchall()
            ]

    def resources(self, *, active_only=False):
        with self.mutex:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT * FROM resources" + (" WHERE status='active'" if active_only else "")
                ).fetchall()
            ]

    def resource_status(self, kind, identifier, status):
        with self.mutex, self.db:
            self.db.execute(
                "UPDATE resources SET status=? WHERE kind=? AND id=?", (status, kind, identifier)
            )

    def track_resource(self, kind, identifier, origin):
        """Record a server-validated resource created by one of our agent tasks."""
        with self.mutex, self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO resources(kind,id,operation_key) VALUES(?,?,?)",
                (kind, identifier, origin),
            )
