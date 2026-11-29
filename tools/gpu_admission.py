# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable GPU admission decisions, serialized across controller processes.

This module uses only the standard library so the pinned Platform image can run
exactly the same policy as the service. The database remains private to Platform.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class GpuPolicyConflict(RuntimeError):
    """The caller edited an obsolete policy revision or reused a request ID."""


class GpuUnavailable(RuntimeError):
    """The selected device cannot admit new work."""


class GpuAdmissionStore:
    def __init__(self, path: str | Path):
        self.path = str(path)

    @contextmanager
    def transaction(self):
        connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA busy_timeout=10000")
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self, selected: list[str]):
        if len(selected) != len(set(selected)) or any(
            not isinstance(value, str) or not value.startswith("GPU-") or len(value) > 128
            for value in selected
        ):
            raise ValueError("launch pool must contain unique physical GPU UUIDs")
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY, revision INTEGER)"
            )
            initialized = db.execute("SELECT revision FROM policy WHERE id=1").fetchone()
            db.execute("INSERT OR IGNORE INTO policy VALUES (1, 1)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS devices "
                "(uuid TEXT PRIMARY KEY, selected INTEGER, enabled INTEGER)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, uuid TEXT, "
                "started_at REAL, finished_at REAL, metadata TEXT, outcome TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS audit (revision INTEGER PRIMARY KEY, "
                "occurred_at REAL, actor TEXT, uuid TEXT, enabled INTEGER, before_enabled INTEGER)"
            )
            old = {row[0] for row in db.execute("SELECT uuid FROM devices WHERE selected=1")}
            for uuid in selected:
                db.execute("INSERT OR IGNORE INTO devices VALUES (?, 1, 1)", (uuid,))
            db.execute("UPDATE devices SET selected=0")
            for uuid in selected:
                db.execute("UPDATE devices SET selected=1 WHERE uuid=?", (uuid,))
            if initialized is not None and old != set(selected):
                db.execute("UPDATE policy SET revision=revision+1 WHERE id=1")
                revision = db.execute("SELECT revision FROM policy WHERE id=1").fetchone()[0]
                db.execute(
                    "INSERT INTO audit VALUES (?, ?, 'launch', '*', NULL, NULL)",
                    (revision, time.time()),
                )

    @staticmethod
    def policy_in(db):
        return {
            "revision": db.execute("SELECT revision FROM policy WHERE id=1").fetchone()[0],
            "devices": [dict(row) for row in db.execute("SELECT * FROM devices ORDER BY uuid")],
        }

    def policy(self):
        with self.transaction() as db:
            return self.policy_in(db)

    @staticmethod
    def require_enabled(db, uuid):
        row = db.execute("SELECT selected, enabled FROM devices WHERE uuid=?", (uuid,)).fetchone()
        if not row or not row["selected"] or not row["enabled"]:
            raise GpuUnavailable("GPU is outside the enabled production pool")

    def set_enabled(self, uuid: str, enabled: bool, revision: int, actor: str):
        with self.transaction() as db:
            current = self.policy_in(db)
            if current["revision"] != revision:
                raise GpuPolicyConflict("GPU policy changed; refresh before editing")
            row = db.execute(
                "SELECT selected, enabled FROM devices WHERE uuid=?", (uuid,)
            ).fetchone()
            if not row or not row["selected"]:
                raise GpuUnavailable("GPU is outside the launch pool")
            if bool(row["enabled"]) != enabled:
                db.execute("UPDATE devices SET enabled=? WHERE uuid=?", (int(enabled), uuid))
                db.execute("UPDATE policy SET revision=revision+1 WHERE id=1")
                db.execute(
                    "INSERT INTO audit VALUES (?, ?, ?, ?, ?, ?)",
                    (revision + 1, time.time(), actor[:128], uuid, int(enabled), row["enabled"]),
                )
            self.prune_in(db)
            return self.policy_in(db)

    @staticmethod
    def admit_in(db, uuid, request_id, metadata, *, already_allocated=False):
        encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        if not request_id or len(request_id) > 256 or len(encoded) > 4096:
            raise ValueError("GPU request identity or metadata is too large")
        existing = db.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone()
        if existing:
            if (
                existing["uuid"] != uuid
                or existing["metadata"] != encoded
                or existing["finished_at"]
            ):
                raise GpuPolicyConflict("GPU request identity already used")
            # An already admitted operation may finish after disablement.
            return dict(existing)
        if not already_allocated:
            GpuAdmissionStore.require_enabled(db, uuid)
        if (
            db.execute("SELECT count(*) FROM requests WHERE finished_at IS NULL").fetchone()[0]
            >= 4096
        ):
            raise GpuUnavailable("GPU admission capacity is exhausted")
        now = time.time()
        db.execute(
            "INSERT INTO requests VALUES (?, ?, ?, NULL, ?, NULL)",
            (request_id, uuid, now, encoded),
        )
        return dict(db.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone())

    def admit(self, uuid, request_id, metadata):
        with self.transaction() as db:
            return self.admit_in(db, uuid, request_id, metadata)

    def finish(self, request_id, outcome="completed"):
        with self.transaction() as db:
            db.execute(
                "UPDATE requests SET finished_at=?, outcome=? WHERE id=? AND finished_at IS NULL",
                (time.time(), outcome[:64], request_id),
            )
            self.prune_in(db)

    @staticmethod
    def prune_in(db):
        # Active work is never aged out; uncertainty cannot silently release a GPU.
        cutoff = time.time() - 7 * 86400
        db.execute(
            "DELETE FROM requests WHERE finished_at IS NOT NULL AND (finished_at < ? OR id NOT IN "
            "(SELECT id FROM requests WHERE finished_at IS NOT NULL "
            "ORDER BY finished_at DESC LIMIT 10000))",
            (cutoff,),
        )
        db.execute(
            "DELETE FROM audit WHERE occurred_at < ? OR revision NOT IN "
            "(SELECT revision FROM audit ORDER BY revision DESC LIMIT 10000)",
            (cutoff,),
        )

    def history(self, *, limit=100):
        with self.transaction() as db:
            self.prune_in(db)
            rows = db.execute(
                "SELECT * FROM requests ORDER BY started_at DESC LIMIT ?", (min(limit, 500),)
            )
            return [{**dict(row), "metadata": json.loads(row["metadata"])} for row in rows]

    def active(self):
        with self.transaction() as db:
            return [
                {**dict(row), "metadata": json.loads(row["metadata"])}
                for row in db.execute("SELECT * FROM requests WHERE finished_at IS NULL")
            ]

    def audit(self):
        with self.transaction() as db:
            self.prune_in(db)
            return [
                dict(row)
                for row in db.execute("SELECT * FROM audit ORDER BY revision DESC LIMIT 100")
            ]

    def annotate_allocation(self, request_id, metadata):
        with self.transaction() as db:
            row = db.execute("SELECT metadata FROM requests WHERE id=?", (request_id,)).fetchone()
            if row:
                original = json.loads(row[0])
                if original.get("kind") == "allocation":
                    db.execute(
                        "UPDATE requests SET metadata=? WHERE id=?",
                        (
                            json.dumps(
                                {**original, **metadata}, sort_keys=True, separators=(",", ":")
                            ),
                            request_id,
                        ),
                    )
