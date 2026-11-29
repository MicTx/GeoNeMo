# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable private records; credential values never belong in this store."""

from __future__ import annotations

import copy
import threading
from contextlib import contextmanager


class MemoryAccessStore:
    def __init__(self):
        self.records = {}
        self._lock = threading.RLock()

    @contextmanager
    def transaction(self):
        with self._lock:
            yield self

    def get(self, kind, key):
        with self._lock:
            return copy.deepcopy(self.records.get((kind, key)))

    def put(self, kind, key, value):
        with self._lock:
            self.records[kind, key] = copy.deepcopy(value)

    def delete(self, kind, key):
        with self._lock:
            self.records.pop((kind, key), None)

    def list(self, kind):
        with self._lock:
            return [copy.deepcopy(v) for (k, _), v in self.records.items() if k == kind]

    def expired(self, kind, before, *, limit, only=None, exclude=()):
        """``(key, expires_at)`` of the kind's records that expired by then.

        At most ``limit``, the earliest expired first. ``only`` and ``exclude`` select by
        the record's own ``kind`` field, which credentials have.
        """
        with self._lock:
            rows = [
                (key, value["expires_at"])
                for (k, key), value in self.records.items()
                if k == kind
                and isinstance(value.get("expires_at"), (int, float))
                and not isinstance(value.get("expires_at"), bool)
                and value["expires_at"] <= before
                and (only is None or value.get("kind") in only)
                and value.get("kind") not in exclude
            ]
        return sorted(rows, key=lambda row: (row[1], row[0]))[:limit]

    def delete_many(self, kind, keys):
        with self._lock:
            for key in keys:
                self.records.pop((kind, key), None)


class PostgresAccessStore:
    """One serialized transaction for token consumption and credential rotation."""

    def __init__(self, database_url):
        self.database_url = database_url
        self._local = threading.local()

    @contextmanager
    def transaction(self):
        import psycopg
        from psycopg.rows import dict_row

        if getattr(self._local, "connection", None) is not None:
            yield self
            return
        with psycopg.connect(self.database_url, row_factory=dict_row) as connection:
            connection.execute("SELECT pg_advisory_xact_lock(734063095)")
            self._local.connection = connection
            try:
                yield self
            finally:
                self._local.connection = None

    def get(self, kind, key):
        with self.transaction():
            row = self._local.connection.execute(
                "SELECT record FROM geonemo_agents.access_records WHERE kind=%s AND key=%s",
                (kind, key),
            ).fetchone()
            return row["record"] if row else None

    def put(self, kind, key, value):
        from psycopg.types.json import Jsonb

        with self.transaction():
            self._local.connection.execute(
                "INSERT INTO geonemo_agents.access_records(kind,key,record) VALUES (%s,%s,%s) "
                "ON CONFLICT(kind,key) DO UPDATE SET record=EXCLUDED.record",
                (kind, key, Jsonb(value)),
            )

    def delete(self, kind, key):
        with self.transaction():
            self._local.connection.execute(
                "DELETE FROM geonemo_agents.access_records WHERE kind=%s AND key=%s", (kind, key)
            )

    def list(self, kind):
        with self.transaction():
            return [
                r["record"]
                for r in self._local.connection.execute(
                    "SELECT record FROM geonemo_agents.access_records WHERE kind=%s", (kind,)
                ).fetchall()
            ]

    def expired(self, kind, before, *, limit, only=None, exclude=()):
        """``(key, expires_at)`` of the kind's records that expired by then.

        At most ``limit``, the earliest expired first. ``only`` and ``exclude`` select by
        the record's own ``kind`` field, which credentials have.
        """
        with self.transaction():
            return [
                (r["key"], r["expires_at"])
                for r in self._local.connection.execute(
                    "SELECT key, expires_at FROM ("
                    "SELECT key, record->>'kind' AS record_kind, "
                    "CASE WHEN jsonb_typeof(record->'expires_at')='number' "
                    "THEN (record->>'expires_at')::double precision END AS expires_at "
                    "FROM geonemo_agents.access_records WHERE kind=%s) AS expired_rows "
                    "WHERE expires_at <= %s "
                    "AND (%s::text[] IS NULL OR record_kind = ANY(%s::text[])) "
                    "AND (record_kind IS NULL OR NOT record_kind = ANY(%s::text[])) "
                    "ORDER BY expires_at, key LIMIT %s",
                    (
                        kind,
                        before,
                        None if only is None else list(only),
                        None if only is None else list(only),
                        list(exclude),
                        limit,
                    ),
                ).fetchall()
            ]

    def delete_many(self, kind, keys):
        with self.transaction():
            self._local.connection.execute(
                "DELETE FROM geonemo_agents.access_records WHERE kind=%s AND key = ANY(%s)",
                (kind, list(keys)),
            )
