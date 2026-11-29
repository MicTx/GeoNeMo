# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small transactional registry; PostgreSQL owns production state, memory is offline only."""

from __future__ import annotations

import copy
import hashlib
import threading
from contextlib import contextmanager

from .timing import measure

_WORKSPACE_RECORDS = {
    ("serving", "root"): "serving",
    ("dataset", "binding"): "binding",
    ("dataset", "visibility"): "visibility",
    ("maintenance", "policy"): "policy",
    ("maintenance", "scan"): "scan",
    ("metadata", "display"): "display",
}


class MemoryRegistry:
    def __init__(self):
        self.records = {}
        self._guard = threading.RLock()

    @contextmanager
    def exclusive(self, corpus_id):
        # Offline implementation; the production lock is scoped to one corpus.
        if not self._guard.acquire(blocking=False):
            raise RuntimeError("dataset operation is already running")
        try:
            yield
        finally:
            self._guard.release()

    @contextmanager
    def transaction(self, corpus_id):
        with self._guard:
            before = copy.deepcopy(self.records)
            try:
                yield self
            except BaseException:
                self.records = before
                raise

    def get(self, corpus_id, kind, key):
        return copy.deepcopy(self.records.get((corpus_id, kind, key)))

    def read_many(self, corpus_id, kind, keys):
        """Read one bounded receipt batch without entering a writer transaction."""
        keys = tuple(dict.fromkeys(keys))
        if len(keys) > 1000:
            raise ValueError("registry read exceeds its receipt budget")
        with self._guard, measure("registry"):
            return {
                key: self.get(corpus_id, kind, key)
                for key in keys
                if (corpus_id, kind, key) in self.records
            }

    def put(self, corpus_id, kind, key, value):
        self.records[corpus_id, kind, key] = copy.deepcopy(value)

    def delete(self, corpus_id, kind, key):
        self.records.pop((corpus_id, kind, key), None)

    def corpora(self, *, after="", limit=51, source_key=None):
        if not 1 <= limit <= 1000:
            raise ValueError("invalid corpus page budget")
        with self._guard:
            values = [
                value
                for (corpus, kind, _), value in self.records.items()
                if kind == "corpus"
                and corpus > after
                and (
                    source_key is None
                    or self.records.get((corpus, "source", source_key), {}).get("eligible", False)
                )
            ]
            return copy.deepcopy(sorted(values, key=lambda value: value["id"])[:limit])

    def artifacts(self, corpus_id, source, *, after="", limit=51, space_id=None):
        from dataclasses import asdict

        if not 1 <= limit <= 1000:
            raise ValueError("invalid artifact page budget")
        values = [
            (key, value)
            for (corpus, kind, key), value in self.records.items()
            if corpus == corpus_id
            and kind == "artifact"
            and key > after
            and (space_id is None or value["space_id"] == space_id)
            and (source is None or value["representation"]["source"] == asdict(source))
        ]
        return copy.deepcopy(sorted(values)[:limit])

    def job_counts(self, corpus_id, owner_id):
        counts = {}
        for (corpus, kind, _), row in self.records.items():
            if corpus == corpus_id and kind == "job" and row["request"]["owner_id"] == owner_id:
                counts[row["state"]] = counts.get(row["state"], 0) + 1
        return counts

    def workspace_inventory(self, owner_id, *, limit=1000):
        """A detached compact snapshot, including one overflow sentinel corpus."""
        if not 1 <= limit <= 1000:
            raise ValueError("invalid workspace inventory budget")
        with self._guard:
            corpora = self.corpora(limit=limit)
            if len(corpora) == limit:
                corpora += self.corpora(after=corpora[-1]["id"], limit=1)
            rows = {c["id"]: ({"corpus": c}, {}) for c in corpora}
            for (corpus_id, kind, key), value in self.records.items():
                if corpus_id not in rows:
                    continue
                records, jobs = rows[corpus_id]
                if name := _WORKSPACE_RECORDS.get((kind, key)):
                    records[name] = copy.deepcopy(value)
                elif kind == "job" and value["request"]["owner_id"] == owner_id:
                    jobs[value["state"]] = jobs.get(value["state"], 0) + 1
            return [(identifier, records, jobs) for identifier, (records, jobs) in rows.items()]

    def runnable(self, *, now, limit=32):
        if not 1 <= limit <= 256:
            raise ValueError("runnable page exceeds worker budget")
        with self._guard:
            jobs = [
                row
                for (_, kind, _), row in self.records.items()
                if kind == "job"
                and row.get("next_attempt_at", 0) <= now
                and (
                    row["state"] == "queued"
                    or (row["state"] == "running" and row["lease_until"] <= now)
                )
            ]
            return copy.deepcopy(
                sorted(
                    jobs,
                    key=lambda row: (row.get("last_dispatched", 0), row["corpus_id"], row["id"]),
                )[:limit]
            )

    def page(self, corpus_id, kind, *, after="", limit=256):
        if not 1 <= limit <= 1000:
            raise ValueError("registry page limit must be between 1 and 1000")
        keys = sorted(
            key
            for corpus, category, key in self.records
            if corpus == corpus_id and category == kind and key > after
        )[:limit]
        return [(key, self.get(corpus_id, kind, key)) for key in keys]

    def pending_outbox(self, corpus_id, *, after="", limit=256):
        if not 1 <= limit <= 256:
            raise ValueError("invalid outbox page budget")
        keys = sorted(
            key
            for (corpus, kind, key), value in self.records.items()
            if corpus == corpus_id
            and kind == "outbox"
            and key > after
            and value["state"] == "pending"
        )[:limit]
        return [(key, self.get(corpus_id, "outbox", key)) for key in keys]


class PostgresRegistry:
    """Transactions serialize a corpus, never all corpora or external worker calls.

    Schema creation is an explicit host-local migration. Runtime startup never
    creates tables. Corpus get/put/page methods require their writer transaction;
    bounded immutable receipt reads use ``read_many`` without a writer lock.
    """

    def __init__(self, database_url):
        self.database_url = database_url
        self._local = threading.local()

    @contextmanager
    def exclusive(self, corpus_id):
        """Session lock for one host-local dataset operation, without a long transaction.

        Closing the dedicated connection releases the lock after interruption. Public
        readers and ordinary registry transactions continue while Milvus is working.
        """
        import psycopg

        lock = int.from_bytes(
            hashlib.sha256(("dataset-operation:" + corpus_id).encode()).digest()[:8],
            "big",
            signed=True,
        )
        with psycopg.connect(self.database_url, autocommit=True) as conn:
            if not conn.execute("SELECT pg_try_advisory_lock(%s)", (lock,)).fetchone()[0]:
                raise RuntimeError("dataset operation is already running")
            try:
                yield
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s)", (lock,))

    def migrate(self):
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            conn.execute("CREATE SCHEMA IF NOT EXISTS geonemo_retrieval")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS geonemo_retrieval.records (
                    corpus_id text NOT NULL,
                    kind text NOT NULL,
                    key text NOT NULL,
                    document jsonb NOT NULL,
                    PRIMARY KEY (corpus_id, kind, key)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS retrieval_job_dispatch
                ON geonemo_retrieval.records ((document->>'state'),
                    (COALESCE((document->>'last_dispatched')::double precision, 0)))
                WHERE kind='job'
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS retrieval_outbox_pending
                ON geonemo_retrieval.records (corpus_id, key)
                WHERE kind='outbox' AND document->>'state'='pending'
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS retrieval_artifact_space_page
                ON geonemo_retrieval.records (corpus_id, (document->>'space_id'), key)
                WHERE kind='artifact'
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS retrieval_job_owner_state
                ON geonemo_retrieval.records
                    (corpus_id, (document->'request'->>'owner_id'), (document->>'state'))
                WHERE kind='job'
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS retrieval_corpus_directory
                ON geonemo_retrieval.records (corpus_id) WHERE kind='corpus'
            """)

    @contextmanager
    def transaction(self, corpus_id):
        import psycopg

        if getattr(self._local, "connection", None) is not None:
            raise RuntimeError("nested registry transactions are not supported")
        lock = int.from_bytes(
            hashlib.sha256(("retrieval:" + corpus_id).encode()).digest()[:8], "big", signed=True
        )
        with psycopg.connect(self.database_url) as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock,))
            self._local.connection, self._local.corpus = conn, corpus_id
            try:
                yield self
            finally:
                self._local.connection, self._local.corpus = None, None

    def _connection(self, corpus_id):
        if getattr(self._local, "corpus", None) != corpus_id:
            raise RuntimeError("registry operation requires its corpus transaction")
        return self._local.connection

    def get(self, corpus_id, kind, key):
        row = (
            self._connection(corpus_id)
            .execute(
                "SELECT document FROM geonemo_retrieval.records "
                "WHERE corpus_id=%s AND kind=%s AND key=%s",
                (corpus_id, kind, key),
            )
            .fetchone()
        )
        return row[0] if row else None

    def read_many(self, corpus_id, kind, keys):
        """One bounded statement snapshot; immutable dataset readers need no writer lock.

        Write transactions retain their corpus advisory lock. No connection remains
        open during ANN search or authoritative source-file access.
        """
        import psycopg

        keys = tuple(dict.fromkeys(keys))
        if len(keys) > 1000:
            raise ValueError("registry read exceeds its receipt budget")
        if not keys:
            return {}
        with measure("registry"), psycopg.connect(self.database_url) as conn:
            rows = conn.execute(
                "SELECT key,document FROM geonemo_retrieval.records "
                "WHERE corpus_id=%s AND kind=%s AND key=ANY(%s)",
                (corpus_id, kind, list(keys)),
            ).fetchall()
        return dict(rows)

    def put(self, corpus_id, kind, key, value):
        from psycopg.types.json import Jsonb

        self._connection(corpus_id).execute(
            "INSERT INTO geonemo_retrieval.records(corpus_id,kind,key,document) "
            "VALUES (%s,%s,%s,%s) ON CONFLICT(corpus_id,kind,key) "
            "DO UPDATE SET document=EXCLUDED.document",
            (corpus_id, kind, key, Jsonb(value)),
        )

    def page(self, corpus_id, kind, *, after="", limit=256):
        if not 1 <= limit <= 1000:
            raise ValueError("registry page limit must be between 1 and 1000")
        return (
            self._connection(corpus_id)
            .execute(
                "SELECT key,document FROM geonemo_retrieval.records "
                "WHERE corpus_id=%s AND kind=%s AND key>%s ORDER BY key LIMIT %s",
                (corpus_id, kind, after, limit),
            )
            .fetchall()
        )

    def pending_outbox(self, corpus_id, *, after="", limit=256):
        if not 1 <= limit <= 256:
            raise ValueError("invalid outbox page budget")
        return (
            self._connection(corpus_id)
            .execute(
                "SELECT key,document FROM geonemo_retrieval.records WHERE corpus_id=%s "
                "AND kind='outbox' AND document->>'state'='pending' AND key>%s "
                "ORDER BY key LIMIT %s",
                (corpus_id, after, limit),
            )
            .fetchall()
        )

    def delete(self, corpus_id, kind, key):
        self._connection(corpus_id).execute(
            "DELETE FROM geonemo_retrieval.records WHERE corpus_id=%s AND kind=%s AND key=%s",
            (corpus_id, kind, key),
        )

    def runnable(self, *, now, limit=32):
        """Service-internal global dispatch; public reads remain corpus-authorized."""
        import psycopg

        if not 1 <= limit <= 256:
            raise ValueError("runnable page exceeds worker budget")
        with psycopg.connect(self.database_url) as conn:
            rows = conn.execute(
                "SELECT document FROM geonemo_retrieval.records WHERE kind='job' "
                "AND COALESCE((document->>'next_attempt_at')::double precision,0)<=%s "
                "AND (document->>'state'='queued' OR (document->>'state'='running' "
                "AND (document->>'lease_until')::double precision<=%s)) "
                "ORDER BY COALESCE((document->>'last_dispatched')::double precision,0),"
                "corpus_id,key "
                "LIMIT %s",
                (now, now, limit),
            ).fetchall()
        return [row[0] for row in rows]

    def corpora(self, *, after="", limit=51, source_key=None):
        """Bounded shared discovery; caller must authorize before returning each corpus."""
        import psycopg

        if not 1 <= limit <= 1000:
            raise ValueError("invalid corpus page budget")
        statement = (
            "SELECT c.document FROM geonemo_retrieval.records c "
            "WHERE c.kind='corpus' AND c.corpus_id>%s"
        )
        parameters = [after]
        if source_key is not None:
            statement += (
                " AND EXISTS (SELECT 1 FROM geonemo_retrieval.records s "
                "WHERE s.corpus_id=c.corpus_id AND s.kind='source' AND s.key=%s "
                "AND s.document->>'eligible'='true')"
            )
            parameters.append(source_key)
        statement += " ORDER BY c.corpus_id LIMIT %s"
        with psycopg.connect(self.database_url) as conn:
            return [row[0] for row in conn.execute(statement, (*parameters, limit)).fetchall()]

    def workspace_inventory(self, owner_id, *, limit=1000):
        """One read-only snapshot and connection; no per-corpus locks or queries.

        Only compact root records and account-scoped job aggregates are loaded.
        Authoritative source membership and vector/artifact inventories stay out.
        """
        import psycopg

        if not 1 <= limit <= 1000:
            raise ValueError("invalid workspace inventory budget")
        with psycopg.connect(self.database_url) as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            corpora = conn.execute(
                "SELECT corpus_id,document FROM geonemo_retrieval.records "
                "WHERE kind='corpus' ORDER BY corpus_id LIMIT %s",
                (limit + 1,),
            ).fetchall()
            rows = {identifier: ({"corpus": corpus}, {}) for identifier, corpus in corpora}
            if len(rows) > limit or not rows:
                return [(identifier, records, jobs) for identifier, (records, jobs) in rows.items()]
            compact = conn.execute(
                "SELECT corpus_id,kind,key,document FROM geonemo_retrieval.records "
                "WHERE corpus_id=ANY(%s) AND (kind,key) IN "
                "(('serving','root'),('dataset','binding'),('dataset','visibility'),"
                "('maintenance','policy'),('maintenance','scan'),('metadata','display'))",
                (list(rows),),
            ).fetchall()
            for identifier, kind, key, document in compact:
                rows[identifier][0][_WORKSPACE_RECORDS[(kind, key)]] = document
            jobs = conn.execute(
                "SELECT corpus_id,document->>'state',count(*) "
                "FROM geonemo_retrieval.records WHERE corpus_id=ANY(%s) "
                "AND kind='job' AND document->'request'->>'owner_id'=%s "
                "GROUP BY corpus_id,document->>'state'",
                (list(rows), owner_id),
            ).fetchall()
            for identifier, state, count in jobs:
                rows[identifier][1][state] = count
        return [(identifier, records, jobs) for identifier, (records, jobs) in rows.items()]

    def artifacts(self, corpus_id, source, *, after="", limit=51, space_id=None):
        from dataclasses import asdict

        from psycopg.types.json import Jsonb

        if not 1 <= limit <= 1000:
            raise ValueError("invalid artifact page budget")
        statement = (
            "SELECT key,document FROM geonemo_retrieval.records "
            "WHERE corpus_id=%s AND kind='artifact' AND key>%s"
        )
        parameters = [corpus_id, after]
        if space_id is not None:
            statement += " AND document->>'space_id'=%s"
            parameters.append(space_id)
        if source is not None:
            statement += " AND document->'representation'->'source'=%s"
            parameters.append(Jsonb(asdict(source)))
        statement += " ORDER BY key LIMIT %s"
        return self._connection(corpus_id).execute(statement, (*parameters, limit)).fetchall()

    def job_counts(self, corpus_id, owner_id):
        rows = (
            self._connection(corpus_id)
            .execute(
                "SELECT document->>'state',count(*) FROM geonemo_retrieval.records "
                "WHERE corpus_id=%s AND kind='job' AND document->'request'->>'owner_id'=%s "
                "GROUP BY document->>'state'",
                (corpus_id, owner_id),
            )
            .fetchall()
        )
        return dict(rows)
