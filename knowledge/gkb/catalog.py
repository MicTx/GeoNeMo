# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transactional artifact catalog and durable PostgreSQL outbox."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from .artifacts import KnowledgeArtifact

SCHEMA_VERSION = 3
ARTIFACT_BASELINE_MIGRATION = 1
RETIRED_TABLE_CLEANUP_MIGRATION = 2

GKB_TABLES = (
    "gkb_worker_heartbeats",
    "gkb_artifact_diagnostics",
    "gkb_review_decisions",
    "gkb_artifact_relations",
    "gkb_artifact_search",
    "gkb_compaction_runs",
    "gkb_projection_status",
    "gkb_artifact_outbox",
    "gkb_idempotency",
    "gkb_artifacts",
    "gkb_projects",
)

RETIRED_GKB_TABLES = ("gkb_edges", "gkb_records")


class IdempotencyConflictError(RuntimeError):
    """An idempotency key was reused for different canonical content."""

    retryable = False


class GkbSchemaUnavailableError(ConnectionError):
    """The GKB database has not been migrated to the server schema version."""

    retryable = True


def _idempotency_hash(project_id: str, idempotency_key: str) -> str:
    return hashlib.sha256(f"{project_id}\0{idempotency_key}".encode()).hexdigest()




@dataclass(frozen=True)
class CatalogCommit:
    artifact_id: str
    artifact_uri: str
    content_hash: str
    event_sequence: int
    duplicate: bool = False


@dataclass(frozen=True)
class OutboxEvent:
    event_id: int
    artifact_id: str
    artifact_uri: str
    content_hash: str
    attempts: int


class PostgresArtifactCatalog:
    """Small strongly-consistent catalog; canonical bytes remain in the repository."""

    def __init__(self, dsn: str) -> None:
        from .connections import ConnectionPool

        self.dsn = dsn
        self.pool = ConnectionPool(dsn)
        self._schema_ready = False

    def _connect(self, *, connect_timeout: int | None = None):
        return self.pool.connection(connect_timeout=connect_timeout or 3)

    def close(self):
        self.pool.close()

    def healthcheck(self) -> None:
        """Perform a side-effect-free database reachability check."""

        self.verify_schema(connect_timeout=3)

    def verify_schema(self, *, connect_timeout: int | None = None) -> None:
        """Verify the initialized schema without creating or changing database objects."""

        if self._schema_ready:
            return
        relation_names = ("gkb_schema_migrations", *GKB_TABLES)
        placeholders = ", ".join("to_regclass(%s)::text" for _ in relation_names)
        with self._connect(connect_timeout=connect_timeout) as conn:
            relations = conn.execute(
                f"SELECT {placeholders}",  # noqa: S608 - fixed expression count
                relation_names,
            ).fetchone()
            if not relations or any(relation is None for relation in relations):
                raise GkbSchemaUnavailableError(
                    "GKB schema is unavailable; run 'geonemo-services database migrate'"
                )
            row = conn.execute(
                "SELECT COALESCE(max(version), 0) FROM gkb_schema_migrations"
            ).fetchone()
        version = int(row[0]) if row else 0
        if version not in {2, SCHEMA_VERSION}:
            raise GkbSchemaUnavailableError(
                f"GKB schema version {version} is incompatible with required version "
                f"{SCHEMA_VERSION}; run 'geonemo-services database migrate'"
            )
        self._schema_ready = True
        self._browse_ready = version == SCHEMA_VERSION

    def browse_schema_ready(self) -> bool:
        """Additive browse migration is host-local; legacy canonical APIs still work."""
        if getattr(self, "_browse_ready", False):
            return True
        with self._connect(connect_timeout=3) as conn:
            self._browse_ready = bool(
                conn.execute(
                    "SELECT 1 FROM gkb_schema_migrations WHERE version = %s", (SCHEMA_VERSION,)
                ).fetchone()
            )
        return self._browse_ready

    def ensure_schema(self) -> None:
        if self._schema_ready and getattr(self, "_browse_ready", False):
            return
        import psycopg

        # Host-local migration owns its connection so backfill batches can commit.
        with psycopg.connect(self.dsn, connect_timeout=3) as conn:
            conn.execute("SET LOCAL statement_timeout = 0")
            conn.execute("CREATE EXTENSION IF NOT EXISTS postgis")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gkb_schema_migrations (
                    version integer PRIMARY KEY,
                    description text NOT NULL,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            # Serialize first-time schema work across independently constructed
            # catalog instances. API requests and health checks may each construct
            # a catalog, but destructive cutover DDL must run exactly once.
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                ("gkb-schema-migrations",),
            )
            retired_cleanup_applied = (
                conn.execute(
                    "SELECT 1 FROM gkb_schema_migrations WHERE version = %s",
                    (RETIRED_TABLE_CLEANUP_MIGRATION,),
                ).fetchone()
                is not None
            )
            if not retired_cleanup_applied:
                # The clean cutover intentionally has no compatibility store.
                # Fixed GKB-owned names are removed once under migration v2.
                conn.execute("DROP TABLE IF EXISTS gkb_edges")
                conn.execute("DROP TABLE IF EXISTS gkb_records")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gkb_projects (
                    project_id text PRIMARY KEY,
                    name text NOT NULL,
                    visibility text NOT NULL DEFAULT 'private',
                    created_at timestamptz NOT NULL DEFAULT now()
                );
                CREATE TABLE IF NOT EXISTS gkb_artifacts (
                    artifact_id text PRIMARY KEY,
                    project_id text NOT NULL REFERENCES gkb_projects(project_id),
                    artifact_uri text NOT NULL,
                    content_hash text NOT NULL,
                    schema_version text NOT NULL,
                    document_type text NOT NULL,
                    kind text NOT NULL,
                    visibility text NOT NULL,
                    title text NOT NULL,
                    summary text NOT NULL,
                    source jsonb NOT NULL,
                    review_state text NOT NULL DEFAULT 'draft',
                    created_at timestamptz NOT NULL,
                    committed_at timestamptz NOT NULL DEFAULT now(),
                    commit_sequence bigint,
                    metadata jsonb NOT NULL,
                    UNIQUE (artifact_uri),
                    UNIQUE (artifact_id, content_hash)
                );
                CREATE TABLE IF NOT EXISTS gkb_idempotency (
                    project_id text NOT NULL,
                    idempotency_key text NOT NULL,
                    artifact_id text NOT NULL,
                    content_hash text NOT NULL,
                    created_at timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (project_id, idempotency_key)
                );
                CREATE TABLE IF NOT EXISTS gkb_artifact_outbox (
                    event_id bigserial PRIMARY KEY,
                    event_type text NOT NULL DEFAULT 'artifact.committed',
                    artifact_id text NOT NULL,
                    artifact_uri text NOT NULL,
                    content_hash text NOT NULL,
                    status text NOT NULL DEFAULT 'pending',
                    attempts integer NOT NULL DEFAULT 0,
                    available_at timestamptz NOT NULL DEFAULT now(),
                    lease_owner text,
                    lease_until timestamptz,
                    last_error text,
                    created_at timestamptz NOT NULL DEFAULT now(),
                    completed_at timestamptz
                );
                CREATE TABLE IF NOT EXISTS gkb_projection_status (
                    artifact_id text NOT NULL,
                    projection text NOT NULL,
                    content_hash text NOT NULL,
                    projection_version text NOT NULL,
                    status text NOT NULL,
                    indexed_at timestamptz,
                    last_error text,
                    PRIMARY KEY (artifact_id, projection)
                );
                CREATE TABLE IF NOT EXISTS gkb_compaction_runs (
                    project_id text NOT NULL,
                    day date NOT NULL,
                    generation integer NOT NULL DEFAULT 1,
                    closure_sequence bigint NOT NULL,
                    manifest_path text,
                    manifest_hash text,
                    status text NOT NULL DEFAULT 'pending',
                    artifact_count bigint,
                    canonical_bytes bigint,
                    last_error text,
                    started_at timestamptz NOT NULL DEFAULT now(),
                    completed_at timestamptz,
                    PRIMARY KEY (project_id, day, generation)
                );
                CREATE TABLE IF NOT EXISTS gkb_artifact_search (
                    artifact_id text PRIMARY KEY,
                    content_hash text NOT NULL,
                    schema_version text NOT NULL,
                    project_id text NOT NULL,
                    visibility text NOT NULL,
                    document_type text NOT NULL,
                    review_state text NOT NULL DEFAULT 'draft',
                    kind text NOT NULL,
                    title text NOT NULL,
                    summary text NOT NULL,
                    source jsonb NOT NULL,
                    confidence real NOT NULL,
                    created_at timestamptz NOT NULL,
                    committed_at timestamptz NOT NULL,
                    valid_from timestamptz,
                    valid_to timestamptz,
                    geometry geometry(Geometry, 4326),
                    original_geometry jsonb,
                    canonical_markdown text NOT NULL,
                    metadata jsonb NOT NULL,
                    search_tsv tsvector GENERATED ALWAYS AS
                        (to_tsvector('english', canonical_markdown)) STORED,
                    parser_version text NOT NULL,
                    indexed_at timestamptz NOT NULL DEFAULT now()
                );
                CREATE TABLE IF NOT EXISTS gkb_artifact_relations (
                    artifact_id text NOT NULL,
                    target_artifact_id text NOT NULL,
                    relation_type text NOT NULL,
                    confidence real NOT NULL DEFAULT 1.0,
                    content_hash text NOT NULL,
                    PRIMARY KEY (artifact_id, target_artifact_id, relation_type)
                );
                CREATE TABLE IF NOT EXISTS gkb_review_decisions (
                    review_artifact_id text PRIMARY KEY,
                    target_artifact_id text NOT NULL,
                    state text NOT NULL,
                    reviewer text NOT NULL,
                    review_created_at timestamptz NOT NULL,
                    indexed_at timestamptz NOT NULL DEFAULT now()
                );
                CREATE TABLE IF NOT EXISTS gkb_artifact_diagnostics (
                    artifact_id text NOT NULL,
                    projection text NOT NULL,
                    code text NOT NULL,
                    message text NOT NULL,
                    created_at timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (artifact_id, projection, code, message)
                );
                CREATE TABLE IF NOT EXISTS gkb_worker_heartbeats (
                    worker_id text PRIMARY KEY,
                    projection text NOT NULL,
                    current_event_id bigint,
                    heartbeat_at timestamptz NOT NULL,
                    lease_until timestamptz
                );
                CREATE INDEX IF NOT EXISTS idx_gkb_artifacts_project_created
                    ON gkb_artifacts (project_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_gkb_artifact_outbox_ready
                    ON gkb_artifact_outbox (status, available_at, event_id);
                CREATE INDEX IF NOT EXISTS idx_gkb_artifact_search_project_created
                    ON gkb_artifact_search (project_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_gkb_artifact_search_geom
                    ON gkb_artifact_search USING GIST (geometry);
                CREATE INDEX IF NOT EXISTS idx_gkb_artifact_search_time
                    ON gkb_artifact_search USING GIST
                    (tstzrange(valid_from, valid_to, '[]'));
                CREATE INDEX IF NOT EXISTS idx_gkb_artifact_search_tsv
                    ON gkb_artifact_search USING GIN (search_tsv);
                CREATE INDEX IF NOT EXISTS idx_gkb_artifact_relations_target
                    ON gkb_artifact_relations (target_artifact_id, relation_type);
                CREATE INDEX IF NOT EXISTS idx_gkb_review_decisions_target
                    ON gkb_review_decisions (target_artifact_id, state);
                """
            )
            conn.execute(
                "ALTER TABLE gkb_artifacts ADD COLUMN IF NOT EXISTS "
                "review_state text NOT NULL DEFAULT 'draft'"
            )
            conn.execute(
                "ALTER TABLE gkb_artifacts ADD COLUMN IF NOT EXISTS commit_sequence bigint"
            )
            conn.execute(
                """
                INSERT INTO gkb_schema_migrations (version, description)
                VALUES (%s, %s)
                ON CONFLICT (version) DO NOTHING
                """,
                (
                    ARTIFACT_BASELINE_MIGRATION,
                    "artifact-only Markdown-first GKB baseline",
                ),
            )
            if not retired_cleanup_applied:
                conn.execute(
                    """
                    INSERT INTO gkb_schema_migrations (version, description)
                    VALUES (%s, %s)
                    ON CONFLICT (version) DO NOTHING
                    """,
                    (
                        RETIRED_TABLE_CLEANUP_MIGRATION,
                        "remove retired database-first GKB tables",
                    ),
                )
            conn.commit()
            self._ensure_browse_schema(conn)
        self._schema_ready = True
        self._browse_ready = True

    def _ensure_browse_schema(self, conn) -> None:
        conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", ("gkb-browse-migration",))
        conn.execute("SET statement_timeout = 0")
        if conn.execute(
            "SELECT 1 FROM gkb_schema_migrations WHERE version = %s", (SCHEMA_VERSION,)
        ).fetchone():
            return
        from psycopg.types.json import Jsonb

        from .browse import compact_backfill

        conn.execute("""
            ALTER TABLE gkb_projects ADD COLUMN IF NOT EXISTS
                artifact_count bigint NOT NULL DEFAULT 0;
            ALTER TABLE gkb_projects ADD COLUMN IF NOT EXISTS
                indexed_count bigint NOT NULL DEFAULT 0;
            ALTER TABLE gkb_projects ADD COLUMN IF NOT EXISTS latest_activity timestamptz;
            ALTER TABLE gkb_artifact_search ADD COLUMN IF NOT EXISTS browse_summary jsonb;
            ALTER TABLE gkb_artifact_search ADD COLUMN IF NOT EXISTS
                browse_sequence bigint NOT NULL DEFAULT 0;
            ALTER TABLE gkb_artifact_outbox ADD COLUMN IF NOT EXISTS project_id text;
            ALTER TABLE gkb_artifact_outbox ADD COLUMN IF NOT EXISTS
                browse_ready boolean NOT NULL DEFAULT false;
        """)
        conn.commit()
        # Batches survive interruption; NULL summaries are the resumable checkpoint.
        while True:
            rows = conn.execute("""
                SELECT a.metadata, a.content_hash, a.committed_at, a.commit_sequence
                FROM gkb_artifact_search s JOIN gkb_artifacts a USING (artifact_id)
                WHERE s.content_hash = a.content_hash AND s.browse_summary IS NULL
                ORDER BY a.artifact_id LIMIT 200
            """).fetchall()
            if not rows:
                break
            for metadata, digest, committed_at, sequence in rows:
                conn.execute(
                    """
                    UPDATE gkb_artifact_search SET browse_summary = %s, browse_sequence = %s
                    WHERE artifact_id = %s AND content_hash = %s AND browse_summary IS NULL
                    """,
                    (
                        Jsonb(compact_backfill(metadata, digest, committed_at)),
                        sequence or 0,
                        metadata["artifact_id"],
                        digest,
                    ),
                )
            conn.commit()
        conn.execute("""
            UPDATE gkb_projects p SET
                artifact_count = (SELECT count(*) FROM gkb_artifacts a
                    WHERE a.project_id = p.project_id),
                indexed_count = (SELECT count(*) FROM gkb_artifact_search s
                    JOIN gkb_artifacts a USING (artifact_id)
                    WHERE s.project_id = p.project_id AND s.content_hash = a.content_hash
                        AND s.browse_summary IS NOT NULL),
                latest_activity = (SELECT max(created_at) FROM gkb_artifacts a
                    WHERE a.project_id = p.project_id);
            UPDATE gkb_artifact_outbox o SET project_id = a.project_id, browse_ready = EXISTS (
                SELECT 1 FROM gkb_artifact_search s WHERE s.artifact_id = a.artifact_id
                    AND s.content_hash = o.content_hash AND s.browse_summary IS NOT NULL
            ) FROM gkb_artifacts a WHERE a.artifact_id = o.artifact_id;
            CREATE INDEX IF NOT EXISTS idx_gkb_browse_pending
                ON gkb_artifact_outbox (event_id) WHERE NOT browse_ready;
            CREATE INDEX IF NOT EXISTS idx_gkb_browse_project_pending
                ON gkb_artifact_outbox (project_id, event_id) WHERE NOT browse_ready;
            CREATE INDEX IF NOT EXISTS idx_gkb_browse_created
                ON gkb_artifact_search (created_at DESC, artifact_id);
            CREATE INDEX IF NOT EXISTS idx_gkb_browse_project_created
                ON gkb_artifact_search (project_id, created_at DESC, artifact_id);
            CREATE INDEX IF NOT EXISTS idx_gkb_browse_default
                ON gkb_artifact_search ((CASE WHEN document_type = 'summary' THEN 0 ELSE 1 END),
                                       created_at DESC, artifact_id);
        """)
        conn.execute(
            "INSERT INTO gkb_schema_migrations (version, description) VALUES (%s, %s)",
            (SCHEMA_VERSION, "compact navigation projections and bounded keyset browsing"),
        )

    def reset_all_gkb_state(self) -> None:
        """Permanently delete GKB-owned data without changing the migrated schema."""

        self.verify_schema()
        with self._connect() as conn:
            for table in GKB_TABLES:
                conn.execute(f'DELETE FROM "{table}"')  # noqa: S608

    def register(
        self,
        artifact: KnowledgeArtifact,
        artifact_uri: str,
        *,
        idempotency_key: str | None = None,
        committed_at: datetime | None = None,
    ) -> CatalogCommit:
        self.verify_schema()
        browse_ready = self.browse_schema_ready()
        metadata = artifact.metadata
        project_id = str(metadata.get("project_id") or "default")
        from psycopg.types.json import Jsonb

        with self._connect() as conn:
            if idempotency_key:
                key_hash = _idempotency_hash(project_id, idempotency_key)
                # Serialize reuse of a project-scoped key. The artifact and
                # idempotency rows are committed in one transaction, but without
                # this lock two different first-time requests could both pass the
                # lookup and race on the idempotency primary key.
                conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (key_hash,),
                )
                row = conn.execute(
                    "SELECT idempotency_key, artifact_id, content_hash "
                    "FROM gkb_idempotency "
                    "WHERE project_id = %s AND idempotency_key IN (%s, %s) "
                    "ORDER BY CASE WHEN idempotency_key = %s THEN 0 ELSE 1 END "
                    "LIMIT 1",
                    (project_id, key_hash, idempotency_key, key_hash),
                ).fetchone()
                if row:
                    if row[2] != artifact.content_hash:
                        raise IdempotencyConflictError(
                            f"idempotency key {idempotency_key!r} was reused with different content"
                        )
                    existing = conn.execute(
                        "SELECT artifact_uri, commit_sequence FROM gkb_artifacts "
                        "WHERE artifact_id = %s",
                        (row[1],),
                    ).fetchone()
                    if existing is not None:
                        if row[0] != key_hash:
                            conn.execute(
                                """
                                INSERT INTO gkb_idempotency (
                                    project_id, idempotency_key, artifact_id, content_hash
                                ) VALUES (%s, %s, %s, %s)
                                ON CONFLICT DO NOTHING
                                """,
                                (project_id, key_hash, row[1], row[2]),
                            )
                        return CatalogCommit(
                            artifact_id=row[1],
                            artifact_uri=existing[0],
                            content_hash=row[2],
                            event_sequence=int(existing[1] or 0),
                            duplicate=True,
                        )
                    # Recover a stale mapping left by manual repair or an older
                    # deployment. Current transactions cannot create this state,
                    # and the matching hash means this request can safely recreate
                    # the missing catalog row below.
                    conn.execute(
                        "DELETE FROM gkb_idempotency "
                        "WHERE project_id = %s AND idempotency_key = %s "
                        "AND artifact_id = %s AND content_hash = %s",
                        (project_id, row[0], row[1], row[2]),
                    )

            existing = conn.execute(
                "SELECT content_hash, artifact_uri, commit_sequence "
                "FROM gkb_artifacts WHERE artifact_id = %s",
                (artifact.artifact_id,),
            ).fetchone()
            if existing:
                if existing[0] != artifact.content_hash:
                    raise IdempotencyConflictError(
                        f"artifact {artifact.artifact_id} already has different content"
                    )
                if idempotency_key:
                    conn.execute(
                        """
                        INSERT INTO gkb_idempotency (
                            project_id, idempotency_key, artifact_id, content_hash
                        ) VALUES (%s, %s, %s, %s)
                        ON CONFLICT DO NOTHING
                        """,
                        (
                            project_id,
                            key_hash,
                            artifact.artifact_id,
                            artifact.content_hash,
                        ),
                    )
                return CatalogCommit(
                    artifact.artifact_id,
                    existing[1],
                    artifact.content_hash,
                    int(existing[2] or 0),
                    duplicate=True,
                )

            conn.execute(
                "INSERT INTO gkb_projects (project_id, name, visibility) VALUES (%s, %s, %s) "
                "ON CONFLICT (project_id) DO NOTHING",
                (project_id, project_id, metadata.get("visibility", "private")),
            )
            created_at = datetime.fromisoformat(str(metadata["created_at"]).replace("Z", "+00:00"))
            commit_time = committed_at or datetime.now(UTC)
            inserted = conn.execute(
                """
                INSERT INTO gkb_artifacts (
                    artifact_id, project_id, artifact_uri, content_hash, schema_version,
                    document_type, kind, visibility, title, summary, source, created_at,
                    committed_at, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (artifact_id) DO NOTHING
                RETURNING artifact_id
                """,
                (
                    artifact.artifact_id,
                    project_id,
                    artifact_uri,
                    artifact.content_hash,
                    artifact.schema_version,
                    metadata["document_type"],
                    metadata["kind"],
                    metadata["visibility"],
                    metadata["title"],
                    metadata["summary"],
                    Jsonb(metadata["source"]),
                    created_at,
                    commit_time,
                    Jsonb(metadata),
                ),
            ).fetchone()
            if inserted is None:
                # A concurrent transaction committed this identity after the
                # initial lookup. ON CONFLICT keeps this transaction usable and
                # lets the loser return an idempotent result instead of a 500.
                existing = conn.execute(
                    "SELECT content_hash, artifact_uri, commit_sequence "
                    "FROM gkb_artifacts WHERE artifact_id = %s",
                    (artifact.artifact_id,),
                ).fetchone()
                if existing is None:
                    raise IdempotencyConflictError(
                        f"artifact URI {artifact_uri!r} is already registered "
                        "to a different artifact"
                    )
                if existing[0] != artifact.content_hash:
                    raise IdempotencyConflictError(
                        f"artifact {artifact.artifact_id} already has different content"
                    )
                if idempotency_key:
                    conn.execute(
                        """
                        INSERT INTO gkb_idempotency (
                            project_id, idempotency_key, artifact_id, content_hash
                        ) VALUES (%s, %s, %s, %s)
                        ON CONFLICT DO NOTHING
                        """,
                        (
                            project_id,
                            key_hash,
                            artifact.artifact_id,
                            artifact.content_hash,
                        ),
                    )
                return CatalogCommit(
                    artifact.artifact_id,
                    str(existing[1]),
                    artifact.content_hash,
                    int(existing[2] or 0),
                    duplicate=True,
                )
            if idempotency_key:
                conn.execute(
                    "INSERT INTO gkb_idempotency "
                    "(project_id, idempotency_key, artifact_id, content_hash) "
                    "VALUES (%s, %s, %s, %s)",
                    (
                        project_id,
                        key_hash,
                        artifact.artifact_id,
                        artifact.content_hash,
                    ),
                )
            row = conn.execute(
                """
                INSERT INTO gkb_artifact_outbox (artifact_id, artifact_uri, content_hash)
                VALUES (%s, %s, %s) RETURNING event_id
                """,
                (artifact.artifact_id, artifact_uri, artifact.content_hash),
            ).fetchone()
            conn.execute(
                "UPDATE gkb_artifacts SET commit_sequence = %s WHERE artifact_id = %s",
                (row[0], artifact.artifact_id),
            )
            if browse_ready:
                conn.execute(
                    "UPDATE gkb_artifact_outbox SET project_id = %s WHERE event_id = %s",
                    (project_id, row[0]),
                )
                conn.execute(
                    """
                    UPDATE gkb_projects SET artifact_count = artifact_count + 1,
                        latest_activity = greatest(latest_activity, %s) WHERE project_id = %s
                """,
                    (created_at, project_id),
                )
        return CatalogCommit(
            artifact.artifact_id,
            artifact_uri,
            artifact.content_hash,
            int(row[0]),
        )

    def preflight(
        self,
        artifact: KnowledgeArtifact,
        *,
        idempotency_key: str | None = None,
    ) -> CatalogCommit | None:
        """Check global identity/idempotency before the optimized filesystem write."""

        self.verify_schema()
        project_id = str(artifact.metadata.get("project_id") or "default")
        with self._connect() as conn:
            if idempotency_key:
                key_hash = _idempotency_hash(project_id, idempotency_key)
                row = conn.execute(
                    "SELECT idempotency_key, artifact_id, content_hash "
                    "FROM gkb_idempotency "
                    "WHERE project_id = %s AND idempotency_key IN (%s, %s) "
                    "ORDER BY CASE WHEN idempotency_key = %s THEN 0 ELSE 1 END "
                    "LIMIT 1",
                    (project_id, key_hash, idempotency_key, key_hash),
                ).fetchone()
                if row:
                    if row[2] != artifact.content_hash:
                        raise IdempotencyConflictError(
                            f"idempotency key {idempotency_key!r} was reused with different content"
                        )
                    existing = conn.execute(
                        "SELECT artifact_uri, commit_sequence FROM gkb_artifacts "
                        "WHERE artifact_id = %s",
                        (row[1],),
                    ).fetchone()
                    if existing is None:
                        # This should be impossible for transactions created by
                        # this catalog because both rows commit together. Treat a
                        # legacy/manual orphan as recoverable and let the caller
                        # recreate the catalog entry from canonical bytes.
                        conn.execute(
                            "DELETE FROM gkb_idempotency "
                            "WHERE project_id = %s AND idempotency_key = %s "
                            "AND artifact_id = %s AND content_hash = %s",
                            (project_id, row[0], row[1], row[2]),
                        )
                        return None
                    return CatalogCommit(
                        str(row[1]),
                        str(existing[0]),
                        str(row[2]),
                        int(existing[1] or 0),
                        duplicate=True,
                    )
            row = conn.execute(
                "SELECT content_hash, artifact_uri, commit_sequence "
                "FROM gkb_artifacts WHERE artifact_id = %s",
                (artifact.artifact_id,),
            ).fetchone()
            if not row:
                return None
            if row[0] != artifact.content_hash:
                raise IdempotencyConflictError(
                    f"artifact {artifact.artifact_id} already has different content"
                )
            return CatalogCommit(
                artifact.artifact_id,
                str(row[1]),
                artifact.content_hash,
                int(row[2] or 0),
                duplicate=True,
            )



    def claim(self, owner: str, *, limit: int = 20, lease_seconds: int = 60) -> list[OutboxEvent]:
        self.verify_schema()
        lease_until = datetime.now(UTC) + timedelta(seconds=lease_seconds)
        with self._connect() as conn:
            rows = conn.execute(
                """
                WITH ready AS (
                    SELECT event_id
                    FROM gkb_artifact_outbox
                    WHERE (
                        status = 'pending'
                        OR (status = 'processing' AND lease_until < now())
                    )
                      AND available_at <= now()
                    ORDER BY event_id
                    FOR UPDATE SKIP LOCKED
                    LIMIT %s
                )
                UPDATE gkb_artifact_outbox o
                SET status = 'processing',
                    attempts = attempts + 1,
                    lease_owner = %s,
                    lease_until = %s
                FROM ready
                WHERE o.event_id = ready.event_id
                RETURNING o.event_id, o.artifact_id, o.artifact_uri,
                          o.content_hash, o.attempts
                """,
                (limit, owner, lease_until),
            ).fetchall()
        return [OutboxEvent(*row) for row in rows]

    def complete(
        self,
        event: OutboxEvent,
        *,
        projection: str,
        projection_version: str,
    ) -> None:
        self.record_projection(
            event,
            projection=projection,
            projection_version=projection_version,
        )
        self.complete_event(event)

    def record_projection(
        self,
        event: OutboxEvent,
        *,
        projection: str,
        projection_version: str,
    ) -> None:
        self.verify_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gkb_projection_status (
                    artifact_id, projection, content_hash, projection_version,
                    status, indexed_at
                ) VALUES (%s, %s, %s, %s, 'ready', now())
                ON CONFLICT (artifact_id, projection) DO UPDATE SET
                    content_hash = EXCLUDED.content_hash,
                    projection_version = EXCLUDED.projection_version,
                    status = 'ready',
                    indexed_at = now(),
                    last_error = NULL
                """,
                (
                    event.artifact_id,
                    projection,
                    event.content_hash,
                    projection_version,
                ),
            )

    def record_projection_failure(
        self,
        event: OutboxEvent,
        *,
        projection: str,
        projection_version: str,
        error: str,
    ) -> None:
        """Persist optional projector failure without invalidating required indexes."""

        self.verify_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gkb_projection_status (
                    artifact_id, projection, content_hash, projection_version,
                    status, last_error
                ) VALUES (%s, %s, %s, %s, 'failed', %s)
                ON CONFLICT (artifact_id, projection) DO UPDATE SET
                    content_hash = EXCLUDED.content_hash,
                    projection_version = EXCLUDED.projection_version,
                    status = 'failed',
                    indexed_at = NULL,
                    last_error = EXCLUDED.last_error
                """,
                (
                    event.artifact_id,
                    projection,
                    event.content_hash,
                    projection_version,
                    error[:4000],
                ),
            )

    def complete_event(self, event: OutboxEvent) -> None:
        self.verify_schema()
        with self._connect() as conn:
            conn.execute(
                "UPDATE gkb_artifact_outbox SET status = 'complete', completed_at = now(), "
                "lease_owner = NULL, lease_until = NULL WHERE event_id = %s",
                (event.event_id,),
            )

    def heartbeat(
        self,
        event: OutboxEvent,
        owner: str,
        *,
        projection: str,
        lease_seconds: int = 60,
    ) -> None:
        self.verify_schema()
        lease_until = datetime.now(UTC) + timedelta(seconds=lease_seconds)
        with self._connect() as conn:
            result = conn.execute(
                "UPDATE gkb_artifact_outbox SET lease_until = %s "
                "WHERE event_id = %s AND status = 'processing' AND lease_owner = %s",
                (lease_until, event.event_id, owner),
            )
            if result.rowcount != 1:
                raise RuntimeError(f"projection lease was lost for event {event.event_id}")
            conn.execute(
                """
                INSERT INTO gkb_worker_heartbeats (
                    worker_id, projection, current_event_id, heartbeat_at, lease_until
                ) VALUES (%s, %s, %s, now(), %s)
                ON CONFLICT (worker_id) DO UPDATE SET
                    projection = EXCLUDED.projection,
                    current_event_id = EXCLUDED.current_event_id,
                    heartbeat_at = now(),
                    lease_until = EXCLUDED.lease_until
                """,
                (owner, projection, event.event_id, lease_until),
            )

    def fail(self, event: OutboxEvent, error: str, *, max_attempts: int = 8) -> None:
        self.verify_schema()
        dead = event.attempts >= max_attempts
        delay = min(3600, 2 ** min(event.attempts, 10))
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE gkb_artifact_outbox
                SET status = %s,
                    available_at = now() + (%s * interval '1 second'),
                    lease_owner = NULL,
                    lease_until = NULL,
                    last_error = %s
                WHERE event_id = %s
                """,
                ("dead" if dead else "pending", delay, error[:4000], event.event_id),
            )

    def status(self, artifact_id: str) -> dict[str, Any] | None:
        self.verify_schema()
        with self._connect() as conn:
            artifact = conn.execute(
                "SELECT artifact_uri, content_hash, committed_at, review_state, "
                "commit_sequence "
                "FROM gkb_artifacts "
                "WHERE artifact_id = %s",
                (artifact_id,),
            ).fetchone()
            if not artifact:
                return None
            rows = conn.execute(
                "SELECT projection, projection_version, status, indexed_at, last_error "
                "FROM gkb_projection_status WHERE artifact_id = %s",
                (artifact_id,),
            ).fetchall()
            outbox = conn.execute(
                "SELECT status FROM gkb_artifact_outbox WHERE artifact_id = %s "
                "ORDER BY event_id DESC LIMIT 1",
                (artifact_id,),
            ).fetchone()
            diagnostics = conn.execute(
                "SELECT projection, code, message, created_at "
                "FROM gkb_artifact_diagnostics WHERE artifact_id = %s "
                "ORDER BY created_at",
                (artifact_id,),
            ).fetchall()
            reviews = conn.execute(
                """
                SELECT review_artifact_id, state, reviewer, review_created_at,
                       indexed_at
                FROM gkb_review_decisions
                WHERE target_artifact_id = %s
                ORDER BY review_created_at, review_artifact_id
                """,
                (artifact_id,),
            ).fetchall()
        return {
            "artifact_id": artifact_id,
            "artifact_uri": artifact[0],
            "content_hash": artifact[1],
            "committed_at": artifact[2].isoformat(),
            "review_state": artifact[3],
            "commit_sequence": artifact[4],
            "outbox_state": str(outbox[0]) if outbox else "pending",
            "projections": [
                {
                    "projection": row[0],
                    "version": row[1],
                    "status": row[2],
                    "indexed_at": row[3].isoformat() if row[3] else None,
                    "error": row[4],
                }
                for row in rows
            ],
            "diagnostics": [
                {
                    "projection": row[0],
                    "code": row[1],
                    "message": row[2],
                    "created_at": row[3].isoformat(),
                }
                for row in diagnostics
            ],
            "review_decisions": [
                {
                    "review_artifact_id": row[0],
                    "state": row[1],
                    "reviewer": row[2],
                    "created_at": row[3].isoformat(),
                    "indexed_at": row[4].isoformat(),
                }
                for row in reviews
            ],
        }

    def apply_review(
        self,
        target_artifact_id: str,
        state: str,
        *,
        review_artifact_id: str,
        reviewer: str,
        created_at: datetime,
    ) -> None:
        if state not in {"draft", "reviewed", "promoted", "rejected"}:
            raise ValueError(f"unsupported review state: {state}")
        self.verify_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gkb_review_decisions (
                    review_artifact_id, target_artifact_id, state, reviewer,
                    review_created_at
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (review_artifact_id) DO UPDATE SET
                    target_artifact_id = EXCLUDED.target_artifact_id,
                    state = EXCLUDED.state,
                    reviewer = EXCLUDED.reviewer,
                    review_created_at = EXCLUDED.review_created_at,
                    indexed_at = now()
                """,
                (
                    review_artifact_id,
                    target_artifact_id,
                    state,
                    reviewer,
                    created_at,
                ),
            )
            aggregate = conn.execute(
                """
                SELECT CASE
                    WHEN bool_or(state = 'rejected') THEN 'rejected'
                    WHEN bool_or(state = 'promoted') THEN 'promoted'
                    WHEN bool_or(state = 'reviewed') THEN 'reviewed'
                    ELSE 'draft'
                END
                FROM gkb_review_decisions
                WHERE target_artifact_id = %s
                """,
                (target_artifact_id,),
            ).fetchone()[0]
            conn.execute(
                "UPDATE gkb_artifacts SET review_state = %s WHERE artifact_id = %s",
                (aggregate, target_artifact_id),
            )
            conn.execute(
                "UPDATE gkb_artifact_search SET review_state = %s WHERE artifact_id = %s",
                (aggregate, target_artifact_id),
            )

    def review_decisions(self, artifact_id: str) -> list[dict[str, Any]]:
        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT review_artifact_id, state, reviewer, review_created_at,
                       indexed_at
                FROM gkb_review_decisions
                WHERE target_artifact_id = %s
                ORDER BY review_created_at, review_artifact_id
                """,
                (artifact_id,),
            ).fetchall()
        return [
            {
                "review_artifact_id": row[0],
                "state": row[1],
                "reviewer": row[2],
                "created_at": row[3].isoformat(),
                "indexed_at": row[4].isoformat(),
            }
            for row in rows
        ]

    def refresh_review_state(self, artifact_id: str) -> str:
        """Recompute review state after out-of-order target/review projection."""

        self.verify_schema()
        with self._connect() as conn:
            aggregate = conn.execute(
                """
                SELECT CASE
                    WHEN bool_or(state = 'rejected') THEN 'rejected'
                    WHEN bool_or(state = 'promoted') THEN 'promoted'
                    WHEN bool_or(state = 'reviewed') THEN 'reviewed'
                    ELSE 'draft'
                END
                FROM gkb_review_decisions
                WHERE target_artifact_id = %s
                """,
                (artifact_id,),
            ).fetchone()[0]
            aggregate = str(aggregate or "draft")
            conn.execute(
                "UPDATE gkb_artifacts SET review_state = %s WHERE artifact_id = %s",
                (aggregate, artifact_id),
            )
            conn.execute(
                "UPDATE gkb_artifact_search SET review_state = %s WHERE artifact_id = %s",
                (aggregate, artifact_id),
            )
        return aggregate

    def outbox_summary(self) -> dict[str, int]:
        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, count(*) FROM gkb_artifact_outbox GROUP BY status"
            ).fetchall()
        return {str(status): int(count) for status, count in rows}

    def projection_health(self) -> dict[str, Any]:
        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, count(*) FROM gkb_artifact_outbox GROUP BY status"
            ).fetchall()
            first_hole = conn.execute(
                "SELECT min(event_id) FROM gkb_artifact_outbox WHERE status <> 'complete'"
            ).fetchone()
            dead = conn.execute(
                "SELECT event_id, artifact_id, attempts, last_error "
                "FROM gkb_artifact_outbox WHERE status = 'dead' ORDER BY event_id LIMIT 100"
            ).fetchall()
            pending = conn.execute(
                """
                SELECT event_id, artifact_id, status, attempts, available_at,
                       lease_owner, lease_until, last_error
                FROM gkb_artifact_outbox
                WHERE status <> 'complete'
                ORDER BY event_id
                LIMIT 100
                """
            ).fetchall()
            workers = conn.execute(
                "SELECT worker_id, projection, current_event_id, heartbeat_at, lease_until "
                "FROM gkb_worker_heartbeats ORDER BY worker_id"
            ).fetchall()
            versions = conn.execute(
                "SELECT projection, projection_version, status, count(*) "
                "FROM gkb_projection_status "
                "GROUP BY projection, projection_version, status "
                "ORDER BY projection, projection_version"
            ).fetchall()
            stale = conn.execute(
                """
                SELECT p.artifact_id, p.projection, p.content_hash, a.content_hash
                FROM gkb_projection_status p
                JOIN gkb_artifacts a USING (artifact_id)
                WHERE p.content_hash <> a.content_hash
                ORDER BY p.artifact_id, p.projection
                LIMIT 100
                """
            ).fetchall()
            diagnostics = conn.execute(
                """
                SELECT artifact_id, projection, code, message, created_at
                FROM gkb_artifact_diagnostics
                ORDER BY created_at DESC
                LIMIT 100
                """
            ).fetchall()
        return {
            "counts": {str(status): int(count) for status, count in rows},
            "contiguous_sequence": self.latest_completed_sequence(),
            "first_incomplete_sequence": int(first_hole[0]) if first_hole[0] else None,
            "dead_letters": [
                {
                    "event_id": int(row[0]),
                    "artifact_id": row[1],
                    "attempts": int(row[2]),
                    "error": row[3],
                }
                for row in dead
            ],
            "pending_holes": [
                {
                    "event_id": int(row[0]),
                    "artifact_id": row[1],
                    "status": row[2],
                    "attempts": int(row[3]),
                    "available_at": row[4].isoformat(),
                    "lease_owner": row[5],
                    "lease_until": row[6].isoformat() if row[6] else None,
                    "error": row[7],
                }
                for row in pending
            ],
            "workers": [
                {
                    "worker_id": row[0],
                    "projection": row[1],
                    "current_event_id": row[2],
                    "heartbeat_at": row[3].isoformat(),
                    "lease_until": row[4].isoformat() if row[4] else None,
                }
                for row in workers
            ],
            "projection_versions": [
                {
                    "projection": row[0],
                    "version": row[1],
                    "status": row[2],
                    "count": int(row[3]),
                }
                for row in versions
            ],
            "stale_projection_hashes": [
                {
                    "artifact_id": row[0],
                    "projection": row[1],
                    "indexed_hash": row[2],
                    "canonical_hash": row[3],
                }
                for row in stale
            ],
            "embedding_versions": [],
            "diagnostics": [
                {
                    "artifact_id": row[0],
                    "projection": row[1],
                    "code": row[2],
                    "message": row[3],
                    "created_at": row[4].isoformat(),
                }
                for row in diagnostics
            ],
        }

    def latest_completed_sequence(self) -> int:
        self.verify_schema()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT coalesce(
                    (SELECT min(event_id) - 1
                     FROM gkb_artifact_outbox
                     WHERE status <> 'complete'),
                    (SELECT max(event_id) FROM gkb_artifact_outbox),
                    0
                )
                """
            ).fetchone()
        return int(row[0])

    def retry_dead(self, *, event_id: int | None = None) -> int:
        self.verify_schema()
        predicate = "status = 'dead'"
        params: tuple[Any, ...] = ()
        if event_id is not None:
            predicate += " AND event_id = %s"
            params = (event_id,)
        with self._connect() as conn:
            result = conn.execute(
                f"UPDATE gkb_artifact_outbox SET status = 'pending', attempts = 0, "  # noqa: S608
                f"available_at = now(), last_error = NULL WHERE {predicate}",
                params,
            )
            return int(result.rowcount or 0)


    def reindex(self, *, project_id: str | None = None) -> int:
        """Enqueue fresh projection events for every selected canonical artifact."""
        self.verify_schema()
        where = "WHERE project_id = %s" if project_id else ""
        params: tuple[Any, ...] = (project_id,) if project_id else ()
        with self._connect() as conn:
            result = conn.execute(
                f"""
                INSERT INTO gkb_artifact_outbox (artifact_id, artifact_uri, content_hash)
                SELECT artifact_id, artifact_uri, content_hash
                FROM gkb_artifacts {where}
                """,  # noqa: S608
                params,
            )
            return int(result.rowcount or 0)

    def day_artifacts(self, project_id: str, day: date) -> list[dict[str, Any]]:
        """Return one UTC commit partition in deterministic sequence order."""

        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT artifact_id, artifact_uri, content_hash, commit_sequence
                FROM gkb_artifacts
                WHERE project_id = %s
                  AND (committed_at AT TIME ZONE 'UTC')::date = %s
                ORDER BY commit_sequence, artifact_id
                """,
                (project_id, day),
            ).fetchall()
        return [
            {
                "artifact_id": row[0],
                "artifact_uri": row[1],
                "content_hash": row[2],
                "commit_sequence": int(row[3] or 0),
            }
            for row in rows
        ]

    def update_artifact_locators(
        self,
        locators: dict[str, str],
        *,
        expected_hashes: dict[str, str] | None = None,
    ) -> None:
        """Atomically switch catalog reads from loose files to verified pack ranges."""

        self.verify_schema()
        with self._connect() as conn:
            for artifact_id, locator in locators.items():
                if expected_hashes is None:
                    result = conn.execute(
                        "UPDATE gkb_artifacts SET artifact_uri = %s WHERE artifact_id = %s",
                        (locator, artifact_id),
                    )
                else:
                    result = conn.execute(
                        "UPDATE gkb_artifacts SET artifact_uri = %s "
                        "WHERE artifact_id = %s AND content_hash = %s",
                        (locator, artifact_id, expected_hashes[artifact_id]),
                    )
                if result.rowcount != 1:
                    raise KeyError(f"catalog artifact missing or hash changed: {artifact_id}")
            # Pending projection events must resolve the new physical representation.
            for artifact_id, locator in locators.items():
                conn.execute(
                    "UPDATE gkb_artifact_outbox SET artifact_uri = %s "
                    "WHERE artifact_id = %s AND status IN ('pending', 'processing', 'dead')",
                    (locator, artifact_id),
                )

    def record_compaction(
        self,
        *,
        project_id: str,
        day: date,
        closure_sequence: int,
        manifest_path: str,
        manifest_hash: str,
        artifact_count: int,
        canonical_bytes: int,
    ) -> None:
        self.verify_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gkb_compaction_runs (
                    project_id, day, generation, closure_sequence, manifest_path,
                    manifest_hash, status, artifact_count, canonical_bytes, completed_at
                ) VALUES (%s, %s, 1, %s, %s, %s, 'complete', %s, %s, now())
                ON CONFLICT (project_id, day, generation) DO UPDATE SET
                    closure_sequence = EXCLUDED.closure_sequence,
                    manifest_path = EXCLUDED.manifest_path,
                    manifest_hash = EXCLUDED.manifest_hash,
                    status = 'complete',
                    artifact_count = EXCLUDED.artifact_count,
                    canonical_bytes = EXCLUDED.canonical_bytes,
                    completed_at = now(),
                    last_error = NULL
                """,
                (
                    project_id,
                    day,
                    closure_sequence,
                    manifest_path,
                    manifest_hash,
                    artifact_count,
                    canonical_bytes,
                ),
            )

    def source_watermark(self, project_id: str) -> str:
        """Registration freshness is separate from optional model projections."""
        self.verify_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(commit_sequence),0) FROM gkb_artifacts WHERE project_id=%s",
                (project_id,),
            ).fetchone()
        return str(row[0])

    def source_page(self, project_id: str, *, after: str = "", limit: int = 256) -> list[str]:
        """Bounded registered identities; readers must still verify canonical authority."""
        if not 1 <= limit <= 256:
            raise ValueError("source scan exceeds page budget")
        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT artifact_id FROM gkb_artifacts WHERE project_id=%s AND artifact_id>%s "
                "ORDER BY artifact_id LIMIT %s", (project_id, after, limit),
            ).fetchall()
        return [row[0] for row in rows]

    def registered_artifact_ids(self) -> set[str]:
        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute("SELECT artifact_id FROM gkb_artifacts").fetchall()
        return {str(row[0]) for row in rows}

    def cache_idempotency_receipts(self, receipts: Any) -> int:
        """Rebuild hashed PostgreSQL retry-cache rows from filesystem receipts."""

        self.verify_schema()
        cached = 0
        with self._connect() as conn:
            for receipt in receipts:
                artifact = conn.execute(
                    "SELECT content_hash FROM gkb_artifacts WHERE artifact_id = %s",
                    (receipt.artifact_id,),
                ).fetchone()
                if artifact is None or str(artifact[0]) != str(receipt.content_hash):
                    continue
                result = conn.execute(
                    """
                    INSERT INTO gkb_idempotency (
                        project_id, idempotency_key, artifact_id, content_hash
                    ) VALUES (%s, %s, %s, %s)
                    ON CONFLICT (project_id, idempotency_key) DO UPDATE SET
                        artifact_id = EXCLUDED.artifact_id,
                        content_hash = EXCLUDED.content_hash
                    """,
                    (
                        receipt.project_id,
                        receipt.key_hash,
                        receipt.artifact_id,
                        receipt.content_hash,
                    ),
                )
                cached += int(result.rowcount or 0)
        return cached

    def pending_compaction_days(self, *, before: date) -> list[tuple[str, date]]:
        """List commit partitions with no completed first-generation compaction."""

        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.project_id, (a.committed_at AT TIME ZONE 'UTC')::date AS day
                FROM gkb_artifacts a
                LEFT JOIN gkb_compaction_runs c
                  ON c.project_id = a.project_id
                 AND c.day = (a.committed_at AT TIME ZONE 'UTC')::date
                 AND c.generation = 1
                 AND c.status = 'complete'
                WHERE (a.committed_at AT TIME ZONE 'UTC')::date < %s
                  AND c.project_id IS NULL
                GROUP BY a.project_id, (a.committed_at AT TIME ZONE 'UTC')::date
                ORDER BY day, a.project_id
                """,
                (before,),
            ).fetchall()
        return [(str(row[0]), row[1]) for row in rows]

    def projects_for_day(self, day: date) -> list[str]:
        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT project_id
                FROM gkb_artifacts
                WHERE (committed_at AT TIME ZONE 'UTC')::date = %s
                ORDER BY project_id
                """,
                (day,),
            ).fetchall()
        return [str(row[0]) for row in rows]
