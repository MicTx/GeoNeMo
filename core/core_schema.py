# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core's tables: the access records and the status history (decision P47).

The access records live in the ``geonemo_agents`` schema and the status history in the
``telemetry`` schema, where they were first created. Core defines them here with the
same names and columns, created only if missing, so a deployment without the agent
service or monitoring parts can migrate. Those parts' own programs still create the same
tables if missing, so the order in which migrations run does not matter. The access
records may have a login of their own, which can use nothing else in that database
(decision P217).

Core also adds the catalog event feed's index here (decision P90), not in the catalog's
schema program, whose DDL the live rollout fingerprints (P27).
"""

from __future__ import annotations

from collections.abc import Iterable

ACCESS_SCHEMA = "geonemo_agents"
STATUS_SCHEMA = "telemetry"

ACCESS_STATEMENTS = (
    f"CREATE SCHEMA IF NOT EXISTS {ACCESS_SCHEMA}",
    f"""
    CREATE TABLE IF NOT EXISTS {ACCESS_SCHEMA}.access_records (
        kind text NOT NULL, key text NOT NULL, record jsonb NOT NULL,
        PRIMARY KEY(kind, key)
    )
    """,
)

_OBSERVATIONS = f'"{STATUS_SCHEMA}"."service_observations"'
_INCIDENTS = f'"{STATUS_SCHEMA}"."service_incidents"'
_TRACKERS = f'"{STATUS_SCHEMA}"."incident_state"'
_METADATA = f'"{STATUS_SCHEMA}"."monitor_meta"'

STATUS_STATEMENTS = (
    f'CREATE SCHEMA IF NOT EXISTS "{STATUS_SCHEMA}"',
    f"""
    CREATE TABLE IF NOT EXISTS {_OBSERVATIONS} (
        observation_id text PRIMARY KEY,
        service_id text NOT NULL,
        container_id text NOT NULL,
        display_name text NOT NULL,
        required boolean NOT NULL,
        state text NOT NULL,
        observed_at timestamptz NOT NULL,
        latency_ms double precision NOT NULL,
        detail text NOT NULL
    )
    """,
    f"CREATE INDEX IF NOT EXISTS service_observations_service_time_idx "
    f"ON {_OBSERVATIONS} (service_id, observed_at DESC, observation_id DESC)",
    f"""
    CREATE TABLE IF NOT EXISTS {_INCIDENTS} (
        incident_id text PRIMARY KEY,
        service_id text NOT NULL,
        opened_at timestamptz NOT NULL,
        detected_at timestamptz NOT NULL,
        recovered_at timestamptz,
        current_state text NOT NULL,
        worst_state text NOT NULL,
        status text NOT NULL
    )
    """,
    f"CREATE INDEX IF NOT EXISTS service_incidents_service_time_idx "
    f"ON {_INCIDENTS} (service_id, opened_at DESC)",
    f"""
    CREATE TABLE IF NOT EXISTS {_TRACKERS} (
        service_id text PRIMARY KEY,
        opening_state text,
        opening_count integer NOT NULL DEFAULT 0,
        opening_at timestamptz,
        opening_worst text,
        recovery_count integer NOT NULL DEFAULT 0,
        recovery_at timestamptz,
        open_incident_id text
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {_METADATA} (
        key text PRIMARY KEY,
        value timestamptz NOT NULL
    )
    """,
)

_ACCESS_TABLES = ("access_records",)
_STATUS_TABLES = ("service_observations", "service_incidents", "incident_state", "monitor_meta")


def _connect(database_url: str):
    import psycopg

    return psycopg.connect(database_url, connect_timeout=5)


def _apply(database_url: str, statements: Iterable[str]) -> None:
    with _connect(database_url) as connection:
        for statement in statements:
            connection.execute(statement)


def _verify(database_url: str, schema: str, tables: Iterable[str]) -> None:
    names = tuple(tables)
    expressions = ", ".join(f"to_regclass('{schema}.{name}')::text" for name in names)
    with _connect(database_url) as connection:
        row = connection.execute(f"SELECT {expressions}").fetchone()  # noqa: S608
    if row is None or any(value is None for value in row):
        raise ConnectionError(
            f"core {schema} tables are unavailable; run 'geonemo-services database migrate'"
        )


# The catalog event feed reads one collection's outbox rows in revision order. The
# outbox and its trigger belong to the catalog's program; this index is core's.
EVENT_FEED_INDEX = "event_outbox_feed"
EVENT_FEED_INDEX_STATEMENT = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {EVENT_FEED_INDEX} ON catalog.event_outbox "
    "((record->>'collection'), ((record->>'revision')::bigint))"
)


def ensure_event_feed_index(settings) -> bool:
    """Create the catalog event feed's index if missing; False without a catalog outbox.

    The index is built concurrently, so writers to the outbox are never blocked and the
    same step runs in administration and online mode. A build that failed earlier leaves
    an invalid index, which is dropped and built again.
    """
    import psycopg

    with psycopg.connect(
        settings.resolve_catalog_migration_database_url(), connect_timeout=5, autocommit=True
    ) as connection:
        if connection.execute("SELECT to_regclass('catalog.event_outbox')").fetchone()[0] is None:
            return False
        row = connection.execute(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'catalog' AND c.relname = %s",
            (EVENT_FEED_INDEX,),
        ).fetchone()
        if row is not None and row[0]:
            return True
        if row is not None:
            connection.execute(f"DROP INDEX CONCURRENTLY IF EXISTS catalog.{EVENT_FEED_INDEX}")
        connection.execute(EVENT_FEED_INDEX_STATEMENT)
    return True


def access_login(settings) -> str | None:
    """The access records' own login, when one is configured apart from the agents runtime's.

    Every server process reads the access records through ``access_database_url``; a login
    named there that differs from the agents runtime login can use only those records
    (decision P217).
    """
    from psycopg.conninfo import conninfo_to_dict

    configured = getattr(settings, "access_database_url", None)
    value = configured.get_secret_value() if hasattr(configured, "get_secret_value") else None
    if not isinstance(value, str) or not value:
        return None
    access = conninfo_to_dict(value).get("user")
    agents = conninfo_to_dict(settings.resolve_agents_database_url()).get("user")
    return access if access and access != agents else None


def ensure_access_schema(settings) -> None:
    """Create the access records, and let the access login, if any, use only them."""
    _apply(settings.resolve_agents_migration_database_url(), ACCESS_STATEMENTS)
    grant_access_login(settings)


def grant_access_login(settings) -> bool:
    """Grant the access records' own login those records and nothing else (P217).

    Additive and safe online: it changes only privileges. False when no such login is
    configured. The login itself is created by PostgreSQL provisioning (the image's
    initialization script, or the live rollout); a missing one is an error that names it.
    """
    login = access_login(settings)
    if login is None:
        return False
    import psycopg
    from psycopg import sql

    with _connect(settings.resolve_agents_migration_database_url()) as connection:
        exists = connection.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s", (login,)
        ).fetchone()
        if exists is None:
            raise ConnectionError(
                f"the access records login {login} does not exist; provision it first"
            )
        database = connection.info.dbname
        for statement in (
            "GRANT CONNECT ON DATABASE {database} TO {login}",
            "GRANT USAGE ON SCHEMA {schema} TO {login}",
            "GRANT SELECT, INSERT, UPDATE, DELETE ON {schema}.access_records TO {login}",
        ):
            try:
                connection.execute(
                    sql.SQL(statement).format(
                        database=sql.Identifier(database),
                        schema=sql.Identifier(ACCESS_SCHEMA),
                        login=sql.Identifier(login),
                    )
                )
            except psycopg.Error as exc:
                raise ConnectionError(f"granting the access records login failed: {exc}") from exc
    return True


def verify_access_schema(settings) -> None:
    _verify(settings.resolve_agents_migration_database_url(), ACCESS_SCHEMA, _ACCESS_TABLES)


def ensure_status_schema(settings) -> None:
    _apply(settings.resolve_telemetry_migration_database_url(), STATUS_STATEMENTS)


def verify_status_schema(settings) -> None:
    _verify(settings.resolve_telemetry_migration_database_url(), STATUS_SCHEMA, _STATUS_TABLES)


__all__ = [
    "ACCESS_STATEMENTS",
    "EVENT_FEED_INDEX_STATEMENT",
    "STATUS_STATEMENTS",
    "access_login",
    "ensure_access_schema",
    "ensure_event_feed_index",
    "ensure_status_schema",
    "grant_access_login",
    "verify_access_schema",
    "verify_status_schema",
]
