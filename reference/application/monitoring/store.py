# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend-neutral telemetry storage with memory and lazy Postgres implementations.

It holds error records and operational events. Status history (observations, incidents
and process heartbeats) is core's (``geonemo.core.status_store``, #92). This module's
schema program still creates the status tables if missing, with core's definitions (P47).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import RLock
from typing import Any, Protocol, runtime_checkable

from geonemo.client.operational_records import (
    ErrorRecord,
    OperationalEvent,
    bounded_page,
    normalize_time_range,
    parse_utc,
)
from geonemo.core.health import Page, ProbeState

# The live rollout fingerprints this module's constants and ``ensure_schema`` (decisions P27,
# P64), so the constants stay as they are, including those the status code used before it
# moved to core (#92).
_NON_READY = {ProbeState.DEGRADED, ProbeState.FAILED}
_RANK = {ProbeState.DEGRADED: 1, ProbeState.FAILED: 2}
_SCHEMA_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
MAX_STATUS_SERVICES = 128
MAX_INCIDENT_RANGE_DAYS = 366


@dataclass(frozen=True)
class RetentionPruneResult:
    """Counts removed by one idempotent telemetry retention cycle."""

    errors: int = 0
    events: int = 0
    observations: int = 0
    closed_incidents: int = 0

    @property
    def total(self) -> int:
        return self.errors + self.events + self.observations + self.closed_incidents

    def as_dict(self) -> dict[str, int]:
        return {
            "errors": self.errors,
            "events": self.events,
            "observations": self.observations,
            "closed_incidents": self.closed_incidents,
            "total": self.total,
        }


@runtime_checkable
class TelemetryStore(Protocol):
    """Persistent contract consumed by API routers and local reporters."""

    def append_error(self, record: ErrorRecord) -> bool: ...

    def capture_internal_error(self, record: dict[str, Any]) -> None: ...

    def ping(self) -> bool: ...

    def get_error(self, error_id: str) -> ErrorRecord | None: ...

    def list_errors(
        self,
        *,
        severity: str | None = None,
        component: str | None = None,
        project_id: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        service_id: str | None = None,
        job_id: str | None = None,
        error_id: str | None = None,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ErrorRecord]: ...

    def append_event(self, event: OperationalEvent) -> bool: ...

    def get_event(self, event_id: str) -> OperationalEvent | None: ...

    def list_events(
        self,
        *,
        service_id: str | None = None,
        event_type: str | None = None,
        outcome: str | None = None,
        project_id: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        job_id: str | None = None,
        error_id: str | None = None,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[OperationalEvent]: ...

    def prune(self) -> RetentionPruneResult: ...

    def close(self) -> None: ...


class InMemoryTelemetryStore:
    """Thread-safe deterministic store for offline tests and ephemeral development."""

    def __init__(
        self,
        *,
        error_max_records: int = 2_000,
        error_retention_days: int = 14,
        event_max_records: int = 10_000,
        event_retention_days: int = 30,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.error_max_records = max(1, min(error_max_records, 1_000_000))
        self.error_retention_days = max(0, min(error_retention_days, 3_650))
        self.event_max_records = max(1, min(event_max_records, 1_000_000))
        self.event_retention_days = max(0, min(event_retention_days, 3_650))
        self._clock = clock
        self._lock = RLock()
        self._errors: dict[str, ErrorRecord] = {}
        self._events: dict[str, OperationalEvent] = {}

    def _now(self) -> datetime:
        return parse_utc(self._clock())

    def append_error(self, record: ErrorRecord) -> bool:
        with self._lock:
            persisted = record.id not in self._errors
            self._errors.setdefault(record.id, record)
            self._prune_errors_locked(self._now())
            return persisted

    def capture_internal_error(self, record: dict[str, Any]) -> None:
        context = record.get("context") if isinstance(record.get("context"), dict) else {}
        self.append_error(
            ErrorRecord.from_mapping(
                {
                    "severity": record.get("severity", "error"),
                    "component": record.get("component", "unknown"),
                    "operation": record.get("operation", "unknown"),
                    "exception_type": record.get("error_type", "Exception"),
                    "message": record.get("message", ""),
                    **{
                        key: context.get(key)
                        for key in (
                            "project_id",
                            "request_id",
                            "run_id",
                            "session_id",
                            "service_id",
                            "job_id",
                            "trace_id",
                            "span_id",
                        )
                    },
                }
            )
        )

    def ping(self) -> bool:
        return True

    def get_error(self, error_id: str) -> ErrorRecord | None:
        with self._lock:
            return self._errors.get(error_id)

    def list_errors(
        self,
        *,
        severity: str | None = None,
        component: str | None = None,
        project_id: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        service_id: str | None = None,
        job_id: str | None = None,
        error_id: str | None = None,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ErrorRecord]:
        normalized_from, normalized_to = normalize_time_range(from_time, to_time)
        limit, offset = bounded_page(limit, offset)
        filters = {
            "severity": severity,
            "component": component,
            "project_id": project_id,
            "trace_id": trace_id,
            "span_id": span_id,
            "request_id": request_id,
            "run_id": run_id,
            "session_id": session_id,
            "service_id": service_id,
            "job_id": job_id,
            "id": error_id,
        }
        with self._lock:
            items = [
                item
                for item in self._errors.values()
                if all(
                    value is None or getattr(item, name) == value for name, value in filters.items()
                )
                and (normalized_from is None or item.timestamp >= normalized_from)
                and (normalized_to is None or item.timestamp <= normalized_to)
            ]
        items.sort(key=lambda item: (item.timestamp, item.id), reverse=True)
        return Page(items[offset : offset + limit], limit, offset, len(items))

    def append_event(self, event: OperationalEvent) -> bool:
        with self._lock:
            persisted = event.id not in self._events
            self._events.setdefault(event.id, event)
            self._prune_events_locked(self._now())
            return persisted

    def get_event(self, event_id: str) -> OperationalEvent | None:
        with self._lock:
            return self._events.get(event_id)

    def list_events(
        self,
        *,
        service_id: str | None = None,
        event_type: str | None = None,
        outcome: str | None = None,
        project_id: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        job_id: str | None = None,
        error_id: str | None = None,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[OperationalEvent]:
        normalized_from, normalized_to = normalize_time_range(from_time, to_time)
        limit, offset = bounded_page(limit, offset)
        filters = {
            "service_id": service_id,
            "event_type": event_type,
            "outcome": outcome,
            "project_id": project_id,
            "trace_id": trace_id,
            "span_id": span_id,
            "request_id": request_id,
            "run_id": run_id,
            "session_id": session_id,
            "job_id": job_id,
            "error_id": error_id,
        }
        with self._lock:
            items = [
                item
                for item in self._events.values()
                if all(
                    value is None or getattr(item, name) == value for name, value in filters.items()
                )
                and (normalized_from is None or item.timestamp >= normalized_from)
                and (normalized_to is None or item.timestamp <= normalized_to)
            ]
        items.sort(key=lambda item: (item.timestamp, item.id), reverse=True)
        return Page(items[offset : offset + limit], limit, offset, len(items))

    def _prune_errors_locked(self, now: datetime) -> int:
        before_errors = len(self._errors)
        if self.error_retention_days:
            cutoff = now - timedelta(days=self.error_retention_days)
            self._errors = {
                key: value
                for key, value in self._errors.items()
                if parse_utc(value.timestamp) >= cutoff
            }
        keep_errors = sorted(
            self._errors.values(), key=lambda item: (item.timestamp, item.id), reverse=True
        )[: self.error_max_records]
        self._errors = {item.id: item for item in keep_errors}
        return before_errors - len(self._errors)

    def _prune_events_locked(self, now: datetime) -> int:
        before_events = len(self._events)
        if self.event_retention_days:
            cutoff = now - timedelta(days=self.event_retention_days)
            self._events = {
                key: value
                for key, value in self._events.items()
                if parse_utc(value.timestamp) >= cutoff
            }
        keep_events = sorted(
            self._events.values(), key=lambda item: (item.timestamp, item.id), reverse=True
        )[: self.event_max_records]
        self._events = {item.id: item for item in keep_events}
        return before_events - len(self._events)

    def _prune_locked(self, now: datetime) -> RetentionPruneResult:
        return RetentionPruneResult(
            errors=self._prune_errors_locked(now),
            events=self._prune_events_locked(now),
        )

    def prune(self) -> RetentionPruneResult:
        """Apply all configured limits even when no new records arrive."""

        with self._lock:
            return self._prune_locked(self._now())

    def close(self) -> None:
        return None


class PostgresTelemetryStore:
    """Bounded Postgres store requiring an explicitly migrated schema."""

    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "telemetry",
        error_max_records: int = 2_000,
        error_retention_days: int = 14,
        event_max_records: int = 10_000,
        event_retention_days: int = 30,
        connect_timeout_seconds: int = 5,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not dsn:
            raise ValueError("Postgres telemetry DSN must not be empty")
        if not _SCHEMA_NAME.fullmatch(schema):
            raise ValueError("telemetry schema must be a safe lowercase Postgres identifier")
        self.dsn = dsn
        self.schema = schema
        self.error_max_records = max(1, min(error_max_records, 1_000_000))
        self.error_retention_days = max(0, min(error_retention_days, 3_650))
        self.event_max_records = max(1, min(event_max_records, 1_000_000))
        self.event_retention_days = max(0, min(event_retention_days, 3_650))
        self.connect_timeout_seconds = max(1, min(int(connect_timeout_seconds), 60))
        self._clock = clock
        self._schema_lock = RLock()
        self._schema_initialized = False
        self._schema_verified = False

    def _table(self, name: str) -> str:
        return f'"{self.schema}"."{name}"'

    def _connect(self) -> Any:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "Postgres telemetry requires the geonemo-services gkb extra"
            ) from exc
        return psycopg.connect(
            self.dsn,
            connect_timeout=self.connect_timeout_seconds,
            row_factory=dict_row,
        )

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _now(self) -> datetime:
        return parse_utc(self._clock())

    def verify_schema(self) -> None:
        """Verify required telemetry relations without executing schema DDL."""

        if self._schema_verified:
            return
        names = (
            "error_records",
            "operational_events",
            "service_observations",
            "service_incidents",
            "incident_state",
            "monitor_meta",
        )
        expressions = ", ".join(
            f"to_regclass('{self.schema}.{name}')::text AS relation_{index}"
            for index, name in enumerate(names)
        )
        expressions += (
            ", EXISTS (SELECT 1 FROM information_schema.columns "
            f"WHERE table_schema='{self.schema}' AND table_name='error_records' "
            "AND column_name='project_id') AS errors_project_id"
            ", EXISTS (SELECT 1 FROM information_schema.columns "
            f"WHERE table_schema='{self.schema}' AND table_name='operational_events' "
            "AND column_name='project_id') AS events_project_id"
        )
        with self._connection() as connection:
            row = connection.execute(f"SELECT {expressions}").fetchone()  # noqa: S608
        values = tuple(row.values()) if isinstance(row, dict) else tuple(row or ())
        if (
            len(values) != len(names) + 2
            or any(value is None for value in values[: len(names)])
            or not all(values[len(names) :])
        ):
            raise ConnectionError(
                "telemetry schema is unavailable or incompatible; "
                "run 'geonemo-services database migrate'"
            )
        self._schema_verified = True

    def ensure_schema(self) -> None:
        if self._schema_initialized:
            return
        with self._schema_lock:
            if self._schema_initialized:
                return
            errors = self._table("error_records")
            events = self._table("operational_events")
            observations = self._table("service_observations")
            incidents = self._table("service_incidents")
            trackers = self._table("incident_state")
            metadata = self._table("monitor_meta")
            statements = (
                f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"',
                f"""
                CREATE TABLE IF NOT EXISTS {errors} (
                    id text PRIMARY KEY,
                    recorded_at timestamptz NOT NULL,
                    severity text NOT NULL,
                    component text NOT NULL,
                    operation text NOT NULL,
                    exception_type text NOT NULL,
                    message text NOT NULL,
                    causal_chain jsonb NOT NULL,
                    stack_trace text NOT NULL,
                    project_id text NOT NULL DEFAULT 'default',
                    request_id text,
                    run_id text,
                    session_id text,
                    service_id text,
                    job_id text,
                    trace_id text,
                    span_id text
                )
                """,
                f"CREATE INDEX IF NOT EXISTS error_records_time_idx "
                f"ON {errors} (recorded_at DESC, id DESC)",
                f"CREATE INDEX IF NOT EXISTS error_records_service_time_idx "
                f"ON {errors} (service_id, recorded_at DESC)",
                f"ALTER TABLE {errors} ADD COLUMN IF NOT EXISTS "
                "project_id text NOT NULL DEFAULT 'default'",
                f"CREATE INDEX IF NOT EXISTS error_records_project_time_idx "
                f"ON {errors} (project_id, recorded_at DESC)",
                f"""
                CREATE TABLE IF NOT EXISTS {events} (
                    id text PRIMARY KEY,
                    occurred_at timestamptz NOT NULL,
                    event_type text NOT NULL,
                    severity text NOT NULL,
                    service_id text NOT NULL,
                    component text NOT NULL,
                    operation text NOT NULL,
                    outcome text NOT NULL,
                    message text NOT NULL,
                    project_id text NOT NULL DEFAULT 'default',
                    request_id text,
                    run_id text,
                    session_id text,
                    job_id text,
                    error_id text,
                    trace_id text,
                    span_id text,
                    duration_ms double precision,
                    retry_count bigint,
                    input_tokens bigint,
                    output_tokens bigint,
                    cost_usd double precision,
                    attributes jsonb NOT NULL
                )
                """,
                f"CREATE INDEX IF NOT EXISTS operational_events_time_idx "
                f"ON {events} (occurred_at DESC, id DESC)",
                f"CREATE INDEX IF NOT EXISTS operational_events_service_time_idx "
                f"ON {events} (service_id, occurred_at DESC)",
                f"ALTER TABLE {events} ADD COLUMN IF NOT EXISTS "
                "project_id text NOT NULL DEFAULT 'default'",
                f"CREATE INDEX IF NOT EXISTS operational_events_project_time_idx "
                f"ON {events} (project_id, occurred_at DESC)",
                f"CREATE INDEX IF NOT EXISTS operational_events_error_idx ON {events} (error_id)",
                f"""
                CREATE TABLE IF NOT EXISTS {observations} (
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
                f"ON {observations} (service_id, observed_at DESC, observation_id DESC)",
                f"""
                CREATE TABLE IF NOT EXISTS {incidents} (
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
                f"ON {incidents} (service_id, opened_at DESC)",
                f"""
                CREATE TABLE IF NOT EXISTS {trackers} (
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
                CREATE TABLE IF NOT EXISTS {metadata} (
                    key text PRIMARY KEY,
                    value timestamptz NOT NULL
                )
                """,
            )
            with self._connection() as connection:
                for statement in statements:
                    connection.execute(statement)
            self._schema_initialized = True
            self._schema_verified = True

    @staticmethod
    def _error_from_row(row: dict[str, Any]) -> ErrorRecord:
        values = dict(row)
        values["timestamp"] = values.pop("recorded_at")
        chain = values.get("causal_chain")
        if isinstance(chain, str):
            values["causal_chain"] = json.loads(chain)
        return ErrorRecord.from_mapping(values)

    @staticmethod
    def _event_from_row(row: dict[str, Any]) -> OperationalEvent:
        values = dict(row)
        values["timestamp"] = values.pop("occurred_at")
        attributes = values.get("attributes")
        if isinstance(attributes, str):
            values["attributes"] = json.loads(attributes)
        return OperationalEvent.from_mapping(values)

    def append_error(self, record: ErrorRecord) -> bool:
        self.verify_schema()
        table = self._table("error_records")
        with self._connection() as connection:
            inserted = connection.execute(
                f"""
                INSERT INTO {table}
                (id, recorded_at, severity, component, operation, exception_type, message,
                 causal_chain, stack_trace, project_id, request_id, run_id, session_id, service_id,
                 job_id, trace_id, span_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                RETURNING id
                """,
                (
                    record.id,
                    parse_utc(record.timestamp),
                    record.severity,
                    record.component,
                    record.operation,
                    record.exception_type,
                    record.message,
                    json.dumps(record.causal_chain, separators=(",", ":")),
                    record.stack_trace,
                    record.project_id,
                    record.request_id,
                    record.run_id,
                    record.session_id,
                    record.service_id,
                    record.job_id,
                    record.trace_id,
                    record.span_id,
                ),
            ).fetchone()
            if self.error_retention_days:
                connection.execute(
                    f"DELETE FROM {table} WHERE recorded_at < %s",
                    (self._now() - timedelta(days=self.error_retention_days),),
                )
            connection.execute(
                f"""
                DELETE FROM {table} WHERE id IN (
                    SELECT id FROM {table}
                    ORDER BY recorded_at DESC, id DESC OFFSET %s
                )
                """,
                (self.error_max_records,),
            )
            return inserted is not None

    def capture_internal_error(self, record: dict[str, Any]) -> None:
        context = record.get("context") if isinstance(record.get("context"), dict) else {}
        self.append_error(
            ErrorRecord.from_mapping(
                {
                    "severity": record.get("severity", "error"),
                    "component": record.get("component", "unknown"),
                    "operation": record.get("operation", "unknown"),
                    "exception_type": record.get("error_type", "Exception"),
                    "message": record.get("message", ""),
                    **{
                        key: context.get(key)
                        for key in (
                            "project_id",
                            "request_id",
                            "run_id",
                            "session_id",
                            "service_id",
                            "job_id",
                            "trace_id",
                            "span_id",
                        )
                    },
                }
            )
        )

    def ping(self) -> bool:
        self.verify_schema()
        with self._connection() as connection:
            row = connection.execute("SELECT 1 AS ready").fetchone()
        return bool(row and row["ready"] == 1)

    def get_error(self, error_id: str) -> ErrorRecord | None:
        self.verify_schema()
        table = self._table("error_records")
        with self._connection() as connection:
            row = connection.execute(f"SELECT * FROM {table} WHERE id=%s", (error_id,)).fetchone()
        return self._error_from_row(row) if row else None

    def list_errors(
        self,
        *,
        severity: str | None = None,
        component: str | None = None,
        project_id: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        service_id: str | None = None,
        job_id: str | None = None,
        error_id: str | None = None,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ErrorRecord]:
        self.verify_schema()
        table = self._table("error_records")
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("severity", severity),
            ("component", component),
            ("project_id", project_id),
            ("trace_id", trace_id),
            ("span_id", span_id),
            ("request_id", request_id),
            ("run_id", run_id),
            ("session_id", session_id),
            ("service_id", service_id),
            ("job_id", job_id),
            ("id", error_id),
        ):
            if value:
                clauses.append(f"{column}=%s")
                params.append(value)
        normalized_from, normalized_to = normalize_time_range(from_time, to_time)
        if normalized_from:
            clauses.append("recorded_at >= %s")
            params.append(parse_utc(normalized_from))
        if normalized_to:
            clauses.append("recorded_at <= %s")
            params.append(parse_utc(normalized_to))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        limit, offset = bounded_page(limit, offset)
        with self._connection() as connection:
            total_row = connection.execute(
                f"SELECT count(*) AS total FROM {table}{where}", params
            ).fetchone()
            rows = connection.execute(
                f"SELECT * FROM {table}{where} "
                "ORDER BY recorded_at DESC, id DESC LIMIT %s OFFSET %s",
                (*params, limit, offset),
            ).fetchall()
        return Page(
            [self._error_from_row(row) for row in rows],
            limit,
            offset,
            int(total_row["total"]),
        )

    def append_event(self, event: OperationalEvent) -> bool:
        self.verify_schema()
        table = self._table("operational_events")
        with self._connection() as connection:
            inserted = connection.execute(
                f"""
                INSERT INTO {table}
                (id, occurred_at, event_type, severity, service_id, component, operation,
                 outcome, message, project_id, request_id, run_id, session_id, job_id, error_id,
                 trace_id, span_id, duration_ms, retry_count, input_tokens, output_tokens,
                 cost_usd, attributes)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (id) DO NOTHING
                RETURNING id
                """,
                (
                    event.id,
                    parse_utc(event.timestamp),
                    event.event_type,
                    event.severity,
                    event.service_id,
                    event.component,
                    event.operation,
                    event.outcome,
                    event.message,
                    event.project_id,
                    event.request_id,
                    event.run_id,
                    event.session_id,
                    event.job_id,
                    event.error_id,
                    event.trace_id,
                    event.span_id,
                    event.duration_ms,
                    event.retry_count,
                    event.input_tokens,
                    event.output_tokens,
                    event.cost_usd,
                    json.dumps(event.attributes, sort_keys=True, separators=(",", ":")),
                ),
            ).fetchone()
            if self.event_retention_days:
                connection.execute(
                    f"DELETE FROM {table} WHERE occurred_at < %s",
                    (self._now() - timedelta(days=self.event_retention_days),),
                )
            connection.execute(
                f"""
                DELETE FROM {table} WHERE id IN (
                    SELECT id FROM {table}
                    ORDER BY occurred_at DESC, id DESC OFFSET %s
                )
                """,
                (self.event_max_records,),
            )
            return inserted is not None

    def get_event(self, event_id: str) -> OperationalEvent | None:
        self.verify_schema()
        table = self._table("operational_events")
        with self._connection() as connection:
            row = connection.execute(f"SELECT * FROM {table} WHERE id=%s", (event_id,)).fetchone()
        return self._event_from_row(row) if row else None

    def list_events(
        self,
        *,
        service_id: str | None = None,
        event_type: str | None = None,
        outcome: str | None = None,
        project_id: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        job_id: str | None = None,
        error_id: str | None = None,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[OperationalEvent]:
        self.verify_schema()
        table = self._table("operational_events")
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("service_id", service_id),
            ("event_type", event_type),
            ("outcome", outcome),
            ("project_id", project_id),
            ("trace_id", trace_id),
            ("span_id", span_id),
            ("request_id", request_id),
            ("run_id", run_id),
            ("session_id", session_id),
            ("job_id", job_id),
            ("error_id", error_id),
        ):
            if value:
                clauses.append(f"{column}=%s")
                params.append(value)
        normalized_from, normalized_to = normalize_time_range(from_time, to_time)
        if normalized_from:
            clauses.append("occurred_at >= %s")
            params.append(parse_utc(normalized_from))
        if normalized_to:
            clauses.append("occurred_at <= %s")
            params.append(parse_utc(normalized_to))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        limit, offset = bounded_page(limit, offset)
        with self._connection() as connection:
            total_row = connection.execute(
                f"SELECT count(*) AS total FROM {table}{where}", params
            ).fetchone()
            rows = connection.execute(
                f"SELECT * FROM {table}{where} "
                "ORDER BY occurred_at DESC, id DESC LIMIT %s OFFSET %s",
                (*params, limit, offset),
            ).fetchall()
        return Page(
            [self._event_from_row(row) for row in rows],
            limit,
            offset,
            int(total_row["total"]),
        )

    def prune(self) -> RetentionPruneResult:
        """Apply age and count retention in one transaction."""

        self.verify_schema()
        now = self._now()
        errors = self._table("error_records")
        events = self._table("operational_events")
        deleted = {"errors": 0, "events": 0}

        def delete_count(result: Any) -> int:
            return max(0, int(result.rowcount or 0))

        with self._connection() as connection:
            if self.error_retention_days:
                result = connection.execute(
                    f"DELETE FROM {errors} WHERE recorded_at < %s",
                    (now - timedelta(days=self.error_retention_days),),
                )
                deleted["errors"] += delete_count(result)
            result = connection.execute(
                f"""
                DELETE FROM {errors} WHERE id IN (
                    SELECT id FROM {errors}
                    ORDER BY recorded_at DESC, id DESC OFFSET %s
                )
                """,
                (self.error_max_records,),
            )
            deleted["errors"] += delete_count(result)

            if self.event_retention_days:
                result = connection.execute(
                    f"DELETE FROM {events} WHERE occurred_at < %s",
                    (now - timedelta(days=self.event_retention_days),),
                )
                deleted["events"] += delete_count(result)
            result = connection.execute(
                f"""
                DELETE FROM {events} WHERE id IN (
                    SELECT id FROM {events}
                    ORDER BY occurred_at DESC, id DESC OFFSET %s
                )
                """,
                (self.event_max_records,),
            )
            deleted["events"] += delete_count(result)

        return RetentionPruneResult(**deleted)

    def close(self) -> None:
        """Connections are short-lived; retained for lifecycle symmetry."""
