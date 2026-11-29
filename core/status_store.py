# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core's status store: service observations, incidents and process heartbeats (#92).

It reads and writes the status-history tables that core defines (``core_schema.py``,
decision P47), in the ``telemetry`` schema where they were first created. The health
monitor records each cycle's observations here, the status API reads them, and every
background process records its heartbeat here. Until #92 this code was part of the
monitoring part's telemetry store; the tables, their columns and the stored values are
unchanged.

Heartbeats are rows of the monitor metadata table: one per process, holding the time of
its newest heartbeat.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from threading import RLock
from typing import Any

from geonemo.client.operational_records import bounded_page, normalize_time_range, parse_utc

from .health import (
    MAX_INCIDENT_RANGE_DAYS,
    IncidentStatus,
    Page,
    ProbeState,
    ServiceIncident,
    ServiceObservation,
    ServiceWindowSnapshot,
    SummarySnapshot,
    WindowStats,
)

_NON_READY = {ProbeState.DEGRADED, ProbeState.FAILED}
_RANK = {ProbeState.DEGRADED: 1, ProbeState.FAILED: 2}
_SCHEMA_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
MAX_STATUS_SERVICES = 128
STATUS_TABLES = ("service_observations", "service_incidents", "incident_state", "monitor_meta")
# Monitor metadata keys: ``last_cycle_at`` for the newest monitor cycle, and one heartbeat
# per process under this prefix.
_HEARTBEAT_PREFIX = "heartbeat:"


def _heartbeat_key(service_id: str) -> str:
    if not service_id:
        raise ValueError("a heartbeat needs a service id")
    return _HEARTBEAT_PREFIX + service_id


@dataclass
class _IncidentTracker:
    opening_state: str | None = None
    opening_count: int = 0
    opening_at: str | None = None
    opening_worst: str | None = None
    recovery_count: int = 0
    recovery_at: str | None = None
    open_incident_id: str | None = None


def _advance_incident(
    tracker: _IncidentTracker,
    observation: ServiceObservation,
    incident: ServiceIncident | None,
) -> tuple[_IncidentTracker, ServiceIncident | None]:
    """Apply the three-observation open/recovery hysteresis."""

    state = observation.state
    observed_at = observation.observed_at
    if state in {ProbeState.UNKNOWN, ProbeState.DISABLED}:
        tracker.opening_state = None
        tracker.opening_count = 0
        tracker.opening_at = None
        tracker.opening_worst = None
        tracker.recovery_count = 0
        tracker.recovery_at = None
        return tracker, incident

    if state in _NON_READY:
        tracker.recovery_count = 0
        tracker.recovery_at = None
        if tracker.open_incident_id and incident is not None:
            worst = incident.worst_state
            if _RANK[state] > _RANK[worst]:
                worst = state
            return tracker, replace(incident, current_state=state, worst_state=worst)

        tracker.opening_count += 1
        tracker.opening_at = tracker.opening_at or observed_at
        prior_worst = ProbeState(tracker.opening_worst) if tracker.opening_worst else state
        tracker.opening_worst = (
            state.value if _RANK[state] > _RANK[prior_worst] else prior_worst.value
        )
        tracker.opening_state = state.value
        if tracker.opening_count >= 3:
            incident_id = f"inc-{observation.service_id}-{tracker.opening_at}"
            incident = ServiceIncident(
                incident_id=incident_id,
                service_id=observation.service_id,
                opened_at=tracker.opening_at,
                detected_at=observed_at,
                recovered_at=None,
                current_state=state,
                worst_state=ProbeState(tracker.opening_worst),
                status=IncidentStatus.OPEN,
            )
            tracker.open_incident_id = incident_id
            tracker.opening_state = None
            tracker.opening_count = 0
            tracker.opening_at = None
            tracker.opening_worst = None
        return tracker, incident

    tracker.opening_state = None
    tracker.opening_count = 0
    tracker.opening_at = None
    tracker.opening_worst = None
    if state is ProbeState.READY and tracker.open_incident_id and incident is not None:
        tracker.recovery_count += 1
        tracker.recovery_at = tracker.recovery_at or observed_at
        if tracker.recovery_count >= 3:
            incident = replace(
                incident,
                recovered_at=tracker.recovery_at,
                current_state=ProbeState.READY,
                status=IncidentStatus.CLOSED,
            )
            tracker.open_incident_id = None
            tracker.recovery_count = 0
            tracker.recovery_at = None
    elif not tracker.open_incident_id:
        tracker.recovery_count = 0
        tracker.recovery_at = None
    return tracker, incident


def _window_stats_from_observations(
    observations: Iterable[ServiceObservation],
    *,
    start: datetime,
    end: datetime,
    stale_after_seconds: float,
) -> WindowStats:
    start = parse_utc(start)
    end = parse_utc(end)
    if end < start:
        raise ValueError("status window start must not follow end")
    samples = sorted(observations, key=lambda item: (item.observed_at, item.id))
    raw: list[tuple[datetime, datetime, ProbeState]] = []
    for index, sample in enumerate(samples):
        observed = parse_utc(sample.observed_at)
        next_at = parse_utc(samples[index + 1].observed_at) if index + 1 < len(samples) else end
        segment_start = max(start, observed)
        segment_end = min(
            end,
            next_at,
            observed + timedelta(seconds=stale_after_seconds),
        )
        if segment_end > segment_start:
            raw.append((segment_start, segment_end, sample.state))

    timeline: list[dict[str, str]] = []
    cursor = start
    durations = {state.value: 0.0 for state in ProbeState}

    def add(segment_start: datetime, segment_end: datetime, state: ProbeState) -> None:
        if segment_end <= segment_start:
            return
        durations[state.value] += (segment_end - segment_start).total_seconds()
        if (
            timeline
            and timeline[-1]["state"] == state.value
            and timeline[-1]["end"] == segment_start.isoformat()
        ):
            timeline[-1]["end"] = segment_end.isoformat()
        else:
            timeline.append(
                {
                    "start": segment_start.isoformat(),
                    "end": segment_end.isoformat(),
                    "state": state.value,
                }
            )

    for segment_start, segment_end, state in raw:
        if segment_start > cursor:
            add(cursor, segment_start, ProbeState.UNKNOWN)
        add(max(cursor, segment_start), segment_end, state)
        cursor = max(cursor, segment_end)
    if cursor < end:
        add(cursor, end, ProbeState.UNKNOWN)

    total = max(0.001, (end - start).total_seconds())
    observed = total - durations[ProbeState.UNKNOWN.value] - durations[ProbeState.DISABLED.value]
    ready = durations[ProbeState.READY.value]
    return WindowStats(
        coverage=round(observed / total, 6),
        availability=round(ready / observed, 6) if observed > 0 else None,
        proportions={name: round(value / total, 6) for name, value in durations.items()},
        timeline=timeline,
        total_seconds=total,
        observed_seconds=observed,
        ready_seconds=ready,
    )


class InMemoryStatusStore:
    """Thread-safe deterministic status store for offline tests and ephemeral development."""

    def __init__(
        self,
        *,
        stale_after_seconds: float = 180,
        observation_retention_days: int = 30,
        incident_retention_days: int = 365,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.stale_after_seconds = max(0.001, float(stale_after_seconds))
        self.observation_retention_days = max(1, min(observation_retention_days, 3_650))
        self.incident_retention_days = max(1, min(incident_retention_days, 3_650))
        self._clock = clock
        self._lock = RLock()
        self._observations: dict[str, ServiceObservation] = {}
        self._incidents: dict[str, ServiceIncident] = {}
        self._incident_trackers: dict[str, _IncidentTracker] = {}
        self._last_cycle_at: datetime | None = None
        self._heartbeats: dict[str, datetime] = {}

    def _now(self) -> datetime:
        return parse_utc(self._clock())

    def ping(self) -> bool:
        return True

    def record_heartbeat(self, service_id: str, *, observed_at: datetime | None = None) -> None:
        key = _heartbeat_key(service_id)
        timestamp = parse_utc(observed_at) if observed_at is not None else self._now()
        with self._lock:
            previous = self._heartbeats.get(key)
            self._heartbeats[key] = max(previous, timestamp) if previous else timestamp

    def latest_heartbeat(self, service_id: str) -> datetime | None:
        with self._lock:
            return self._heartbeats.get(_heartbeat_key(service_id))

    def record_observations(
        self,
        observations: Iterable[ServiceObservation],
        *,
        cycle_at: str | datetime | None = None,
    ) -> None:
        ordered = sorted(observations, key=lambda item: (item.observed_at, item.id))
        cycle = parse_utc(cycle_at) if cycle_at is not None else self._now()
        with self._lock:
            for observation in ordered:
                if observation.id in self._observations:
                    continue
                self._observations[observation.id] = observation
                tracker = self._incident_trackers.setdefault(
                    observation.service_id, _IncidentTracker()
                )
                incident = (
                    self._incidents.get(tracker.open_incident_id)
                    if tracker.open_incident_id
                    else None
                )
                tracker, incident = _advance_incident(tracker, observation, incident)
                self._incident_trackers[observation.service_id] = tracker
                if incident is not None:
                    self._incidents[incident.incident_id] = incident
            self._last_cycle_at = max(self._last_cycle_at, cycle) if self._last_cycle_at else cycle
            self._prune_status_locked(self._now())

    def _prune_status_locked(self, now: datetime) -> tuple[int, int]:
        before_observations = len(self._observations)
        observation_cutoff = now - timedelta(days=self.observation_retention_days)
        self._observations = {
            key: item
            for key, item in self._observations.items()
            if parse_utc(item.observed_at) >= observation_cutoff
        }

        before_incidents = len(self._incidents)
        incident_cutoff = now - timedelta(days=self.incident_retention_days)
        self._incidents = {
            key: item
            for key, item in self._incidents.items()
            if item.status is IncidentStatus.OPEN
            or item.recovered_at is None
            or parse_utc(item.recovered_at) >= incident_cutoff
        }
        return (
            before_observations - len(self._observations),
            before_incidents - len(self._incidents),
        )

    def prune(self) -> dict[str, int]:
        """Apply the configured retention even when no new observations arrive."""

        with self._lock:
            observations, closed_incidents = self._prune_status_locked(self._now())
        return {"observations": observations, "closed_incidents": closed_incidents}

    def last_cycle_at(self) -> datetime | None:
        with self._lock:
            return self._last_cycle_at

    def list_service_ids(self, *, limit: int = MAX_STATUS_SERVICES) -> list[str]:
        limit = max(1, min(int(limit), MAX_STATUS_SERVICES))
        with self._lock:
            return sorted({item.service_id for item in self._observations.values()})[:limit]

    def latest_observation(self, service_id: str) -> ServiceObservation | None:
        with self._lock:
            matches = [
                item for item in self._observations.values() if item.service_id == service_id
            ]
        return max(matches, key=lambda item: (item.observed_at, item.id)) if matches else None

    def list_observations(
        self,
        service_id: str,
        *,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ServiceObservation]:
        normalized_from, normalized_to = normalize_time_range(from_time, to_time)
        limit, offset = bounded_page(limit, offset)
        with self._lock:
            items = [
                item
                for item in self._observations.values()
                if item.service_id == service_id
                and (normalized_from is None or item.observed_at >= normalized_from)
                and (normalized_to is None or item.observed_at <= normalized_to)
            ]
        items.sort(key=lambda item: (item.observed_at, item.id), reverse=True)
        return Page(items[offset : offset + limit], limit, offset, len(items))

    def window_stats(
        self,
        service_id: str,
        *,
        start: datetime,
        end: datetime,
    ) -> WindowStats:
        start = parse_utc(start)
        end = parse_utc(end)
        with self._lock:
            matches = sorted(
                (item for item in self._observations.values() if item.service_id == service_id),
                key=lambda item: (item.observed_at, item.id),
            )
        before = [item for item in matches if parse_utc(item.observed_at) < start]
        within = [item for item in matches if start <= parse_utc(item.observed_at) <= end]
        samples = ([before[-1]] if before else []) + within
        return _window_stats_from_observations(
            samples,
            start=start,
            end=end,
            stale_after_seconds=self.stale_after_seconds,
        )

    def summary_snapshot(
        self,
        service_ids: Iterable[str] | None = None,
        *,
        start: datetime,
        end: datetime,
    ) -> SummarySnapshot:
        start = parse_utc(start)
        end = parse_utc(end)
        if end < start:
            raise ValueError("status window start must not follow end")
        with self._lock:
            requested = tuple(
                dict.fromkeys(
                    service_ids
                    if service_ids is not None
                    else sorted({item.service_id for item in self._observations.values()})
                )
            )
            if len(requested) > MAX_STATUS_SERVICES:
                raise ValueError(f"summary is limited to {MAX_STATUS_SERVICES} services")
            observations = list(self._observations.values())
            last_cycle = self._last_cycle_at
        services: dict[str, ServiceWindowSnapshot] = {}
        for service_id in requested:
            matches = sorted(
                (item for item in observations if item.service_id == service_id),
                key=lambda item: (item.observed_at, item.id),
            )
            before = [item for item in matches if parse_utc(item.observed_at) < start]
            within = [item for item in matches if start <= parse_utc(item.observed_at) <= end]
            samples = ([before[-1]] if before else []) + within
            services[service_id] = ServiceWindowSnapshot(
                latest=matches[-1] if matches else None,
                stats=_window_stats_from_observations(
                    samples,
                    start=start,
                    end=end,
                    stale_after_seconds=self.stale_after_seconds,
                ),
            )
        return SummarySnapshot(last_cycle_at=last_cycle, services=services)

    def list_incidents(
        self,
        *,
        service_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        state: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ServiceIncident]:
        if state is not None:
            state = IncidentStatus(state).value
        if start is not None and end is not None:
            normalize_time_range(start, end, max_days=MAX_INCIDENT_RANGE_DAYS)
        start = parse_utc(start) if start is not None else None
        end = parse_utc(end) if end is not None else None
        limit, offset = bounded_page(limit, offset)
        with self._lock:
            items = [
                item
                for item in self._incidents.values()
                if (service_id is None or item.service_id == service_id)
                and (
                    start is None
                    or item.recovered_at is None
                    or parse_utc(item.recovered_at) >= start
                )
                and (end is None or parse_utc(item.opened_at) <= end)
                and (state is None or item.status.value == state)
            ]
        items.sort(key=lambda item: (item.opened_at, item.incident_id), reverse=True)
        return Page(items[offset : offset + limit], limit, offset, len(items))

    def close(self) -> None:
        return None


class PostgresStatusStore:
    """Postgres status store over core's status-history tables; it never runs DDL."""

    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "telemetry",
        stale_after_seconds: float = 180,
        observation_retention_days: int = 30,
        incident_retention_days: int = 365,
        connect_timeout_seconds: int = 5,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not dsn:
            raise ValueError("Postgres status DSN must not be empty")
        if not _SCHEMA_NAME.fullmatch(schema):
            raise ValueError("status schema must be a safe lowercase Postgres identifier")
        self.dsn = dsn
        self.schema = schema
        self.stale_after_seconds = max(0.001, float(stale_after_seconds))
        self.observation_retention_days = max(1, min(observation_retention_days, 3_650))
        self.incident_retention_days = max(1, min(incident_retention_days, 3_650))
        self.connect_timeout_seconds = max(1, min(int(connect_timeout_seconds), 60))
        self._clock = clock
        self._schema_verified = False

    def _table(self, name: str) -> str:
        return f'"{self.schema}"."{name}"'

    def _connect(self) -> Any:
        import psycopg
        from psycopg.rows import dict_row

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
        """Verify the status-history tables without executing schema DDL."""

        if self._schema_verified:
            return
        expressions = ", ".join(
            f"to_regclass('{self.schema}.{name}')::text AS relation_{index}"
            for index, name in enumerate(STATUS_TABLES)
        )
        with self._connection() as connection:
            row = connection.execute(f"SELECT {expressions}").fetchone()  # noqa: S608
        values = tuple(row.values()) if isinstance(row, dict) else tuple(row or ())
        if len(values) != len(STATUS_TABLES) or any(value is None for value in values):
            raise ConnectionError(
                "status history tables are unavailable; run 'geonemo-services database migrate'"
            )
        self._schema_verified = True

    @staticmethod
    def _observation_from_row(row: dict[str, Any]) -> ServiceObservation:
        values = dict(row)
        values["id"] = values.pop("observation_id")
        return ServiceObservation.from_mapping(values)

    @staticmethod
    def _incident_from_row(row: dict[str, Any]) -> ServiceIncident:
        return ServiceIncident(**dict(row))

    def ping(self) -> bool:
        self.verify_schema()
        with self._connection() as connection:
            row = connection.execute("SELECT 1 AS ready").fetchone()
        return bool(row and row["ready"] == 1)

    def record_heartbeat(self, service_id: str, *, observed_at: datetime | None = None) -> None:
        self.verify_schema()
        timestamp = parse_utc(observed_at) if observed_at is not None else self._now()
        metadata = self._table("monitor_meta")
        with self._connection() as connection:
            connection.execute(
                f"""
                INSERT INTO {metadata} AS current (key, value) VALUES (%s, %s)
                ON CONFLICT (key) DO UPDATE
                SET value=GREATEST(current.value, EXCLUDED.value)
                """,
                (_heartbeat_key(service_id), timestamp),
            )

    def latest_heartbeat(self, service_id: str) -> datetime | None:
        self.verify_schema()
        metadata = self._table("monitor_meta")
        with self._connection() as connection:
            row = connection.execute(
                f"SELECT value FROM {metadata} WHERE key=%s",
                (_heartbeat_key(service_id),),
            ).fetchone()
        return parse_utc(row["value"]) if row else None

    @staticmethod
    def _tracker_from_row(row: dict[str, Any] | None) -> _IncidentTracker:
        if row is None:
            return _IncidentTracker()
        values = dict(row)
        values.pop("service_id", None)
        for name in ("opening_at", "recovery_at"):
            if values.get(name) is not None:
                values[name] = parse_utc(values[name]).isoformat()
        return _IncidentTracker(**values)

    def _record_incident_transition(
        self,
        connection: Any,
        observation: ServiceObservation,
    ) -> None:
        trackers = self._table("incident_state")
        incidents = self._table("service_incidents")
        connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (observation.service_id,))
        tracker_row = connection.execute(
            f"SELECT * FROM {trackers} WHERE service_id=%s FOR UPDATE",
            (observation.service_id,),
        ).fetchone()
        tracker = self._tracker_from_row(tracker_row)
        incident = None
        if tracker.open_incident_id:
            incident_row = connection.execute(
                f"SELECT * FROM {incidents} WHERE incident_id=%s FOR UPDATE",
                (tracker.open_incident_id,),
            ).fetchone()
            if incident_row:
                incident = self._incident_from_row(incident_row)
        tracker, incident = _advance_incident(tracker, observation, incident)
        if incident is not None:
            connection.execute(
                f"""
                INSERT INTO {incidents}
                (incident_id, service_id, opened_at, detected_at, recovered_at,
                 current_state, worst_state, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (incident_id) DO UPDATE SET
                  recovered_at=EXCLUDED.recovered_at,
                  current_state=EXCLUDED.current_state,
                  worst_state=EXCLUDED.worst_state,
                  status=EXCLUDED.status
                """,
                (
                    incident.incident_id,
                    incident.service_id,
                    parse_utc(incident.opened_at),
                    parse_utc(incident.detected_at),
                    parse_utc(incident.recovered_at) if incident.recovered_at else None,
                    incident.current_state.value,
                    incident.worst_state.value,
                    incident.status.value,
                ),
            )
        connection.execute(
            f"""
            INSERT INTO {trackers}
            (service_id, opening_state, opening_count, opening_at, opening_worst,
             recovery_count, recovery_at, open_incident_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (service_id) DO UPDATE SET
              opening_state=EXCLUDED.opening_state,
              opening_count=EXCLUDED.opening_count,
              opening_at=EXCLUDED.opening_at,
              opening_worst=EXCLUDED.opening_worst,
              recovery_count=EXCLUDED.recovery_count,
              recovery_at=EXCLUDED.recovery_at,
              open_incident_id=EXCLUDED.open_incident_id
            """,
            (
                observation.service_id,
                tracker.opening_state,
                tracker.opening_count,
                parse_utc(tracker.opening_at) if tracker.opening_at else None,
                tracker.opening_worst,
                tracker.recovery_count,
                parse_utc(tracker.recovery_at) if tracker.recovery_at else None,
                tracker.open_incident_id,
            ),
        )

    def record_observations(
        self,
        observations: Iterable[ServiceObservation],
        *,
        cycle_at: str | datetime | None = None,
    ) -> None:
        self.verify_schema()
        ordered = sorted(observations, key=lambda item: (item.observed_at, item.id))
        cycle = parse_utc(cycle_at) if cycle_at is not None else self._now()
        table = self._table("service_observations")
        incidents = self._table("service_incidents")
        metadata = self._table("monitor_meta")
        with self._connection() as connection:
            for observation in ordered:
                inserted = connection.execute(
                    f"""
                    INSERT INTO {table}
                    (observation_id, service_id, container_id, display_name, required,
                     state, observed_at, latency_ms, detail)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (observation_id) DO NOTHING
                    RETURNING observation_id
                    """,
                    (
                        observation.id,
                        observation.service_id,
                        observation.container_id,
                        observation.display_name,
                        observation.required,
                        observation.state.value,
                        parse_utc(observation.observed_at),
                        observation.latency_ms,
                        observation.detail,
                    ),
                ).fetchone()
                if inserted:
                    self._record_incident_transition(connection, observation)
            connection.execute(
                f"""
                INSERT INTO {metadata} AS current (key, value) VALUES ('last_cycle_at', %s)
                ON CONFLICT (key) DO UPDATE
                SET value=GREATEST(current.value, EXCLUDED.value)
                """,
                (cycle,),
            )
            connection.execute(
                f"DELETE FROM {table} WHERE observed_at < %s",
                (self._now() - timedelta(days=self.observation_retention_days),),
            )
            connection.execute(
                f"""
                DELETE FROM {incidents}
                WHERE status='closed' AND recovered_at < %s
                """,
                (self._now() - timedelta(days=self.incident_retention_days),),
            )

    def last_cycle_at(self) -> datetime | None:
        self.verify_schema()
        table = self._table("monitor_meta")
        with self._connection() as connection:
            row = connection.execute(
                f"SELECT value FROM {table} WHERE key='last_cycle_at'"
            ).fetchone()
        return parse_utc(row["value"]) if row else None

    def list_service_ids(self, *, limit: int = MAX_STATUS_SERVICES) -> list[str]:
        self.verify_schema()
        limit = max(1, min(int(limit), MAX_STATUS_SERVICES))
        table = self._table("service_observations")
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT DISTINCT service_id FROM {table} ORDER BY service_id LIMIT %s",
                (limit,),
            ).fetchall()
        return [str(row["service_id"]) for row in rows]

    def latest_observation(self, service_id: str) -> ServiceObservation | None:
        self.verify_schema()
        table = self._table("service_observations")
        with self._connection() as connection:
            row = connection.execute(
                f"""
                SELECT * FROM {table} WHERE service_id=%s
                ORDER BY observed_at DESC, observation_id DESC LIMIT 1
                """,
                (service_id,),
            ).fetchone()
        return self._observation_from_row(row) if row else None

    def list_observations(
        self,
        service_id: str,
        *,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ServiceObservation]:
        self.verify_schema()
        table = self._table("service_observations")
        clauses = ["service_id=%s"]
        params: list[Any] = [service_id]
        normalized_from, normalized_to = normalize_time_range(from_time, to_time)
        if normalized_from:
            clauses.append("observed_at >= %s")
            params.append(parse_utc(normalized_from))
        if normalized_to:
            clauses.append("observed_at <= %s")
            params.append(parse_utc(normalized_to))
        where = f" WHERE {' AND '.join(clauses)}"
        limit, offset = bounded_page(limit, offset)
        with self._connection() as connection:
            total_row = connection.execute(
                f"SELECT count(*) AS total FROM {table}{where}", params
            ).fetchone()
            rows = connection.execute(
                f"SELECT * FROM {table}{where} "
                "ORDER BY observed_at DESC, observation_id DESC LIMIT %s OFFSET %s",
                (*params, limit, offset),
            ).fetchall()
        return Page(
            [self._observation_from_row(row) for row in rows],
            limit,
            offset,
            int(total_row["total"]),
        )

    def window_stats(
        self,
        service_id: str,
        *,
        start: datetime,
        end: datetime,
    ) -> WindowStats:
        self.verify_schema()
        start = parse_utc(start)
        end = parse_utc(end)
        if end < start:
            raise ValueError("status window start must not follow end")
        table = self._table("service_observations")
        with self._connection() as connection:
            before = connection.execute(
                f"""
                SELECT * FROM {table}
                WHERE service_id=%s AND observed_at < %s
                ORDER BY observed_at DESC, observation_id DESC LIMIT 1
                """,
                (service_id, start),
            ).fetchone()
            rows = connection.execute(
                f"""
                SELECT * FROM {table}
                WHERE service_id=%s AND observed_at >= %s AND observed_at <= %s
                ORDER BY observed_at, observation_id
                """,
                (service_id, start, end),
            ).fetchall()
        observations = ([before] if before else []) + list(rows)
        return _window_stats_from_observations(
            (self._observation_from_row(row) for row in observations),
            start=start,
            end=end,
            stale_after_seconds=self.stale_after_seconds,
        )

    def summary_snapshot(
        self,
        service_ids: Iterable[str] | None = None,
        *,
        start: datetime,
        end: datetime,
    ) -> SummarySnapshot:
        self.verify_schema()
        start = parse_utc(start)
        end = parse_utc(end)
        if end < start:
            raise ValueError("status window start must not follow end")
        observations = self._table("service_observations")
        metadata = self._table("monitor_meta")
        services: dict[str, ServiceWindowSnapshot] = {}
        with self._connection() as connection:
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            if service_ids is None:
                id_rows = connection.execute(
                    f"SELECT DISTINCT service_id FROM {observations} ORDER BY service_id LIMIT %s",
                    (MAX_STATUS_SERVICES,),
                ).fetchall()
                requested = tuple(str(row["service_id"]) for row in id_rows)
            else:
                requested = tuple(dict.fromkeys(service_ids))
            if len(requested) > MAX_STATUS_SERVICES:
                raise ValueError(f"summary is limited to {MAX_STATUS_SERVICES} services")
            cycle_row = connection.execute(
                f"SELECT value FROM {metadata} WHERE key='last_cycle_at'"
            ).fetchone()
            for service_id in requested:
                latest_row = connection.execute(
                    f"""
                    SELECT * FROM {observations} WHERE service_id=%s
                    ORDER BY observed_at DESC, observation_id DESC LIMIT 1
                    """,
                    (service_id,),
                ).fetchone()
                before = connection.execute(
                    f"""
                    SELECT * FROM {observations}
                    WHERE service_id=%s AND observed_at < %s
                    ORDER BY observed_at DESC, observation_id DESC LIMIT 1
                    """,
                    (service_id, start),
                ).fetchone()
                rows = connection.execute(
                    f"""
                    SELECT * FROM {observations}
                    WHERE service_id=%s AND observed_at >= %s AND observed_at <= %s
                    ORDER BY observed_at, observation_id
                    """,
                    (service_id, start, end),
                ).fetchall()
                sample_rows = ([before] if before else []) + list(rows)
                services[service_id] = ServiceWindowSnapshot(
                    latest=(self._observation_from_row(latest_row) if latest_row else None),
                    stats=_window_stats_from_observations(
                        (self._observation_from_row(row) for row in sample_rows),
                        start=start,
                        end=end,
                        stale_after_seconds=self.stale_after_seconds,
                    ),
                )
        return SummarySnapshot(
            last_cycle_at=parse_utc(cycle_row["value"]) if cycle_row else None,
            services=services,
        )

    def list_incidents(
        self,
        *,
        service_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        state: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ServiceIncident]:
        self.verify_schema()
        table = self._table("service_incidents")
        clauses: list[str] = []
        params: list[Any] = []
        if service_id:
            clauses.append("service_id=%s")
            params.append(service_id)
        if start is not None and end is not None:
            normalize_time_range(start, end, max_days=MAX_INCIDENT_RANGE_DAYS)
        if start is not None:
            clauses.append("(recovered_at IS NULL OR recovered_at >= %s)")
            params.append(parse_utc(start))
        if end is not None:
            clauses.append("opened_at <= %s")
            params.append(parse_utc(end))
        if state is not None:
            clauses.append("status=%s")
            params.append(IncidentStatus(state).value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        limit, offset = bounded_page(limit, offset)
        with self._connection() as connection:
            total_row = connection.execute(
                f"SELECT count(*) AS total FROM {table}{where}", params
            ).fetchone()
            rows = connection.execute(
                f"SELECT * FROM {table}{where} "
                "ORDER BY opened_at DESC, incident_id DESC LIMIT %s OFFSET %s",
                (*params, limit, offset),
            ).fetchall()
        return Page(
            [self._incident_from_row(row) for row in rows],
            limit,
            offset,
            int(total_row["total"]),
        )

    def prune(self) -> dict[str, int]:
        """Apply the configured status retention in one transaction."""

        self.verify_schema()
        now = self._now()
        observations = self._table("service_observations")
        incidents = self._table("service_incidents")
        with self._connection() as connection:
            removed_observations = connection.execute(
                f"DELETE FROM {observations} WHERE observed_at < %s",
                (now - timedelta(days=self.observation_retention_days),),
            )
            removed_incidents = connection.execute(
                f"DELETE FROM {incidents} WHERE status='closed' AND recovered_at < %s",
                (now - timedelta(days=self.incident_retention_days),),
            )
        return {
            "observations": max(0, int(removed_observations.rowcount or 0)),
            "closed_incidents": max(0, int(removed_incidents.rowcount or 0)),
        }

    def close(self) -> None:
        """Connections are short-lived; retained for lifecycle symmetry."""


__all__ = [
    "MAX_STATUS_SERVICES",
    "STATUS_TABLES",
    "InMemoryStatusStore",
    "PostgresStatusStore",
]
