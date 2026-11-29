# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core's status store: observations, incidents, window statistics and retention (#92).

The incident and window cases were in the monitoring part's telemetry store tests.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from geonemo.core import core_schema
from geonemo.core.health import ProbeState, ServiceObservation, StatusStore
from geonemo.core.status_store import (
    STATUS_TABLES,
    InMemoryStatusStore,
    PostgresStatusStore,
)

NOW = datetime(2026, 8, 15, tzinfo=UTC)


def _observation(
    identifier: str,
    state: ProbeState,
    at: datetime,
) -> ServiceObservation:
    return ServiceObservation(
        id=identifier,
        service_id="projection-worker",
        container_id="worker",
        display_name="Projection worker",
        required=True,
        state=state,
        observed_at=at.isoformat(),
        latency_ms=1,
        detail="database query succeeded",
    )


def test_incidents_open_and_recover_after_three_consecutive_samples() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW, stale_after_seconds=60)
    failed = [
        _observation(f"obs_f{index}", ProbeState.FAILED, NOW + timedelta(minutes=index))
        for index in range(3)
    ]
    store.record_observations(failed, cycle_at=NOW + timedelta(minutes=2))

    opened = store.list_incidents()
    assert opened.total == 1
    assert opened.items[0].status.value == "open"
    assert opened.items[0].opened_at == NOW.isoformat()
    assert opened.items[0].detected_at == (NOW + timedelta(minutes=2)).isoformat()

    ready = [
        _observation(f"obs_r{index}", ProbeState.READY, NOW + timedelta(minutes=3 + index))
        for index in range(3)
    ]
    store.record_observations(ready, cycle_at=NOW + timedelta(minutes=5))

    closed = store.list_incidents(state="closed")
    assert closed.total == 1
    assert closed.items[0].current_state is ProbeState.READY
    assert closed.items[0].recovered_at == (NOW + timedelta(minutes=3)).isoformat()


def test_unknown_resets_incident_opening_streak() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    samples = [
        _observation("obs_1", ProbeState.FAILED, NOW),
        _observation("obs_2", ProbeState.FAILED, NOW + timedelta(seconds=1)),
        _observation("obs_3", ProbeState.UNKNOWN, NOW + timedelta(seconds=2)),
        _observation("obs_4", ProbeState.FAILED, NOW + timedelta(seconds=3)),
        _observation("obs_5", ProbeState.FAILED, NOW + timedelta(seconds=4)),
    ]
    store.record_observations(samples)

    assert store.list_incidents().total == 0


def test_window_stats_separate_availability_from_coverage() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW, stale_after_seconds=60)
    start = NOW - timedelta(minutes=2)
    store.record_observations(
        [
            _observation("obs_ready", ProbeState.READY, start),
            _observation("obs_failed", ProbeState.FAILED, start + timedelta(minutes=1)),
        ]
    )

    stats = store.window_stats("projection-worker", start=start, end=NOW)

    assert stats.coverage == 1.0
    assert stats.availability == 0.5
    assert stats.proportions["ready"] == 0.5
    assert stats.proportions["failed"] == 0.5


def test_retention_prunes_old_observations_and_closed_incidents_idempotently() -> None:
    now = [NOW]
    store = InMemoryStatusStore(
        observation_retention_days=30, incident_retention_days=365, clock=lambda: now[0]
    )
    store.record_observations(
        [
            *[
                _observation(f"obs_f{index}", ProbeState.FAILED, NOW + timedelta(minutes=index))
                for index in range(3)
            ],
            *[
                _observation(f"obs_r{index}", ProbeState.READY, NOW + timedelta(minutes=3 + index))
                for index in range(3)
            ],
        ]
    )
    assert store.list_incidents(state="closed").total == 1
    assert store.prune() == {"observations": 0, "closed_incidents": 0}

    now[0] = NOW + timedelta(days=400)
    assert store.prune() == {"observations": 6, "closed_incidents": 1}
    assert store.prune() == {"observations": 0, "closed_incidents": 0}
    assert store.list_observations("projection-worker").total == 0
    assert store.list_incidents().total == 0


@pytest.mark.parametrize("store_type", [InMemoryStatusStore, PostgresStatusStore])
def test_both_stores_have_everything_the_status_store_protocol_names(store_type) -> None:
    names = [name for name in vars(StatusStore) if not name.startswith("_")]
    assert {"record_observations", "record_heartbeat", "summary_snapshot", "prune"} <= set(names)
    assert all(callable(getattr(store_type, name, None)) for name in names)


def test_the_store_reads_exactly_the_tables_core_defines() -> None:
    assert STATUS_TABLES == core_schema._STATUS_TABLES
    assert PostgresStatusStore("postgresql://unused").schema == core_schema.STATUS_SCHEMA


def test_postgres_store_is_lazy_and_checks_its_arguments() -> None:
    store = PostgresStatusStore("postgresql://unused")
    assert store.dsn == "postgresql://unused"
    assert store._schema_verified is False
    with pytest.raises(ValueError):
        PostgresStatusStore("")
    with pytest.raises(ValueError):
        PostgresStatusStore("postgresql://unused", schema='telemetry"; DROP')


class _Result:
    def __init__(self, row, rowcount=0):
        self._row = row
        self.rowcount = rowcount

    def fetchone(self):
        return self._row

    def fetchall(self):
        return []


class _Connection:
    def __init__(self, respond):
        self.respond = respond
        self.statements: list[tuple[str, object]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def close(self):
        return None

    def execute(self, sql, params=None):
        self.statements.append((" ".join(sql.split()), params))
        return _Result(self.respond(sql))


def _present(sql):
    if "to_regclass" in sql:
        return {f"relation_{index}": "present" for index in range(len(STATUS_TABLES))}
    if "AS ready" in sql:
        return {"ready": 1}
    return None


def _spied(monkeypatch, respond=_present):
    connection = _Connection(respond)
    monkeypatch.setattr(PostgresStatusStore, "_connect", lambda self: connection)
    return PostgresStatusStore("postgresql://unused", clock=lambda: NOW), connection


def test_postgres_store_never_runs_ddl(monkeypatch) -> None:
    import re

    store, connection = _spied(monkeypatch)

    assert store.ping()
    store.record_heartbeat("health-monitor", observed_at=NOW)
    assert store.latest_heartbeat("health-monitor") is None
    store.record_observations([_observation("obs_0", ProbeState.READY, NOW)], cycle_at=NOW)
    assert store.last_cycle_at() is None
    assert store.prune() == {"observations": 0, "closed_incidents": 0}

    statements = [statement for statement, _ in connection.statements]
    assert all(
        re.search(r"\b(CREATE|ALTER|DROP)\b", statement, re.IGNORECASE) is None
        for statement in statements
    )
    # The tables are verified once, not before every call.
    assert sum("to_regclass" in statement for statement in statements) == 1


def test_postgres_store_reports_missing_tables_as_unavailable(monkeypatch) -> None:
    def respond(sql):
        row = _present(sql)
        if "to_regclass" in sql:
            row["relation_3"] = None
        return row

    store, _ = _spied(monkeypatch, respond)
    with pytest.raises(ConnectionError, match="database migrate"):
        store.ping()
    with pytest.raises(ConnectionError, match="database migrate"):
        store.record_heartbeat("health-monitor")


def test_postgres_heartbeat_is_one_monitor_metadata_row_per_process(monkeypatch) -> None:
    store, connection = _spied(monkeypatch)

    store.record_heartbeat("gkb-maintenance", observed_at=NOW)
    store.latest_heartbeat("gkb-maintenance")

    writes = [item for item in connection.statements if item[0].startswith("INSERT")]
    assert len(writes) == 1
    statement, params = writes[0]
    assert '"telemetry"."monitor_meta"' in statement
    assert "ON CONFLICT (key) DO UPDATE SET value=GREATEST(current.value, EXCLUDED.value)" in (
        statement
    )
    assert params == ("heartbeat:gkb-maintenance", NOW)
    assert connection.statements[-1][1] == ("heartbeat:gkb-maintenance",)
    with pytest.raises(ValueError):
        store.record_heartbeat("")


def test_postgres_store_round_trip_on_the_tables_core_creates() -> None:
    """Opt-in: needs the disposable PostgreSQL fixture (GEONEMO_TEST_AGENT_PG_DSN)."""
    from disposable_postgres import disposable_database

    with disposable_database("status_store_") as database:
        core_schema._apply(database.dsn, core_schema.STATUS_STATEMENTS)
        now = [NOW]
        store = PostgresStatusStore(database.dsn, stale_after_seconds=60, clock=lambda: now[0])

        assert store.ping()
        assert store.latest_heartbeat("health-monitor") is None
        store.record_heartbeat("health-monitor", observed_at=NOW)
        store.record_heartbeat("health-monitor", observed_at=NOW - timedelta(minutes=5))
        store.record_heartbeat("gkb-maintenance", observed_at=NOW + timedelta(seconds=5))
        assert store.latest_heartbeat("health-monitor") == NOW
        assert store.latest_heartbeat("gkb-maintenance") == NOW + timedelta(seconds=5)
        # Heartbeats share the metadata table with the monitor cycle and do not disturb it.
        assert store.last_cycle_at() is None

        failed = [
            _observation(f"obs_f{index}", ProbeState.FAILED, NOW + timedelta(minutes=index))
            for index in range(3)
        ]
        ready = [
            _observation(f"obs_r{index}", ProbeState.READY, NOW + timedelta(minutes=3 + index))
            for index in range(3)
        ]
        store.record_observations(failed, cycle_at=NOW + timedelta(minutes=2))
        assert store.list_incidents(state="open").total == 1
        store.record_observations(ready + failed, cycle_at=NOW + timedelta(minutes=5))
        assert store.last_cycle_at() == NOW + timedelta(minutes=5)
        assert store.list_service_ids() == ["projection-worker"]
        assert store.latest_observation("projection-worker").id == "obs_r2"
        assert store.list_observations("projection-worker").total == 6
        closed = store.list_incidents(state="closed")
        assert closed.total == 1 and closed.items[0].worst_state is ProbeState.FAILED
        snapshot = store.summary_snapshot(start=NOW, end=NOW + timedelta(minutes=6))
        assert snapshot.last_cycle_at == NOW + timedelta(minutes=5)
        assert snapshot.services["projection-worker"].latest.state is ProbeState.READY
        stats = store.window_stats("projection-worker", start=NOW, end=NOW + timedelta(minutes=6))
        assert stats.coverage == 1.0 and stats.availability == 0.5

        now[0] = NOW + timedelta(days=400)
        assert store.prune() == {"observations": 6, "closed_incidents": 1}
        assert store.prune() == {"observations": 0, "closed_incidents": 0}
        # Retention leaves the heartbeats and the monitor cycle.
        assert store.latest_heartbeat("health-monitor") == NOW
