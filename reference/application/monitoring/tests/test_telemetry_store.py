# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from geonemo.client.operational_records import (
    ErrorRecord,
    OperationalEvent,
    Severity,
    telemetry_context,
)
from geonemo.core.health import ProbeState, ServiceObservation
from geonemo.reference.application.monitoring.reporting import ErrorReporter, TelemetryEmitter
from geonemo.reference.application.monitoring.store import (
    InMemoryTelemetryStore,
    PostgresTelemetryStore,
)

NOW = datetime(2026, 8, 15, tzinfo=UTC)


def _error(identifier: str, at: datetime) -> ErrorRecord:
    return ErrorRecord(
        id=identifier,
        timestamp=at.isoformat(),
        severity="error",
        component="worker",
        operation="project",
        exception_type="RuntimeError",
        message="failed",
    )


def _event(identifier: str, at: datetime) -> OperationalEvent:
    return OperationalEvent.from_mapping(
        {
            "id": identifier,
            "timestamp": at,
            "event_type": "maintenance",
            "severity": "info",
            "service_id": "telemetry-retention",
            "component": "telemetry",
            "operation": "prune",
            "outcome": "ready",
            "message": "retention cycle",
        }
    )


def test_events_are_correlated_sanitized_and_bounded() -> None:
    with telemetry_context(request_id="req-1", run_id="run-1"):
        event = OperationalEvent.create(
            event_type="provider_call",
            severity="info",
            service_id="agent",
            component="provider",
            operation="complete",
            outcome="ready",
            message="token=secret https://user:pass@example.test/path",
            attributes={
                "authorization": "Bearer secret",
                "response_body": "private",
                "response_status_code": 200,
                "input_tokens": 12,
            },
        )

    assert event.request_id == "req-1"
    assert event.run_id == "run-1"
    assert "secret" not in event.message
    assert "user:pass" not in event.message
    assert event.attributes == {"response_status_code": 200, "input_tokens": 12}


def test_memory_store_enforces_retention_count_page_and_range_bounds() -> None:
    store = InMemoryTelemetryStore(
        error_max_records=2,
        error_retention_days=2,
        clock=lambda: NOW,
    )
    store.append_error(_error("err_old", NOW - timedelta(days=3)))
    store.append_error(_error("err_1", NOW - timedelta(hours=2)))
    store.append_error(_error("err_2", NOW - timedelta(hours=1)))
    store.append_error(_error("err_3", NOW))

    page = store.list_errors(limit=5000, offset=-10)

    assert [item.id for item in page.items] == ["err_3", "err_2"]
    assert page.limit == 500
    assert page.offset == 0
    assert page.total == 2
    with pytest.raises(ValueError, match="90 days"):
        store.list_errors(
            from_time=NOW - timedelta(days=91),
            to_time=NOW,
        )


def test_memory_store_reports_duplicate_receipts_and_exact_correlation_filters() -> None:
    store = InMemoryTelemetryStore(clock=lambda: NOW)
    record = ErrorRecord.from_mapping(
        {
            **_error("err_1", NOW).to_dict(),
            "project_id": "project-alpha",
            "trace_id": "trace-1",
            "span_id": "span-1",
            "request_id": "request-1",
            "run_id": "run-1",
            "session_id": "session-1",
            "job_id": "job-1",
        }
    )
    event = OperationalEvent.from_mapping(
        {
            **_event("evt_1", NOW).to_dict(),
            "project_id": "project-alpha",
            "trace_id": "trace-1",
            "span_id": "span-1",
            "request_id": "request-1",
            "run_id": "run-1",
            "session_id": "session-1",
            "job_id": "job-1",
            "error_id": record.id,
        }
    )

    assert store.append_error(record) is True
    assert store.append_error(record) is False
    assert store.append_event(event) is True
    assert store.append_event(event) is False
    assert (
        store.list_errors(
            project_id="project-alpha",
            trace_id="trace-1",
            span_id="span-1",
            request_id="request-1",
            run_id="run-1",
            session_id="session-1",
            job_id="job-1",
            error_id="err_1",
        ).total
        == 1
    )
    assert (
        store.list_events(
            project_id="project-alpha",
            trace_id="trace-1",
            span_id="span-1",
            request_id="request-1",
            run_id="run-1",
            session_id="session-1",
            job_id="job-1",
            error_id="err_1",
        ).total
        == 1
    )
    assert store.list_errors(project_id="other").total == 0
    assert store.list_events(trace_id="other").total == 0


def test_memory_store_prunes_quiet_stale_and_excess_history_idempotently() -> None:
    now = [NOW]
    store = InMemoryTelemetryStore(
        error_max_records=10,
        error_retention_days=30,
        event_max_records=10,
        event_retention_days=30,
        clock=lambda: now[0],
    )
    for index in range(3):
        at = NOW + timedelta(seconds=index)
        store.append_error(_error(f"err_{index}", at))
        store.append_event(_event(f"evt_{index}", at))

    store.error_max_records = 1
    store.event_max_records = 1
    excess = store.prune()
    assert excess.as_dict() == {
        "errors": 2,
        "events": 2,
        "observations": 0,
        "closed_incidents": 0,
        "total": 4,
    }

    now[0] = NOW + timedelta(days=400)
    stale = store.prune()
    assert stale.as_dict() == {
        "errors": 1,
        "events": 1,
        "observations": 0,
        "closed_incidents": 0,
        "total": 2,
    }
    assert store.prune().total == 0
    assert store.list_errors().total == 0
    assert store.list_events().total == 0


def test_telemetry_prune_reports_core_status_retention_with_its_own() -> None:
    from types import SimpleNamespace

    from geonemo.core.status_store import InMemoryStatusStore
    from geonemo.reference.application.monitoring.cli import _prune_telemetry

    now = [NOW]
    telemetry = InMemoryTelemetryStore(clock=lambda: now[0])
    status = InMemoryStatusStore(clock=lambda: now[0])
    telemetry.append_error(_error("err_0", NOW))
    status.record_observations(
        [
            ServiceObservation(
                id="obs_0",
                service_id="projection-worker",
                container_id="worker",
                display_name="Projection Worker",
                required=True,
                state=ProbeState.READY,
                observed_at=NOW.isoformat(),
                latency_ms=1,
                detail="ok",
            )
        ]
    )
    now[0] = NOW + timedelta(days=400)

    runtime = SimpleNamespace(telemetry_store=telemetry, status_store=status)
    assert _prune_telemetry(runtime) == {
        "errors": 1,
        "events": 0,
        "observations": 1,
        "closed_incidents": 0,
        "total": 2,
    }
    # The same output shape where only the telemetry store is attached.
    assert _prune_telemetry(SimpleNamespace(telemetry_store=telemetry, status_store=None)) == {
        "errors": 0,
        "events": 0,
        "observations": 0,
        "closed_incidents": 0,
        "total": 0,
    }


def test_postgres_store_is_lazy() -> None:
    class NoConnectStore(PostgresTelemetryStore):
        def _connect(self):  # pragma: no cover - must never be reached
            raise AssertionError("constructor performed database I/O")

    store = NoConnectStore("postgresql://unused")

    assert store._schema_initialized is False


def test_error_reporter_deduplicates_nested_capture_and_emits_one_failure_event() -> None:
    store = InMemoryTelemetryStore(clock=lambda: NOW)
    reporter = ErrorReporter(store, TelemetryEmitter(store))
    error = RuntimeError("password=secret")

    first = reporter.capture(error, component="gkb", operation="commit")
    second = reporter.capture(error, component="api", operation="request")

    assert first.id == second.id
    assert "secret" not in first.message
    assert store.list_errors().total == 1
    events = store.list_events()
    assert events.total == 1
    assert events.items[0].error_id == first.id


def test_error_from_exception_preserves_explicit_cause_not_suppressed_context() -> None:
    try:
        try:
            raise ValueError("inner token=secret")
        except ValueError as inner:
            raise RuntimeError("outer") from inner
    except RuntimeError as error:
        record = ErrorRecord.from_exception(
            error,
            component="test",
            operation="capture",
            severity=Severity.ERROR,
        )

    assert [item["exception_type"] for item in record.causal_chain] == [
        "RuntimeError",
        "ValueError",
    ]
    assert "secret" not in record.causal_chain[1]["message"]
