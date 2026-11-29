# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from geonemo.reference.application.monitoring.api import telemetry as telemetry_api
from geonemo.reference.application.monitoring.client.telemetry import (
    ErrorPage,
    ErrorQuery,
    ErrorRecord,
    EventPage,
    EventQuery,
    OperationalEvent,
    TelemetryBatchReceipt,
)
from geonemo.reference.application.monitoring.client.telemetry_fakes import FakeTelemetryClient
from geonemo.reference.application.monitoring.store import InMemoryTelemetryStore

NOW = datetime(2026, 8, 15, tzinfo=UTC)


def _api(store):
    return telemetry_api.create_telemetry_router(), SimpleNamespace(telemetry_store=store)


def _endpoint(router, path: str, method: str):
    return next(
        route for route in router.routes if route.path == path and method.upper() in route.methods
    )


def _request(project_id: str = "default") -> SimpleNamespace:
    return SimpleNamespace(state=SimpleNamespace(project_id=project_id))


ERROR_FILTERS = {
    "severity": None,
    "component": None,
    "project_id": None,
    "trace_id": None,
    "span_id": None,
    "request_id": None,
    "run_id": None,
    "session_id": None,
    "service_id": None,
    "job_id": None,
    "error_id": None,
}

EVENT_FILTERS = {
    "service_id": None,
    "event_type": None,
    "outcome": None,
    "project_id": None,
    "trace_id": None,
    "span_id": None,
    "request_id": None,
    "run_id": None,
    "session_id": None,
    "job_id": None,
    "error_id": None,
}


def test_error_batch_is_best_effort_and_queryable() -> None:
    store = InMemoryTelemetryStore(clock=lambda: NOW)
    router, runtime = _api(store)
    record = ErrorRecord.create(
        severity="error",
        component="agent",
        operation="run",
        exception_type="RuntimeError",
        message="token=private",
        timestamp=NOW,
        request_id="req-1",
    )

    route = _endpoint(router, "/v1/telemetry/errors/batch", "POST")
    ingestion = route.endpoint(
        telemetry_api._ErrorBatch.model_validate({"items": [record.model_dump(mode="json")]}),
        _request("project-alpha"),
        runtime,
    )

    assert route.status_code == 202
    receipt = TelemetryBatchReceipt.model_validate(ingestion)
    assert receipt.accepted == receipt.persisted == 1
    assert receipt.items[0].id == record.id

    page_response = _endpoint(router, "/v1/telemetry/errors", "GET").endpoint(
        runtime,
        **ERROR_FILTERS,
        from_time=None,
        to_time=None,
        limit=100,
        offset=0,
    )
    page = ErrorPage.model_validate(page_response)
    assert page.total == 1
    assert page.items[0].request_id == "req-1"
    assert page.items[0].project_id == "project-alpha"
    assert "private" not in page.items[0].message

    detail_response = _endpoint(router, "/v1/telemetry/errors/{error_id}", "GET").endpoint(
        record.id, runtime
    )
    assert ErrorRecord.model_validate(detail_response).id == record.id


def test_event_batch_preserves_safe_metrics_and_drops_sensitive_attributes() -> None:
    store = InMemoryTelemetryStore(clock=lambda: NOW)
    router, runtime = _api(store)
    event = OperationalEvent.create(
        event_type="provider_call",
        service_id="agent",
        component="provider",
        operation="complete",
        outcome="ready",
        message="complete",
        timestamp=NOW,
        input_tokens=10,
        attributes={"authorization": "secret", "response_status_code": 200},
    )

    response = _endpoint(router, "/v1/telemetry/events/batch", "POST").endpoint(
        telemetry_api._EventBatch.model_validate({"items": [event.model_dump(mode="json")]}),
        _request("project-alpha"),
        runtime,
    )
    TelemetryBatchReceipt.model_validate(response)

    page = EventPage.model_validate(
        _endpoint(router, "/v1/telemetry/events", "GET").endpoint(
            runtime,
            **EVENT_FILTERS,
            from_time=None,
            to_time=None,
            limit=100,
            offset=0,
        )
    )
    assert page.items[0].input_tokens == 10
    assert page.items[0].attributes == {"response_status_code": 200}


def test_first_release_queue_observations_have_safe_reversible_public_ids() -> None:
    store = InMemoryTelemetryStore(clock=lambda: NOW)
    router, runtime = _api(store)
    legacy_id = "agent-event-queues:" + NOW.isoformat()
    legacy = telemetry_api.OperationalEvent(
        id=legacy_id,
        timestamp=NOW.isoformat(),
        event_type="agent.event-queues.v1",
        severity="info",
        service_id="agent-controller",
        component="agent-events",
        operation="queue-check",
        outcome="observed",
        message="Durable agent event queue metrics",
        attributes={"model_runs_while_sleeping": 0},
    )
    store.append_event(legacy)
    page = EventPage.model_validate(
        _endpoint(router, "/v1/telemetry/events", "GET").endpoint(
            runtime, **EVENT_FILTERS, from_time=None, to_time=None, limit=100, offset=0
        )
    )
    public_id = page.items[0].id
    assert public_id != legacy_id
    detail = OperationalEvent.model_validate(
        _endpoint(router, "/v1/telemetry/events/{event_id}", "GET").endpoint(public_id, runtime)
    )
    assert detail.id == public_id and detail.attributes["model_runs_while_sleeping"] == 0
    assert store.get_event(legacy_id) == legacy  # No durable history is rewritten.
    assert telemetry_api._legacy_queue_id("agent-event-queues-legacy-invalid!") is None



def test_ingestion_reports_non_persistence_without_failing_application_work() -> None:
    class FailingStore(InMemoryTelemetryStore):
        def append_error(self, record):
            raise RuntimeError("database unavailable")

    router, runtime = _api(FailingStore(clock=lambda: NOW))
    record = ErrorRecord.create(
        severity="warning",
        component="worker",
        operation="poll",
        exception_type="TimeoutError",
        message="timeout",
        timestamp=NOW,
    )

    response = _endpoint(router, "/v1/telemetry/errors/batch", "POST").endpoint(
        telemetry_api._ErrorBatch.model_validate({"items": [record.model_dump(mode="json")]}),
        _request(),
        runtime,
    )

    receipt = TelemetryBatchReceipt.model_validate(response)
    assert receipt.accepted == 1
    assert receipt.persisted == 0
    assert receipt.items[0].persisted is False


def test_query_rejects_naive_and_overlong_time_windows() -> None:
    router, runtime = _api(InMemoryTelemetryStore(clock=lambda: NOW))
    endpoint = _endpoint(router, "/v1/telemetry/errors", "GET").endpoint

    common = {
        **ERROR_FILTERS,
        "limit": 100,
        "offset": 0,
    }
    with pytest.raises(HTTPException) as naive:
        endpoint(
            runtime,
            from_time=datetime(2026, 1, 1),
            to_time=NOW,
            **common,
        )
    with pytest.raises(HTTPException) as too_long:
        endpoint(
            runtime,
            from_time=NOW - timedelta(days=91),
            to_time=NOW,
            **common,
        )

    assert naive.value.status_code == 422
    assert too_long.value.status_code == 422


def test_batch_requires_timezone_aware_timestamp_and_has_size_bound() -> None:
    router, runtime = _api(InMemoryTelemetryStore(clock=lambda: NOW))
    payload = {
        "id": "err_naive",
        "timestamp": "2026-08-15T00:00:00",
        "severity": "error",
        "component": "api",
        "operation": "request",
        "exception_type": "RuntimeError",
        "message": "failed",
    }

    request = telemetry_api._ErrorBatch.model_validate({"items": [payload]})
    with pytest.raises(HTTPException) as captured:
        _endpoint(router, "/v1/telemetry/errors/batch", "POST").endpoint(
            request, _request(), runtime
        )

    assert captured.value.status_code == 422


def test_server_and_fake_share_project_filters_and_duplicate_receipts() -> None:
    store = InMemoryTelemetryStore(clock=lambda: NOW)
    router, runtime = _api(store)
    fake = FakeTelemetryClient(project_id="project-alpha")
    record = ErrorRecord.create(
        severity="error",
        component="agent",
        operation="run",
        exception_type="RuntimeError",
        message="failed",
        timestamp=NOW,
        trace_id="trace-1",
        span_id="span-1",
        request_id="req-1",
        run_id="run-1",
        session_id="session-1",
        job_id="job-1",
    )
    event = OperationalEvent.create(
        event_type="agent.failed",
        service_id="agent-host",
        component="agent",
        operation="run",
        outcome="failed",
        message="failed",
        timestamp=NOW,
        trace_id="trace-1",
        span_id="span-1",
        request_id="req-1",
        run_id="run-1",
        session_id="session-1",
        job_id="job-1",
        error_id=record.id,
    )
    error_endpoint = _endpoint(router, "/v1/telemetry/errors/batch", "POST").endpoint
    event_endpoint = _endpoint(router, "/v1/telemetry/events/batch", "POST").endpoint
    error_batch = telemetry_api._ErrorBatch.model_validate(
        {"items": [record.model_dump(mode="json")]}
    )
    event_batch = telemetry_api._EventBatch.model_validate(
        {"items": [event.model_dump(mode="json")]}
    )

    server_error_receipts = [
        TelemetryBatchReceipt.model_validate(
            error_endpoint(error_batch, _request("project-alpha"), runtime)
        )
        for _ in range(2)
    ]
    server_event_receipts = [
        TelemetryBatchReceipt.model_validate(
            event_endpoint(event_batch, _request("project-alpha"), runtime)
        )
        for _ in range(2)
    ]
    fake_error_receipts = [fake.ingest_errors([record]) for _ in range(2)]
    fake_event_receipts = [fake.ingest_events([event]) for _ in range(2)]

    assert [receipt.persisted for receipt in server_error_receipts] == [1, 0]
    assert [receipt.persisted for receipt in fake_error_receipts] == [1, 0]
    assert [receipt.persisted for receipt in server_event_receipts] == [1, 0]
    assert [receipt.persisted for receipt in fake_event_receipts] == [1, 0]

    error_query = ErrorQuery(
        project_id="project-alpha",
        trace_id="trace-1",
        span_id="span-1",
        request_id="req-1",
        run_id="run-1",
        session_id="session-1",
        job_id="job-1",
        error_id=record.id,
    )
    event_query = EventQuery(
        project_id="project-alpha",
        trace_id="trace-1",
        span_id="span-1",
        request_id="req-1",
        run_id="run-1",
        session_id="session-1",
        job_id="job-1",
        error_id=record.id,
    )
    assert store.list_errors(**error_query.model_dump(exclude_none=True)).total == 1
    assert fake.query_errors(error_query).total == 1
    assert store.list_events(**event_query.model_dump(exclude_none=True)).total == 1
    assert fake.query_events(event_query).total == 1
