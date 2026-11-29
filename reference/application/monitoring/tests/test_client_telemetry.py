# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring's telemetry client area, on the toolkit client's transport (moved in #99)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError

from geonemo.reference.application.monitoring.client.telemetry import (
    ErrorBatch,
    ErrorQuery,
    ErrorRecord,
    EventQuery,
    OperationalEvent,
    TelemetryBatchReceipt,
    TelemetryClient,
)

NOW = datetime(2026, 8, 15, 12, tzinfo=UTC)


def error_record(**updates) -> ErrorRecord:
    values = {
        "id": "err_001",
        "timestamp": NOW,
        "severity": "error",
        "component": "skill-runtime",
        "operation": "execute",
        "exception_type": "RuntimeError",
        "message": "execution failed",
        "causal_chain": ({"type": "RuntimeError", "message": "failed"},),
        "stack_trace": "traceback",
        "run_id": "run-42",
        "service_id": "agent-host",
    }
    values.update(updates)
    return ErrorRecord(**values)


def event(**updates) -> OperationalEvent:
    values = {
        "id": "evt_001",
        "timestamp": NOW,
        "event_type": "tool.completed",
        "severity": "info",
        "service_id": "agent-host",
        "component": "skill-runtime",
        "operation": "execute",
        "outcome": "success",
        "message": "tool completed",
        "run_id": "run-42",
        "duration_ms": 12.5,
        "attributes": {"tool": "catalog_search"},
    }
    values.update(updates)
    return OperationalEvent(**values)


def test_telemetry_client_batches_records_and_parses_per_item_receipts():
    record = error_record()
    item = event()
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append((request.url.path, payload))
        identifier = payload["items"][0]["id"]
        return httpx.Response(
            202,
            json={
                "accepted": 1,
                "persisted": 1,
                "items": [{"id": identifier, "persisted": True}],
            },
            request=request,
        )

    client = TelemetryClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.ingest_error(record).id == record.id
    assert client.ingest_event(item).id == item.id

    assert [path for path, _ in seen] == [
        "/v1/telemetry/errors/batch",
        "/v1/telemetry/events/batch",
    ]
    assert seen[0][1]["items"][0]["timestamp"] == "2026-08-15T12:00:00Z"
    assert seen[1][1]["items"][0]["attributes"] == {"tool": "catalog_search"}


def test_telemetry_queries_use_bounded_parameters_and_typed_pages():
    record = error_record()
    item = event()
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/errors"):
            return httpx.Response(
                200,
                json={
                    "items": [record.model_dump(mode="json")],
                    "limit": 25,
                    "offset": 5,
                    "total": 1,
                },
                request=request,
            )
        return httpx.Response(
            200,
            json={
                "items": [item.model_dump(mode="json")],
                "limit": 10,
                "offset": 0,
                "total": 1,
            },
            request=request,
        )

    client = TelemetryClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    errors = client.query_errors(
        ErrorQuery(
            project_id="project-alpha",
            severity="error",
            service_id="agent-host",
            trace_id="trace-42",
            span_id="span-42",
            request_id="request-42",
            run_id="run-42",
            session_id="session-42",
            job_id="job-42",
            error_id="err_001",
            from_time=NOW - timedelta(hours=1),
            to_time=NOW,
            limit=25,
            offset=5,
        )
    )
    events = client.query_events(
        EventQuery(
            project_id="project-alpha",
            event_type="tool.completed",
            trace_id="trace-42",
            span_id="span-42",
            request_id="request-42",
            run_id="run-42",
            session_id="session-42",
            job_id="job-42",
            error_id="err_001",
            limit=10,
        )
    )

    assert errors.items == (record,)
    assert events.items == (item,)
    assert dict(seen[0].url.params) == {
        "from": "2026-08-15T11:00:00+00:00",
        "to": "2026-08-15T12:00:00+00:00",
        "limit": "25",
        "offset": "5",
        "project_id": "project-alpha",
        "severity": "error",
        "service_id": "agent-host",
        "trace_id": "trace-42",
        "span_id": "span-42",
        "request_id": "request-42",
        "run_id": "run-42",
        "session_id": "session-42",
        "job_id": "job-42",
        "error_id": "err_001",
    }
    assert dict(seen[1].url.params) == {
        "limit": "10",
        "offset": "0",
        "project_id": "project-alpha",
        "event_type": "tool.completed",
        "trace_id": "trace-42",
        "span_id": "span-42",
        "request_id": "request-42",
        "run_id": "run-42",
        "session_id": "session-42",
        "job_id": "job-42",
        "error_id": "err_001",
    }


def test_telemetry_get_returns_record_or_none():
    record = error_record()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/err_missing"):
            return httpx.Response(404, json={"detail": "missing"}, request=request)
        return httpx.Response(
            200,
            json=record.model_dump(mode="json"),
            request=request,
        )

    client = TelemetryClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.get_error("err_001") == record
    assert client.get_error("err_missing") is None


def test_telemetry_models_reject_naive_or_unbounded_time_and_bad_receipts():
    with pytest.raises(ValidationError, match="timezone"):
        error_record(timestamp=datetime(2026, 8, 15, 12))
    with pytest.raises(ValidationError, match="90 days"):
        EventQuery(from_time=NOW - timedelta(days=91), to_time=NOW)
    with pytest.raises(ValidationError, match="persisted count"):
        TelemetryBatchReceipt(
            accepted=1,
            persisted=1,
            items=({"id": "err_001", "persisted": False},),
        )


def test_telemetry_batch_enforces_aggregate_encoded_size():
    with pytest.raises(ValidationError, match="encoded size limit"):
        ErrorBatch(
            items=tuple(
                error_record(id=f"err_{index:03d}", stack_trace="x" * 950_000) for index in range(7)
            )
        )
