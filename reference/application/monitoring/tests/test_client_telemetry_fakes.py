# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring's telemetry fake client (moved in #99)."""

from __future__ import annotations

from datetime import UTC, datetime

from geonemo.reference.application.monitoring.client.telemetry import (
    ErrorQuery,
    ErrorRecord,
    OperationalEvent,
)
from geonemo.reference.application.monitoring.client.telemetry_fakes import FakeTelemetryClient

NOW = datetime(2026, 8, 15, 12, tzinfo=UTC)


def test_fake_telemetry_reports_duplicates_and_applies_filters_and_paging():
    fake = FakeTelemetryClient(project_id="project-alpha")
    record = ErrorRecord.create(
        severity="error",
        component="skill",
        operation="execute",
        exception_type="RuntimeError",
        message="failed",
        timestamp=NOW,
        service_id="agent-host",
    )
    event = OperationalEvent.create(
        event_type="tool.completed",
        service_id="agent-host",
        component="skill",
        operation="execute",
        outcome="success",
        message="done",
        timestamp=NOW,
    )

    assert fake.ingest_error(record).persisted is True
    assert fake.ingest_error(record).persisted is False
    assert fake.ingest_event(event).persisted is True
    errors = fake.query_errors(ErrorQuery(service_id="agent-host", severity="error", limit=1))
    assert errors.total == 1
    assert errors.items[0].project_id == "project-alpha"
    assert fake.get_event(event.id).project_id == "project-alpha"

    changed = record.model_copy(update={"message": "different"})
    assert fake.ingest_error(changed).persisted is False
    assert fake.get_error(record.id).message == "failed"


def test_fake_telemetry_applies_service_redaction_and_bounds():
    fake = FakeTelemetryClient(project_id="project-alpha")
    record = ErrorRecord.create(
        severity="error",
        component="skill",
        operation="execute",
        exception_type="RuntimeError",
        message="token=cleartext at https://user:password@example.test/path",
        timestamp=NOW,
        causal_chain=(
            {
                "type": "RuntimeError",
                "message": "password=hunter2",
                "module": "provider",
            },
        ),
        stack_trace="line one\n authorization: bearer-secret",
    )
    event = OperationalEvent.create(
        event_type="tool.failed",
        service_id="agent-host",
        component="skill",
        operation="execute",
        outcome="failure",
        message="api_key=cleartext",
        timestamp=NOW,
        attributes={
            "prompt": "private request",
            "nested": {"secret": "hidden", "response_status_code": 503},
            "input_tokens": 7,
            "score": float("nan"),
        },
    )

    fake.ingest_error(record)
    fake.ingest_event(event)
    stored_error = fake.get_error(record.id)
    stored_event = fake.get_event(event.id)

    assert stored_error is not None
    assert "cleartext" not in stored_error.message
    assert "user:password" not in stored_error.message
    assert stored_error.causal_chain[0]["message"] == "password=<redacted>"
    assert "bearer-secret" not in stored_error.stack_trace
    assert stored_event is not None
    assert stored_event.message == "api_key=<redacted>"
    assert stored_event.attributes == {
        "nested": {"response_status_code": 503},
        "input_tokens": 7,
        "score": None,
    }
