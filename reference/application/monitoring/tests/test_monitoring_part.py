# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the monitoring part registers with core (moved from core/tests/test_parts.py)."""

from __future__ import annotations

import pytest

from geonemo.core import parts


def _normalized(statement):
    return " ".join(statement.split())


class _RecordingConnection:
    def __init__(self):
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, statement, *args):
        self.statements.append(_normalized(statement))

    def close(self):
        pass


def test_core_status_tables_match_the_monitoring_store(monkeypatch):
    from geonemo.core import core_schema
    from geonemo.reference.application.monitoring.store import PostgresTelemetryStore

    connection = _RecordingConnection()
    monkeypatch.setattr(PostgresTelemetryStore, "_connect", lambda self: connection)
    PostgresTelemetryStore("postgresql://unused").ensure_schema()
    for statement in core_schema.STATUS_STATEMENTS:
        assert _normalized(statement) in connection.statements


def test_core_and_the_monitoring_store_bound_incident_queries_alike():
    from geonemo.core import health
    from geonemo.reference.application.monitoring import store

    assert health.MAX_INCIDENT_RANGE_DAYS == store.MAX_INCIDENT_RANGE_DAYS


def test_trace_administration_gets_the_run_store_from_the_agent_part(monkeypatch):
    from geonemo.reference.application.monitoring import trace_commands

    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.reference.orchestration.agent_service.part")
    assert len(parts.load_parts().run_stores) == 1
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.reference.application.monitoring.part")
    with pytest.raises(RuntimeError, match="agent service part"):
        trace_commands._durable_store()
