# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The monitoring store's schema: application paths never run DDL, and online migration.

Moved from core/tests/test_schema_boundaries.py, whose SQL spy they use.
"""

from __future__ import annotations

from typing import Any

import pytest

from geonemo.reference.application.monitoring.store import PostgresTelemetryStore
from test_schema_boundaries import _assert_no_ddl, _SqlSpyConnection


def test_online_deployment_verifies_the_telemetry_schemas_without_creating_them(monkeypatch):
    # Monitoring's part of core's online deployment check (formerly one test for every part).
    from unittest.mock import MagicMock

    from geonemo.core import cli, core_schema
    from geonemo.reference.application.monitoring import agent_monitoring, store

    monkeypatch.setattr(
        cli._CLI, "migrations", [m for m in cli._CLI.migrations if m.name == "telemetry"]
    )
    stores = []
    for module, name in (
        (store, "PostgresTelemetryStore"),
        (agent_monitoring, "PostgresAgentMonitoringStore"),
    ):
        instance = MagicMock()
        stores.append(instance)
        monkeypatch.setattr(module, name, MagicMock(return_value=instance))
    monkeypatch.setattr(cli, "get_settings", MagicMock())
    status, access = MagicMock(), MagicMock()
    monkeypatch.setattr(core_schema, "verify_status_schema", status)
    monkeypatch.setattr(core_schema, "verify_access_schema", access)
    monkeypatch.setattr(core_schema, "ensure_event_feed_index", MagicMock())

    cli.database_migrate(online=True)

    for instance in stores:
        instance.verify_schema.assert_called_once_with()
        instance.ensure_schema.assert_not_called()
    # The telemetry program creates and verifies core's status tables itself.
    status.assert_not_called()
    access.assert_called_once()


def test_telemetry_ping_only_verifies_initialized_schema(monkeypatch) -> None:
    def respond(sql: str) -> dict[str, Any]:
        if "AS ready" in sql:
            return {"ready": 1}
        if "SELECT *" in sql:
            return None
        return {
            **{f"relation_{index}": "present" for index in range(6)},
            "errors_project_id": True,
            "events_project_id": True,
        }

    connection = _SqlSpyConnection(respond)
    store = PostgresTelemetryStore("postgresql://unused")
    monkeypatch.setattr(store, "_connect", lambda: connection)

    assert store.ping() is True
    assert store.get_error("missing") is None
    assert store._schema_verified is True
    _assert_no_ddl(connection)


def test_telemetry_missing_schema_is_unavailable_without_migration(monkeypatch) -> None:
    connection = _SqlSpyConnection(
        lambda _sql: {
            **{f"relation_{index}": "present" for index in range(5)},
            "relation_5": None,
            "errors_project_id": True,
            "events_project_id": True,
        }
    )
    store = PostgresTelemetryStore("postgresql://unused")
    monkeypatch.setattr(store, "_connect", lambda: connection)

    with pytest.raises(ConnectionError, match="database migrate"):
        store.get_error("missing")

    _assert_no_ddl(connection)


def test_telemetry_missing_project_metadata_columns_requires_migration(monkeypatch) -> None:
    connection = _SqlSpyConnection(
        lambda _sql: {
            **{f"relation_{index}": "present" for index in range(6)},
            "errors_project_id": False,
            "events_project_id": True,
        }
    )
    store = PostgresTelemetryStore("postgresql://unused")
    monkeypatch.setattr(store, "_connect", lambda: connection)

    with pytest.raises(ConnectionError, match="database migrate"):
        store.get_error("missing")

    _assert_no_ddl(connection)
