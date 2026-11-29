# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from geonemo.reference.orchestration.agent_service.schema import apply_agent_schema


class _RecordingConnection:
    def __init__(self) -> None:
        self.statements: list[str] = []

    def execute(self, statement: str):
        self.statements.append(statement)
        return self

    def fetchone(self):
        return {"relation": None}

    def fetchall(self):
        return []


def test_fresh_agent_deployments_schema_defines_canary_timestamp_once() -> None:
    connection = _RecordingConnection()

    apply_agent_schema(connection)

    create_deployments = next(
        statement
        for statement in connection.statements
        if "CREATE TABLE IF NOT EXISTS geonemo_agents.deployments" in statement
    )
    assert create_deployments.lower().count("canary_succeeded_at timestamptz") == 1


class _InstalledConnection(_RecordingConnection):
    def fetchone(self):
        return {"relation": "geonemo_agents.schema_migrations"}

    def fetchall(self):
        return [{"version": version} for version in (*range(1, 8), 9, 10, 11, 12, 13)]


def test_installed_schema_does_not_repeat_quiescence_or_ddl():
    connection = _InstalledConnection()
    apply_agent_schema(connection, online=True)
    statements = "\n".join(connection.statements)
    assert "Resolve interrupted work" not in statements
    assert "734063074" not in statements
    assert all(word not in statements for word in ("CREATE", "ALTER", "DROP", "UPDATE"))


def test_dataset_scope_upgrade_adds_an_empty_grant_without_rewriting_instances():
    class BeforeDatasets(_InstalledConnection):
        def fetchall(self):
            return [{"version": version} for version in (*range(1, 8), 9, 10, 11)]

    connection = BeforeDatasets()
    apply_agent_schema(connection, online=True)
    sql = "\n".join(connection.statements)
    assert "datasets jsonb NOT NULL DEFAULT '[]'::jsonb" in sql
    assert "UPDATE" not in sql and "DROP" not in sql and "DO $$" not in sql


def test_online_legacy_upgrade_fails_before_any_ddl():
    import pytest

    connection = _RecordingConnection()
    with pytest.raises(RuntimeError, match="installed agents baseline"):
        apply_agent_schema(connection, online=True)
    assert not any("CREATE" in sql for sql in connection.statements)


def test_online_execution_upgrade_requires_host_local_preflight():
    import pytest

    class BeforeExecution(_InstalledConnection):
        def fetchall(self):
            return [{"version": version} for version in (*range(1, 8), 9)]

    connection = BeforeExecution()
    with pytest.raises(RuntimeError, match="host-local database migrate"):
        apply_agent_schema(connection, online=True)
    assert not any("CREATE" in sql for sql in connection.statements)


def test_event_cursor_upgrade_is_additive_and_applies_online():
    class BeforeCursors(_InstalledConnection):
        def fetchall(self):
            return [{"version": version} for version in (*range(1, 8), 9, 10, 11, 12)]

    connection = BeforeCursors()
    apply_agent_schema(connection, online=True)
    sql = "\n".join(connection.statements)
    assert "CREATE TABLE IF NOT EXISTS geonemo_agents.event_cursors" in sql
    assert "PRIMARY KEY (feed, key)" in sql and "VALUES(13)" in sql
    assert all(word not in sql for word in ("UPDATE", "DROP", "ALTER", "DO $$"))
    # The wake journal's program, which the live rollout fingerprints, does not run again.
    assert "event_journal" not in sql
