# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The retired collection workflows' records go only through the operator's purge (#91).

The PostgreSQL test is opt-in, like the other agent schema tests: set
GEONEMO_TEST_AGENT_PG_DSN to a disposable socket fixture.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from geonemo.reference.orchestration.agent_service import legacy_workflows
from geonemo.reference.orchestration.agent_service.legacy_workflows import (
    CONFIRMATION,
    purge_legacy_workflows,
)

pytest_plugins = ["test_agent_instance_postgres"]


class Connection:
    """Answers the purge's statements for the given row counts (None: table missing)."""

    def __init__(self, **tables):
        self.tables = dict(tables)
        self.statements = []

    def execute(self, statement, params=()):
        self.statements.append(statement)
        if statement.startswith("SELECT to_regclass"):
            table = params[0].removeprefix("geonemo_agents.")
            return SimpleNamespace(fetchone=lambda: {"present": self.tables.get(table) is not None})
        if statement.startswith("SELECT count(*)"):
            table = statement.rsplit(".", 1)[1]
            return SimpleNamespace(fetchone=lambda: {"rows": self.tables[table]})
        if statement.startswith("DROP TABLE"):
            self.tables[statement.rsplit(".", 1)[1]] = None
        return SimpleNamespace(fetchone=lambda: None)

    def drops(self):
        return [s for s in self.statements if s.startswith("DROP")]


def test_without_confirmation_it_only_counts():
    connection = Connection(collection_workflows=2, collection_work_items=5)
    result = purge_legacy_workflows(connection)
    assert result["tables"] == {"collection_work_items": 5, "collection_workflows": 2}
    assert result["purged"] is False and CONFIRMATION in result["next"]
    assert connection.drops() == []
    # It holds the agent schema's migration lock, so it never runs beside a migration.
    assert "SELECT pg_advisory_xact_lock(%s)" in connection.statements


def test_a_wrong_confirmation_deletes_nothing():
    connection = Connection(collection_workflows=2, collection_work_items=5)
    with pytest.raises(ValueError, match="requires --confirmation"):
        purge_legacy_workflows(connection, confirmation="yes")
    assert connection.drops() == []


def test_the_exact_confirmation_drops_both_tables_items_first():
    connection = Connection(collection_workflows=2, collection_work_items=5)
    result = purge_legacy_workflows(connection, confirmation=CONFIRMATION)
    assert result["purged"] is True
    assert result["dropped"] == ["collection_work_items", "collection_workflows"]
    assert connection.drops() == [
        "DROP TABLE geonemo_agents.collection_work_items",
        "DROP TABLE geonemo_agents.collection_workflows",
    ]


def test_missing_tables_are_reported_and_never_dropped():
    connection = Connection(collection_workflows=None, collection_work_items=None)
    assert purge_legacy_workflows(connection)["next"] == "nothing to purge"
    result = purge_legacy_workflows(connection, confirmation=CONFIRMATION)
    assert result["tables"] == {"collection_work_items": None, "collection_workflows": None}
    assert result["dropped"] == [] and connection.drops() == []


def test_the_command_uses_the_migration_role_and_refuses_a_wrong_phrase(monkeypatch):
    import psycopg

    from geonemo.core import cli, config
    from geonemo.core.config import Settings

    settings = Settings(
        _env_file=None,
        agents_database_url="postgresql://runtime@db/agents",
        agents_migration_database_url="postgresql://migrator@db/agents",
    )
    # The command reads its settings through the part registry (parts.command_settings).
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    connections = []

    class Connect(Connection):
        def __init__(self, dsn, **kwargs):
            super().__init__(collection_workflows=1, collection_work_items=3)
            self.dsn = dsn
            connections.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(psycopg, "connect", Connect)
    runner = CliRunner()
    counted = runner.invoke(cli.app, ["agents", "purge-legacy-workflows"])
    assert counted.exit_code == 0, counted.output
    assert json.loads(counted.output)["tables"]["collection_work_items"] == 3
    assert connections[-1].dsn == settings.resolve_agents_migration_database_url()
    assert connections[-1].drops() == []
    refused = runner.invoke(
        cli.app, ["agents", "purge-legacy-workflows", "--confirmation", "purge"]
    )
    assert refused.exit_code != 0 and connections[-1].drops() == []
    purged = runner.invoke(
        cli.app, ["agents", "purge-legacy-workflows", "--confirmation", CONFIRMATION]
    )
    assert purged.exit_code == 0, purged.output
    assert json.loads(purged.output)["purged"] is True and len(connections[-1].drops()) == 2


# The DDL that agent schema version 6 ran before #91, to stand for an installed database.
_RETIRED_DDL = (
    """CREATE TABLE geonemo_agents.collection_workflows (
        id uuid PRIMARY KEY,
        instance_id uuid NOT NULL UNIQUE REFERENCES geonemo_agents.instances(id),
        record jsonb NOT NULL
    )""",
    """CREATE TABLE geonemo_agents.collection_work_items (
        id uuid PRIMARY KEY,
        workflow_id uuid NOT NULL REFERENCES geonemo_agents.collection_workflows(id),
        record jsonb NOT NULL
    )""",
)


def test_postgres_migrate_no_longer_creates_them_and_the_purge_drops_them(postgres_store):
    from psycopg.types.json import Jsonb

    from test_agent_instance_postgres import seed

    store = postgres_store
    store.ensure_schema()
    with store._connect() as connection:
        versions = {
            row["version"]
            for row in connection.execute("SELECT version FROM geonemo_agents.schema_migrations")
        }
        assert 6 in versions
        assert purge_legacy_workflows(connection)["tables"] == {
            "collection_work_items": None,
            "collection_workflows": None,
        }
    store.verify_schema()
    # A database from before #91 still has the tables and their records.
    _, release, _ = seed(store)
    from test_agent_hosting import IMAGE_PREFIX, IMAGE_REF, _archive, admit_agent_root

    instance = store.create_instance(
        base=release,
        admitted=admit_agent_root(
            _archive(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)
        ),
        name="Legacy managed instance",
        specialization={},
        initial_prompt="Publish assigned findings",
        project_id="coast-project",
        collections=["north"],
        swarm_name=None,
        ttl_seconds=None,
        request_digest="legacy-purge-v1",
        idempotency_key="legacy-purge",
    )
    with store._connect() as connection:
        for statement in _RETIRED_DDL:
            connection.execute(statement)
        workflow = "00000000-0000-4000-8000-000000000001"
        connection.execute(
            "INSERT INTO geonemo_agents.collection_workflows VALUES (%s, %s, %s)",
            (workflow, instance.id, Jsonb({"id": workflow})),
        )
        for index in range(2):
            connection.execute(
                "INSERT INTO geonemo_agents.collection_work_items VALUES (%s, %s, %s)",
                (f"00000000-0000-4000-8000-00000000001{index}", workflow, Jsonb({})),
            )
    with store._connect() as connection:
        assert purge_legacy_workflows(connection)["tables"] == {
            "collection_work_items": 2,
            "collection_workflows": 1,
        }
    with store._connect() as connection:
        assert (
            connection.execute(
                "SELECT count(*) AS n FROM geonemo_agents.collection_work_items"
            ).fetchone()["n"]
            == 2
        )
        result = purge_legacy_workflows(connection, confirmation=CONFIRMATION)
    assert result["dropped"] == ["collection_work_items", "collection_workflows"]
    store.ensure_schema()
    with store._connect() as connection:
        assert purge_legacy_workflows(connection)["next"] == "nothing to purge"
        # Monitoring's trace backfill reads no work items once the table is gone
        # (reference/application/monitoring/tests/test_trace_backfill_retired_table.py).
        assert (
            connection.execute(
                "SELECT to_regclass('geonemo_agents.collection_work_items') AS t"
            ).fetchone()["t"]
            is None
        )
        # The instance record itself stays.
        assert (
            connection.execute(
                "SELECT count(*) AS n FROM geonemo_agents.instances WHERE id=%s", (instance.id,)
            ).fetchone()["n"]
            == 1
        )
    assert legacy_workflows.TABLES == ("collection_work_items", "collection_workflows")
