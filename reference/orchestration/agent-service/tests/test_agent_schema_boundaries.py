# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's schemas: application paths never run DDL, and online migration.

Moved from core/tests/test_schema_boundaries.py, whose SQL spy they use.
"""

from __future__ import annotations

from datetime import UTC, datetime

from geonemo.reference.orchestration.agent_service.models import Agent, AgentLifecycle
from geonemo.reference.orchestration.agent_service.postgres_store import PostgresAgentStore
from test_schema_boundaries import _assert_no_ddl, _SqlSpyConnection


def test_agent_custom_profile_update_uses_existing_durable_columns(monkeypatch) -> None:
    connection = _SqlSpyConnection(
        lambda sql: {"id": "agent-1"} if "UPDATE geonemo_agents.agents" in sql else None
    )
    store = PostgresAgentStore("postgresql://unused")
    store._schema_ready = True
    monkeypatch.setattr(store, "_connect", lambda: connection)
    expected = Agent(
        id="agent-1",
        name="coast-observer",
        description="Custom definition",
        created_at=datetime.now(UTC),
        lifecycle=AgentLifecycle.DEPRECATED,
        interaction_modes=[],
        source_revision="custom:" + "a" * 40,
    )
    monkeypatch.setattr(store, "get_agent", lambda _agent_id: expected)

    result = store.update_agent_profile(
        "agent-1",
        lifecycle=AgentLifecycle.DEPRECATED,
        interaction_modes=[],
        source_revision="custom:" + "a" * 40,
        synchronized_at=datetime.now(UTC),
    )

    assert result == expected
    sql = "\n".join(connection.statements)
    assert "UPDATE geonemo_agents.agents" in sql
    assert "source_revision" in sql
    assert "source_synchronized_at" in sql
    _assert_no_ddl(connection)


def test_online_agent_verification_follows_additive_migration(monkeypatch):
    from unittest.mock import MagicMock

    from geonemo.core import cli, core_schema
    from geonemo.knowledge.gkb import catalog
    from geonemo.knowledge.spatial_catalog import postgres
    from geonemo.reference.orchestration.agent_service import postgres_store, schema

    # The toolkit's schemas and this part's; the other parts' tests check theirs.
    monkeypatch.setattr(
        cli._CLI,
        "migrations",
        [m for m in cli._CLI.migrations if m.name in {"gkb", "catalog", "agents"}],
    )
    for module, name in (
        (catalog, "PostgresArtifactCatalog"),
        (postgres, "PostgresSpatialCatalog"),
    ):
        monkeypatch.setattr(module, name, MagicMock())
    # Core's status tables, which monitoring's program creates when it is listed too.
    monkeypatch.setattr(core_schema, "verify_status_schema", MagicMock())
    agents = MagicMock()
    monkeypatch.setattr(postgres_store, "PostgresAgentStore", lambda _: agents)
    monkeypatch.setattr(cli, "get_settings", MagicMock())
    installed = []
    monkeypatch.setattr(
        schema, "apply_agent_schema", lambda *_args, **_kwargs: installed.append(10)
    )

    def verify():
        assert installed == [10], "new columns cannot be required before their additive migration"

    agents.verify_schema.side_effect = verify
    monkeypatch.setattr(core_schema, "ensure_event_feed_index", MagicMock())
    cli.database_migrate(online=True)
    agents.verify_schema.assert_called_once_with()
    agents.ensure_schema.assert_not_called()
