# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in checks of monitoring's trace administration on the agent store.

Monitoring backfills the agent service's durable runs, and the online migration installs
the agent store's trace columns before monitoring's reader is verified. Needs the agent
service and monitoring parts, so it skips when either is missing (design section 2.7), and
the disposable task socket (GEONEMO_TEST_AGENT_PG_DSN). The agent store's own trace checks
are in its tests (test_agent_run_trace_postgres.py).
"""

import pytest

from deploy_parts import missing

if missing("reference/orchestration/agent-service", "reference/application/monitoring"):
    pytest.skip("needs the agent service and monitoring parts", allow_module_level=True)

from geonemo.reference.application.monitoring import trace_backfill
from test_agent_instance_postgres import postgres_store, seed  # noqa: F401
from test_agent_run_trace_postgres import turn


def test_durable_backfill_requires_proof_and_unchanged_manifest_and_rolls_back(
    postgres_store,  # noqa: F811
    tmp_path,
):
    store = postgres_store
    store.ensure_schema()
    agent, _, deployment = seed(store)
    run = turn(store, agent, deployment)
    store.fail_run(run.id, "fixture finalized")
    with store._connect() as connection:
        connection.execute(
            "UPDATE geonemo_agents.runs SET trace_context=NULL WHERE id=%s", (run.id,)
        )
        connection.execute(
            "UPDATE geonemo_agents.deployments SET trace_environment=NULL, "
            "trace_phoenix_project=NULL WHERE id=%s",
            (deployment.id,),
        )
    manifest, backup, journal = [
        tmp_path / name for name in ("manifest.json", "backup.json", "journal.json")
    ]
    result = trace_backfill.dry_run(
        store,
        environment="verified-development",
        phoenix_project="retained-project",
        manifest=manifest,
        backup=backup,
    )
    assert len(result["contexts"]) == 1
    assert "private fixture input" not in manifest.read_text() + backup.read_text()
    assert store.get_run(run.id).trace_context is None
    with pytest.raises(ValueError, match="writers must be stopped"):
        trace_backfill.apply(store, manifest=manifest, journal=journal)
    trace_backfill.apply(store, manifest=manifest, journal=journal, writers_stopped=True)
    assert store.get_run(run.id).trace_context.phoenix_project == "retained-project"
    second = trace_backfill.dry_run(
        store,
        environment="verified-development",
        phoenix_project="retained-project",
        manifest=tmp_path / "second.json",
        backup=tmp_path / "second-backup.json",
    )
    assert second["contexts"] == [] and second["associations"] == []
    trace_backfill.rollback(store, journal=journal, writers_stopped=True)
    assert store.get_run(run.id).trace_context is None


def test_online_cli_installs_trace_columns_before_agent_reader_verification(
    postgres_store,  # noqa: F811
    monkeypatch,
):
    from unittest.mock import MagicMock

    from geonemo.core import cli
    from geonemo.core.config import Settings
    from geonemo.knowledge.gkb import catalog
    from geonemo.knowledge.spatial_catalog import postgres
    from geonemo.reference.application.monitoring import agent_monitoring
    from geonemo.reference.application.monitoring import store as telemetry_store

    postgres_store.ensure_schema()
    agent, _, deployment = seed(postgres_store)
    run = turn(postgres_store, agent, deployment)
    postgres_store.fail_run(run.id, "retained", trace_id="legacy-trace")
    with postgres_store._connect() as c:
        c.execute("DROP TABLE geonemo_agents.trace_relations")
        c.execute(
            "ALTER TABLE geonemo_agents.runs DROP COLUMN trace_context, "
            "DROP COLUMN trace_root_span_id"
        )
        c.execute(
            "ALTER TABLE geonemo_agents.deployments DROP COLUMN trace_environment, "
            "DROP COLUMN trace_phoenix_project"
        )
        c.execute("DELETE FROM geonemo_agents.schema_migrations WHERE version=11")
    stores = [
        (catalog, "PostgresArtifactCatalog"),
        (postgres, "PostgresSpatialCatalog"),
        (telemetry_store, "PostgresTelemetryStore"),
        (agent_monitoring, "PostgresAgentMonitoringStore"),
    ]
    if not missing("packs/maritime"):
        from geonemo.packs.maritime.vessel_detection import postgres_store as vessel_store

        stores.append((vessel_store, "PostgresVesselDetectionStore"))
    for module, name in stores:
        monkeypatch.setattr(module, name, MagicMock())
    # database migrate also builds the catalog event feed's index (P90). Point it at the same
    # disposable database, where no catalog outbox exists, so the real step runs and skips.
    settings = Settings(
        _env_file=None,
        agents_migration_database_url=postgres_store.dsn,
        catalog_migration_database_url=postgres_store.dsn,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    cli.database_migrate(online=True)
    restored = postgres_store.get_run(run.id)
    assert restored.trace_id == "legacy-trace" and restored.error == "retained"
    assert restored.trace_context is None
