# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in tests against a task-owned, network-isolated PostgreSQL socket fixture.

Set GEONEMO_TEST_AGENT_PG_DSN to the disposable socket connection string.
This fixture must be disposable. Every test creates and removes its own database.
"""

from __future__ import annotations

# The upgrade rehearsal (ci/server/upgrade_rehearsal.py) imports this module inside the
# previous release's image, which only has the old geonemo_services names. Keep them until
# the alias is removed (decision P63).
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from ci_fixtures import postgres_options
from geonemo_services.agents import schema
from geonemo_services.agents.controller import AgentController
from geonemo_services.agents.models import DeploymentStatus
from geonemo_services.agents.postgres_store import PostgresAgentStore
from geonemo_services.agents.store import (
    AgentConflictError,
    AgentNotFoundError,
)
from geonemo_services.api.agent_definitions import get_agent_definition
from geonemo_services.config import Settings
from test_agent_hosting import IMAGE_PREFIX, IMAGE_REF, LOCKED_VALIDATOR, _archive, admit_agent_root
from test_agent_instances import Platform, launch


@pytest.fixture
def postgres_store():
    dsn = os.getenv("GEONEMO_TEST_AGENT_PG_DSN")
    if not dsn:
        pytest.skip("requires the explicit disposable PostgreSQL socket fixture")
    options = postgres_options(dsn)
    name = "agent_instances_test_" + uuid.uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as admin:
        if options.get("host") == "postgres":
            marker = admin.execute("SHOW cluster_name").fetchone()[0]
            assert marker == "geonemo-ci-disposable", "PostgreSQL fixture ownership differs"
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    store = PostgresAgentStore(make_conninfo(dsn, dbname=name))
    try:
        yield store
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def seed(store):
    imported = store.create_import(
        admit_agent_root(_archive(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    release = store.commit_import(imported.id)
    deployment = store.create_deployment(
        agent_id=release.agent_id,
        release_id=release.id,
        channel="candidate",
        project_id="coast-project",
        collections=["north", "south"],
        ttl_seconds=28800,
    )
    store.update_deployment(deployment.id, status=DeploymentStatus.HEALTHY)
    return store.get_agent(release.agent_id), release, deployment


def test_staged_import_archive_can_be_rechecked_before_release_creation(postgres_store):
    store = postgres_store
    store.ensure_schema()
    admitted = admit_agent_root(_archive(), image_ref=IMAGE_REF)
    imported = store.create_import(
        admitted, source_repository=None, source_revision=None, ci_provenance={}
    )
    assert store.import_archive(imported.id) == admitted.archive
    assert store.get_import(imported.id).committed_release_id is None
    assert store.list_agents() == []
    with pytest.raises(AgentNotFoundError, match="agent import was not found"):
        store.import_archive(str(uuid.uuid4()))


def test_registered_dataset_scope_survives_postgres_roundtrip(postgres_store):
    store = postgres_store
    store.ensure_schema()
    agent, release, _ = seed(store)
    deployment = store.create_deployment(
        agent_id=agent.id,
        release_id=release.id,
        channel="candidate",
        project_id="coast-project",
        collections=[],
        datasets=["conus"],
        ttl_seconds=28800,
    )
    assert store.get_deployment(deployment.id).datasets == ["conus"]


def test_fresh_install_atomic_launch_pool_and_persistent_history(postgres_store):
    store = postgres_store
    store.ensure_schema()
    agent, release, _ = seed(store)
    runtime = SimpleNamespace(
        agent_store=store,
        agent=agent,
        release=release,
        agent_platform=LOCKED_VALIDATOR,
        settings=Settings(
            _env_file=None,
            agent_allowed_image_prefixes=[IMAGE_PREFIX],
            gkb_projection_enabled=False,
        ),
        catalog_collections=set,
        _vectors={},
        vector_store=None,
        spatial_catalog=SimpleNamespace(collection_counts=lambda **kw: {"north": 1, "south": 0}),
    )
    instance = launch(runtime)
    assert launch(runtime).id == instance.id
    platform = Platform()
    controller = AgentController(store, platform)
    controller.process_once()
    persisted = store.get_instance(instance.id)
    assert persisted.conversation_id
    assert store.instance_runs(instance.id)[1] == 1
    second = store.create_run(persisted.conversation_id, "second", idempotency_key="second")
    assert (
        store.create_run(persisted.conversation_id, "second", idempotency_key="second").id
        == second.id
    )
    store.create_run(persisted.conversation_id, "third", idempotency_key="third")
    run = store.claim_run()
    assert store.claim_run() is None
    barrier = Barrier(2)

    def finish():
        barrier.wait(timeout=3)
        return controller._execute_run(run)

    def enqueue():
        barrier.wait(timeout=3)
        return store.create_run(persisted.conversation_id, "concurrent follow-up")

    with ThreadPoolExecutor(max_workers=2) as pool:
        completed = pool.submit(finish)
        queued = pool.submit(enqueue)
        assert completed.result(timeout=4) == 0
        queued.result(timeout=4)
    controller.process_once()
    assert store.instance_runs(instance.id)[1] == 4
    assert store.list_instances(live_only=True, search="investigator")[1] == 1
    assert store.get_instance(instance.id).specialization["system_instructions"] == "Use north"
    assert get_agent_definition(agent.id, runtime).definition_digest == release.definition_digest
    store.update_deployment(instance.deployment_id, status=DeploymentStatus.STOPPING)
    stopped = store.update_deployment(
        instance.deployment_id,
        status=DeploymentStatus.HEALTHY,
        platform_deployment_id="late-binding",
    )
    assert stopped.status == DeploymentStatus.STOPPING
    assert stopped.platform_deployment_id == "late-binding"


def test_generic_checkpoint_commit_is_atomic_and_survives_store_restart(postgres_store):
    from geonemo_services.agents.execution import ExecutionService
    from geonemo_services.events.store import PostgresEventStore
    from geonemo_services.events.wakes import WakeService
    from geonemo_services_client.agent_execution import EXECUTION_CONTRACT, TaskCommit, TaskInput

    store = postgres_store
    store.ensure_schema()
    agent, release, _ = seed(store)
    runtime = SimpleNamespace(
        agent_store=store,
        agent=agent,
        release=release,
        agent_platform=LOCKED_VALIDATOR,
        settings=Settings(
            _env_file=None,
            agent_allowed_image_prefixes=[IMAGE_PREFIX],
            gkb_projection_enabled=False,
            agent_event_wakes_enabled=True,
        ),
        catalog_collections=set,
        _vectors={},
        vector_store=None,
        spatial_catalog=SimpleNamespace(collection_counts=lambda **kw: {"north": 1, "south": 0}),
    )
    events = PostgresEventStore(store)
    runtime.agent_wakes = WakeService(runtime, events)
    execution = runtime.agent_execution = ExecutionService(runtime, events)
    instance = launch(runtime)
    store.update_instance(instance.id, execution_contract=EXECUTION_CONTRACT)
    platform = Platform()
    AgentController(store, platform, execution=execution).process_once(execute_runs=False)
    with events.transaction() as tx:
        task = tx.tasks(instance.id)[0]
    commit = TaskCommit(
        assignment_token=task.assignment_token,
        lease_epoch=task.lease_epoch,
        outcome="continue",
        checkpoint={"opaque_cursor": "701"},
        tasks=[TaskInput(key="next", input="Continue the audit")],
    )
    barrier = Barrier(2)

    def write():
        barrier.wait(timeout=3)
        return execution.commit(instance.id, task.id, commit)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(write), pool.submit(write)
        assert a.result(timeout=4) == b.result(timeout=4)
    restarted = ExecutionService(runtime, PostgresEventStore(PostgresAgentStore(store.dsn)))
    page = restarted.tasks(instance.id)
    assert page.total == 2 and page.items[0].checkpoint == {"opaque_cursor": "701"}
    with pytest.raises(AgentConflictError, match="differently"):
        restarted.commit(
            instance.id, task.id, commit.model_copy(update={"checkpoint": {"changed": True}})
        )


def test_upgrade_backfills_all_conversations_without_losing_work(postgres_store, monkeypatch):
    store = postgres_store
    with store._connect() as connection:
        schema._apply_legacy_schema(connection)
        # The current store writes trace fields while this fixture deliberately
        # omits the instance schema. Version-10 upgrade coverage is separate.
        schema._apply_trace_schema(connection)
        schema._apply_dataset_schema(connection)
    store._schema_ready = True
    agent, release, deployment = seed(store)
    old = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title="Old conversation",
    )
    store.begin_conversation_close(old.id)
    store.complete_conversation_close(old.id)
    latest = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title="Latest conversation",
    )
    run_id, input_id, output_id = (str(uuid.uuid4()) for _ in range(3))
    with store._connect() as c:
        c.execute(
            """INSERT INTO geonemo_agents.conversation_messages
            (id,conversation_id,sequence,role,content) VALUES
            (%s,%s,1,'user','legacy input'),(%s,%s,2,'assistant','legacy result')""",
            (input_id, old.id, output_id, old.id),
        )
        c.execute(
            """INSERT INTO geonemo_agents.runs
            (id,conversation_id,deployment_id,status,input_message_id,input_sequence,output_message_id)
            VALUES (%s,%s,%s,'succeeded',%s,1,%s)""",
            (run_id, old.id, deployment.id, input_id, output_id),
        )
    store.ensure_schema()
    instance = store.instance_for_deployment(deployment.id)
    assert instance.id == deployment.id
    assert instance.conversation_id == latest.id
    assert instance.initial_prompt == ""
    assert instance.definition_digest == release.definition_digest
    assert store.instance_archive(instance.id) == store.release_archive(release.id)
    assert store.instance_runs(instance.id)[0][0].id == run_id
    assert store.conversation_messages(old.id)[1].content == "legacy result"
    assert len(store.list_conversations()) == 2
    store.ensure_schema()
    assert store.list_instances()[1] == 1
    assert store.instance_runs(instance.id)[1] == 1


def test_legacy_migration_refuses_live_owner_and_ambiguous_active_work(postgres_store):
    store = postgres_store
    store.ensure_schema()
    with store.coordinator():
        with pytest.raises(psycopg.errors.RaiseException, match="Stop the agent controller"):
            with store._connect() as connection:
                schema.apply_instance_schema(connection)
    agent, _, deployment = seed(store)
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title="Interrupted",
    )
    run = store.create_run(conversation.id, "work")
    store.claim_run()
    with pytest.raises(psycopg.errors.RaiseException, match="Resolve interrupted work"):
        with store._connect() as connection:
            schema.apply_instance_schema(connection)
    assert store.get_run(run.id).status.value == "running"


def test_live_migration_and_recovery_preserve_execution_owner(postgres_store):
    store = postgres_store
    store.ensure_schema()
    agent, _, deployment = seed(store)
    with store._connect() as connection:
        schema.apply_instance_schema(connection)
    conversation = store.create_conversation(
        agent_id=agent.id, deployment_id=deployment.id, project_id="coast-project", title="Live"
    )
    initial = store.create_run(conversation.id, "active turn")
    followup = store.create_run(conversation.id, "next turn")
    with store.owned_run() as owned:
        assert owned.id == initial.id
        with store.coordinator():
            with store._connect() as connection:
                schema.apply_agent_schema(connection, online=True)
            assert store.recover_interrupted_work() == {"runs": 0, "deployments": 0}
        assert store.get_run(initial.id).status.value == "running"
        assert store.claim_run() is None
        store.complete_run(
            initial.id,
            content="finished",
            platform_session_id="same-session",
            trace_id=None,
            trace_url=None,
        )
    assert store.get_run(initial.id).status.value == "succeeded"
    with store.owned_run() as next_turn:
        assert next_turn.id == followup.id
        assert store.recover_interrupted_work()["runs"] == 0
    assert store.recover_interrupted_work()["runs"] == 1
    assert store.get_run(followup.id).error == "worker_interrupted"
    terminal = store.get_run(followup.id)
    assert store.fail_run(followup.id, "late provider failure") == terminal
    assert store.cancel_running_run(followup.id) == terminal
    with pytest.raises(AgentConflictError, match="ownership is no longer active"):
        store.complete_run(
            followup.id,
            content="late duplicate",
            platform_session_id="same-session",
            trace_id=None,
            trace_url=None,
        )
    assert len(store.conversation_messages(conversation.id)) == 3


def test_legacy_bootstrap_fences_claims_and_waits_for_active_work(postgres_store, monkeypatch):
    import importlib
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "deploy/production"))
    try:
        reaper = importlib.import_module("rollout_reconciler")
    finally:
        sys.path.pop(0)
    store = postgres_store
    store.ensure_schema()
    agent, release, deployment = seed(store)
    conversation = store.create_conversation(
        agent_id=agent.id, deployment_id=deployment.id, project_id="coast-project", title="Legacy"
    )
    run = store.create_run(conversation.id, "active legacy turn")
    store.claim_run()
    monkeypatch.setenv("GEONEMO_AGENTS_DATABASE_URL", store.dsn)

    class Engine:
        def __init__(self):
            self.signals = []
            self.running = True

        def owned(self, _):
            return {
                "Config": {"Labels": {"com.docker.compose.service": "agent-controller"}},
                "State": {"Running": self.running},
            }

        def run(self, *args):
            self.signals.append(args)
            if args[0] == "kill":
                # While idle shutdown is signalled, another connection cannot claim.
                with store._connect() as connection:
                    connection.execute("SET LOCAL lock_timeout='100ms'")
                    with pytest.raises(psycopg.errors.LockNotAvailable):
                        connection.execute("UPDATE geonemo_agents.runs SET status=status")
                self.running = False

    engine = Engine()
    assert reaper.bootstrap("legacy", engine)["status"] == "busy"
    assert engine.signals == []
    store.fail_run(run.id, "legacy finished")
    # The handoff helper needs ordinary runtime DML grants, not schema ownership.
    role = "rollout_runtime_" + uuid.uuid4().hex
    password = "ci-disposable-runtime-" + uuid.uuid4().hex
    with psycopg.connect(store.dsn, autocommit=True) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(password)
            )
        )
        admin.execute(
            sql.SQL("GRANT USAGE ON SCHEMA geonemo_agents TO {}").format(sql.Identifier(role))
        )
        admin.execute(
            sql.SQL(
                "GRANT SELECT, UPDATE ON geonemo_agents.deployments, geonemo_agents.runs TO {}"
            ).format(sql.Identifier(role))
        )
    try:
        monkeypatch.setenv(
            "GEONEMO_AGENTS_DATABASE_URL", make_conninfo(store.dsn, user=role, password=password)
        )
        result = reaper.bootstrap("legacy", engine)
    finally:
        with psycopg.connect(store.dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(role)))
            admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))
    assert result["status"] == "handed_off"
    assert result["cutoff"] > 0
    assert engine.signals == [
        ("update", "--restart=no", "legacy"),
        ("kill", "--signal", "INT", "legacy"),
    ]
