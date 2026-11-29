# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in checks of the agent store's run trace identity on the disposable task socket.

Monitoring's backfill of these runs and the online migration that needs every part are in
deploy/tests/test_agent_traces_across_parts.py.
"""

import pytest

from geonemo.client.agent_runs import AgentTraceRelation, request_uuid
from geonemo.reference.orchestration.agent_service.store import AgentConflictError
from test_agent_instance_postgres import postgres_store, seed  # noqa: F401


def turn(store, agent, deployment, *, relations=None):
    conversation = store.create_conversation(
        agent_id=agent.id, deployment_id=deployment.id, project_id=deployment.project_id, title=None
    )
    return store.create_run(conversation.id, "private fixture input", trace_relations=relations)


def test_postgres_identity_is_atomic_scoped_immutable_and_causal_relations_are_paginated(
    postgres_store,  # noqa: F811
):
    store = postgres_store
    store.ensure_schema()
    agent, release, deployment = seed(store)
    source = turn(store, agent, deployment)
    identity = source.trace_context
    assert identity and identity.release_id == release.id
    with pytest.raises(AgentConflictError):
        store.bind_trace_context(source.id, identity.model_copy(update={"project_id": "other"}))
    value = request_uuid(source.id).hex
    store.record_run_trace(source.id, value, root_span_id=value[-16:])
    store.fail_run(source.id, "fixture source finalized")
    assert store.get_run(source.id).trace_id == value
    assert store.get_run(source.id).trace_root_span_id == value[-16:]
    target = turn(
        store, agent, deployment, relations=[AgentTraceRelation(predecessor_run_id=source.id)]
    )
    assert store.list_runs(related_to_run_id=source.id, limit=1)[0][0].id == target.id
    assert store.list_runs(related_to_run_id=target.id)[0][0].id == source.id
    memberships = [AgentTraceRelation(workflow_execution_id="shared")]
    store.add_trace_relations(source.id, memberships)
    store.add_trace_relations(source.id, memberships)
    store.add_trace_relations(target.id, memberships)
    assert store.list_runs(workflow_execution_id="shared", limit=1, offset=1)[1] == 2
    assert store.list_runs(agent_instance_id="not-a-uuid")[1] == 0
    # GET /v1/run-traces reads a page's relations in one query (#96).
    unrelated = turn(store, agent, deployment)
    # A run created without relations still has its own workflow execution membership.
    assert [
        r.workflow_execution_id is not None for r in store.run_trace_relations(unrelated.id)
    ] == [True]
    assert store.runs_trace_relations([source.id, target.id, unrelated.id, "not-a-uuid"]) == {
        source.id: store.run_trace_relations(source.id),
        target.id: store.run_trace_relations(target.id),
        unrelated.id: store.run_trace_relations(unrelated.id),
        "not-a-uuid": [],
    }


def test_installed_baseline_receives_trace_migration_without_rewriting_runs(postgres_store):  # noqa: F811
    from geonemo.reference.orchestration.agent_service.schema import apply_agent_schema

    store = postgres_store
    store.ensure_schema()
    agent, _, deployment = seed(store)
    run = turn(store, agent, deployment)
    store.fail_run(run.id, "unchanged history", trace_id="legacy-receipt")
    with store._connect() as connection:
        # Reproduce the installed pre-tracing baseline, including existing runs.
        connection.execute("DROP TABLE geonemo_agents.trace_relations")
        connection.execute(
            "ALTER TABLE geonemo_agents.runs DROP COLUMN trace_context, "
            "DROP COLUMN trace_root_span_id"
        )
        connection.execute(
            "ALTER TABLE geonemo_agents.deployments DROP COLUMN trace_environment, "
            "DROP COLUMN trace_phoenix_project"
        )
        connection.execute("DELETE FROM geonemo_agents.schema_migrations WHERE version=11")
    with store._connect() as connection:
        apply_agent_schema(connection, online=True)
    restored = store.get_run(run.id)
    assert restored.trace_id == "legacy-receipt" and restored.trace_context is None
    assert restored.error == "unchanged history"
    assert store.conversation_messages(run.conversation_id)[0].content == "private fixture input"
    with store._connect() as connection:
        assert (
            connection.execute(
                "SELECT version FROM geonemo_agents.schema_migrations WHERE version=11"
            ).fetchone()["version"]
            == 11
        )
