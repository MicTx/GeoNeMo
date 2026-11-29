# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service API serves the reads monitoring's reader port needs (#96).

The wider run filters on ``GET /v1/runs`` and the runs' trace identities and relations on
``GET /v1/run-traces``. Monitoring's HTTP reader on these reads is checked against the
in-process reader in deploy/tests/test_monitoring_reads_agent_service_over_http.py, which
needs both parts.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from geonemo.client.agent_runs import AgentTraceRelation
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.reference.orchestration.agent_service.service_reader import (
    attach as attach_service_reader,
)
from test_agent_hosting import _healthy_store


@pytest.fixture
def system():
    store, agent, release, deployment = _healthy_store()
    store.trace_project = "dev-agents"
    store.deployments[deployment.id].trace_phoenix_project = "dev-agents"
    store.append_deployment_log(deployment.id, "info", "deployment started")
    runs = []
    for i in range(3):
        conversation = store.create_conversation(
            agent_id=agent.id,
            deployment_id=deployment.id,
            project_id=deployment.project_id,
            title=None,
        )
        relations = [
            AgentTraceRelation(workflow_execution_id="shared"),
            AgentTraceRelation(workflow_execution_id=f"own-{i}"),
        ]
        run = store.create_run(conversation.id, "private prompt", trace_relations=relations)
        store.bind_trace_context(run.id, run.trace_context)
        store.add_trace_relations(run.id, relations)
        runs.append(run)
    settings = Settings(agents_enabled=True)
    runtime = SimpleNamespace(settings=settings, agent_store=store)
    attach_service_reader(runtime)
    application = create_app(settings=settings, runtime=runtime)
    application.state.runtime = runtime
    with TestClient(application) as client:
        yield SimpleNamespace(
            client=client,
            runtime=runtime,
            store=store,
            agent=agent,
            release=release,
            deployment=deployment,
            runs=runs,
        )


def test_runs_take_the_wider_filters_and_run_traces_carry_trace_identity(system):
    client, first = system.client, system.runs[0]
    shared = client.get("/v1/runs", params={"workflow_execution_id": "shared"}).json()
    assert shared["total"] == 3 and "trace_context" not in shared["items"][0]
    assert (
        client.get("/v1/runs", params={"conversation_id": first.conversation_id}).json()["total"]
        == 1
    )
    assert client.get("/v1/runs", params={"related_to_run_id": first.id}).json()["total"] == 2
    assert client.get("/v1/runs", params={"release_id": "other"}).json()["total"] == 0
    assert (
        client.get("/v1/runs", params={"deployment_id": system.deployment.id}).json()["total"] == 3
    )
    page = client.get("/v1/run-traces", params={"workflow_execution_id": "own-0"}).json()
    assert page["total"] == 1
    (item,) = page["items"]
    assert item["id"] == first.id
    assert item["trace_context"]["run_id"] == first.id
    assert {r["workflow_execution_id"] for r in item["trace_relations"]} == {"shared", "own-0"}
    assert "private prompt" not in client.get("/v1/run-traces").text
    one = client.get(f"/v1/run-traces/{first.id}").json()
    assert one == item
    assert client.get("/v1/run-traces/unknown").status_code == 404
    assert client.get("/v1/run-traces?limit=501").status_code == 422
    assert client.get("/v1/run-traces", params={"project_id": "../x"}).status_code == 422


def test_a_run_identity_that_is_not_a_uuid_is_not_found_without_a_query():
    from geonemo.reference.orchestration.agent_service.postgres_store import PostgresAgentStore
    from geonemo.reference.orchestration.agent_service.store import AgentNotFoundError

    # No database answers this DSN: the identity is refused before any query.
    store = PostgresAgentStore("postgresql://fixture@127.0.0.1:1/agents")
    with pytest.raises(AgentNotFoundError):
        store.get_run("unknown")
