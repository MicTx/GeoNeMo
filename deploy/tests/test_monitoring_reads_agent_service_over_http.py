# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring reads the agent service over HTTP the same as in process (#96).

Needs the agent service and monitoring parts, so it skips when either is missing (design
section 2.7). The agent service's own reads are in its tests (test_run_trace_reads.py), the
HTTP reader's own behavior in monitoring's (test_agent_service_http.py).
"""

from __future__ import annotations

import httpx
import pytest

from deploy_parts import missing

if missing("reference/orchestration/agent-service", "reference/application/monitoring"):
    pytest.skip("needs the agent service and monitoring parts", allow_module_level=True)

from geonemo.client.transport import HttpTransport
from geonemo.core.agent_service_reader import AgentServiceUnavailableError
from geonemo.core.conflicts import RecordNotFoundError
from geonemo.reference.application.monitoring import agent_service_http
from geonemo.reference.application.monitoring.agent_service_http import (
    HttpAgentServiceReader,
)
from geonemo.reference.orchestration.agent_service.service_reader import (
    RuntimeAgentServiceReader,
)
from test_run_trace_reads import system as system_fixture

system = system_fixture

# Fields the HTTP API never serves (unserialized records, P33); the in-process reader has them.
PRIVATE = {
    "AgentDeployment": {
        "trace_environment",
        "trace_phoenix_project",
        "owner_id",
        "inference_binding",
        "managed_instance_id",
        "managed_workflow_id",
    },
    "Run": {"idempotency_key"},
}


def _public(record):
    return record.model_dump(mode="json", exclude=PRIVATE.get(type(record).__name__, set()))


def _through(client, seen=None):
    """An httpx client whose requests the app behind ``client`` (a TestClient) answers."""

    def handler(request):
        if seen is not None:
            seen.append(request.url.path)
        answer = client.request(
            request.method,
            request.url.raw_path.decode("ascii"),
            headers={k: v for k, v in request.headers.items() if k.lower() != "host"},
        )
        return httpx.Response(answer.status_code, headers=answer.headers, content=answer.content)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _http_reader(client, seen=None, **kwargs):
    return HttpAgentServiceReader(
        "http://agent-service-api:8000",
        token=kwargs.pop("token", "service-token"),
        transport_factory=lambda url, token: HttpTransport(
            url, token=token, client=_through(client, seen)
        ),
        **kwargs,
    )


def test_each_read_answers_the_same_over_http_as_in_process(system):
    local = RuntimeAgentServiceReader(system.runtime)
    remote = _http_reader(system.client)
    agent, deployment, first = system.agent, system.deployment, system.runs[0]
    assert [_public(a) for a in remote.list_agents()] == [_public(a) for a in local.list_agents()]
    assert _public(remote.get_agent(agent.id)) == _public(local.get_agent(agent.id))
    assert [_public(d) for d in remote.list_deployments(agent.id)] == [
        _public(d) for d in local.list_deployments(agent.id)
    ]
    for filters in ({}, {"agent_id": agent.id, "limit": 1, "offset": 0}):
        rows, total = remote.list_all_deployments(**filters)
        expected, expected_total = local.list_all_deployments(**filters)
        assert ([_public(d) for d in rows], total) == (
            [_public(d) for d in expected],
            expected_total,
        )
    assert remote.deployment_logs(deployment.id) == local.deployment_logs(deployment.id)
    for filters in (
        {},
        {"workflow_execution_id": "shared", "limit": 1, "offset": 1},
        {"related_to_run_id": first.id},
        {"conversation_id": first.conversation_id},
        {"deployment_id": deployment.id, "project_id": deployment.project_id},
        {"agent_instance_id": "unknown"},
    ):
        rows, total = remote.list_runs(**filters)
        expected, expected_total = local.list_runs(**filters)
        assert ([_public(r) for r in rows], total) == (
            [_public(r) for r in expected],
            expected_total,
        )
    assert _public(remote.get_run(first.id)) == _public(local.get_run(first.id))
    assert remote.run_trace_relations(first.id) == local.run_trace_relations(first.id)
    for read in (remote.get_agent, remote.list_deployments, remote.get_run):
        with pytest.raises(RecordNotFoundError):
            read("unknown")


def test_monitoring_routes_answer_the_same_through_the_http_reader(system):
    paths = [
        "/v1/agent-traces?limit=2",
        "/v1/agent-traces?workflow_execution_id=shared&offset=1",
        f"/v1/agent-traces/{system.runs[0].id}/relations",
    ]
    local = [system.client.get(path).json() for path in paths]
    system.runtime.agent_service_reader = _http_reader(system.client)
    assert [system.client.get(path).json() for path in paths] == local


def test_a_listing_keeps_the_relations_it_returned_for_a_moment(system):
    calls = []
    clock = [0.0]
    reader = _http_reader(system.client, calls, clock=lambda: clock[0])
    (run, *_), _ = reader.list_runs()
    assert calls == ["/v1/run-traces"]
    assert reader.run_trace_relations(run.id) == system.store.run_trace_relations(run.id)
    assert calls == ["/v1/run-traces"]
    clock[0] += agent_service_http.RELATIONS_SECONDS
    reader.run_trace_relations(run.id)
    assert calls[-1] == f"/v1/run-traces/{run.id}"


def test_an_unavailable_agent_service_is_a_503_from_monitoring(system):
    class Down:
        available = True

        def list_runs(self, **filters):
            raise AgentServiceUnavailableError("down")

    system.runtime.agent_service_reader = Down()
    assert system.client.get("/v1/agent-traces").status_code == 503
