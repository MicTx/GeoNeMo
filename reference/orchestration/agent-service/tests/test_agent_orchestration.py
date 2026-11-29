# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service answers the toolkit's orchestration port, in process and over HTTP (#95).

Each test calls the port through core's HTTP implementation, which reaches this service's
``/v1/orchestration/`` operations in its own API app (the agent-service role), so the
client, the routes and the store-backed implementation are checked together.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from starlette.testclient import TestClient

from geonemo.client.orchestration import (
    ConnectionResolutionRequest,
    FreezePublicationRequest,
    RecordCallRequest,
    WorkloadAssignment,
)
from geonemo.client.transport import HttpTransport
from geonemo.core.access.security import SCOPES, AccessService
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.conflicts import ConflictError
from geonemo.core.orchestration_http import HttpOrchestration
from geonemo.reference.orchestration.agent_service.orchestration import StoreOrchestration
from test_agent_execution import assigned
from test_agent_execution import system as execution_fixture
from test_agent_instances import runtime  # noqa: F401 - the fixture execution_fixture uses
from test_agent_private_access import system as private_fixture

system, private = execution_fixture, private_fixture
KEY = "a" * 64


def serve(served, monkeypatch):
    """This service's API app for the runtime ``served``, and core's HTTP port to it."""
    monkeypatch.setattr("geonemo.core.api.app.configure_tracing", lambda **kwargs: None)
    served.settings = served.settings.model_copy(update={"auth_enabled": True})
    if getattr(served, "access", None) is None:
        served.access = AccessService(served.settings, MemoryAccessStore())
    served.orchestration = StoreOrchestration(served)
    app = create_app(settings=served.settings, runtime=served, role="agent-service")
    app.state.runtime = served
    client = TestClient(app)

    def forward(request: httpx.Request) -> httpx.Response:
        # The test client speaks its own HTTP library; hand it each request as plain values.
        answer = client.request(
            request.method,
            str(request.url),
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(answer.status_code, headers=answer.headers, content=answer.content)

    port = HttpOrchestration(
        "http://testserver",
        access=lambda: served.access,
        name="toolkit.test",
        transport_factory=lambda url, token: HttpTransport(
            url, token=token, client=httpx.Client(transport=httpx.MockTransport(forward))
        ),
    )
    return port, client


def lease(task, token=None):
    return WorkloadAssignment(
        task_id=task.id,
        assignment_token=token or task.assignment_token,
        lease_epoch=str(task.lease_epoch),
    )


def test_a_durable_tasks_request_is_admitted_with_its_lease_and_origin(system, monkeypatch):
    port, _ = serve(system.runtime, monkeypatch)
    task, deployment = assigned(system), system.instance.deployment_id
    admitted = port.admit(deployment, lease(task))
    assert admitted.active and admitted.lease == "held"
    assert admitted.activation_id == task.activation_id
    assert admitted.instance.id == system.instance.id and admitted.instance.durable
    assert admitted.origin.instance_id == system.instance.id
    assert port.admit(deployment, lease(task, token="x" * 32)).lease == "refused"
    assert port.admit(deployment, WorkloadAssignment()).lease == "refused"
    assert port.admit("unknown", lease(task)) is None
    state = port.workload(deployment)
    assert state.active and state.instance.id == system.instance.id
    # The in-process port answers the same.
    assert system.runtime.orchestration.admit(deployment, lease(task)) == admitted
    # The use cases' extensions whose durable publications need a check (P213).
    from geonemo.reference.orchestration.agent_service.tool_requirements import (
        AGENT_SERVICE,
        ToolRequirements,
    )

    system.runtime.agent_tool_requirements = ToolRequirements(
        tools=AGENT_SERVICE.tools,
        collection_tools=AGENT_SERVICE.collection_tools,
        evidence_extensions=frozenset({"example.finding/"}),
    )
    assert port.admit(deployment, lease(task)).evidence_extensions == ["example.finding/"]


def test_durable_calls_keep_their_rows_and_the_first_value_stored(system, monkeypatch):
    port, _ = serve(system.runtime, monkeypatch)
    deployment, instance = system.instance.deployment_id, system.instance.id
    call = RecordCallRequest(kind="detection", resource_id="run")
    assert port.record_call(deployment, call) == f"detection:{instance}:run"
    assert port.publication(deployment, KEY) is None
    first = FreezePublicationRequest(artifact_id="artifact", markdown="first")
    second = FreezePublicationRequest(artifact_id="artifact", markdown="second")
    assert port.freeze_publication(deployment, KEY, first).markdown == "first"
    assert port.freeze_publication(deployment, KEY, second).markdown == "first"
    assert port.publication_committed(deployment, KEY, {"r": 1}).receipt == {"r": 1}
    with pytest.raises(ConflictError, match="receipt changed"):
        port.publication_committed(deployment, KEY, {"r": 2})
    assert port.page(deployment, "catalog-page", "activation", KEY) is None
    assert port.save_page(deployment, "catalog-page", "activation", KEY, {"n": 1}).page == {"n": 1}
    assert port.save_page(deployment, "catalog-page", "activation", KEY, {"n": 2}).page == {"n": 1}
    # A user turn's activation holds its idempotency key, which may hold any characters.
    turn = "user:retry/1 ?#%"
    assert port.page(deployment, "catalog-page", turn, KEY) is None
    assert port.save_page(deployment, "catalog-page", turn, KEY, {"n": 3}).page == {"n": 3}
    assert port.page(deployment, "catalog-page", turn, KEY).page == {"n": 3}
    # The rows the toolkit's durable calls wrote before the split, so tasks continue.
    with system.events.transaction() as tx:
        frozen = tx.operation(f"publication:{instance}:{KEY}")
        page = tx.operation(f"catalog-page:{instance}:activation:{KEY}")
    assert frozen == {
        "instance_id": instance,
        "kind": "publication",
        "resource_id": "artifact",
        "artifact_id": "artifact",
        "markdown": "first",
        "receipt": {"r": 1},
    }
    assert page["page"] == {"n": 1} and page["instance_id"] == instance


def test_a_deployment_without_a_durable_instance_records_nothing(system, monkeypatch):
    port, _ = serve(system.runtime, monkeypatch)
    system.runtime.agent_execution = None
    deployment = system.instance.deployment_id
    assert port.record_call(deployment, RecordCallRequest(kind="x", resource_id="y")) is None
    assert port.publication(deployment, KEY) is None
    with pytest.raises(ConflictError, match="no durable agent instance"):
        port.freeze_publication(
            deployment, KEY, FreezePublicationRequest(artifact_id="a", markdown="m")
        )


def test_only_the_toolkits_own_credential_reaches_the_operations(system, monkeypatch):
    port, client = serve(system.runtime, monkeypatch)
    access = system.runtime.access
    path = f"/v1/orchestration/workloads/{system.instance.deployment_id}"

    def call(token, method="GET", suffix=""):
        return client.request(
            method,
            path + suffix,
            headers={"Authorization": "Bearer " + token},
            json={"kind": "x", "resource_id": "y"} if method == "POST" else None,
        )

    user, _ = access.issue("alice", SCOPES, access.api_resource)
    operator = access.issue_service_token("operator", lifetime=3600)["token"]
    workload, _ = access.issue(
        "alice",
        ["services:read"],
        access.api_resource,
        deployment_id=system.instance.deployment_id,
        grant={"project_id": "default", "tools": []},
    )
    toolkit = access.issue_service_token("toolkit.test", lifetime=3600, delegate=True)["token"]
    assert call(user).status_code == 403
    assert call(operator).status_code == 403
    assert call(operator, "POST", "/calls").status_code == 403
    assert call(workload).status_code in {401, 403}
    assert call(toolkit).status_code == 200
    assert call(toolkit, "POST", "/calls").status_code == 200
    # The published API documents leave the toolkit's operations out (P210).
    assert not [p for p in client.app.openapi()["paths"] if p.startswith("/v1/orchestration")]


def test_capabilities_are_the_parts_discovery_markers(system, monkeypatch):
    port, _ = serve(system.runtime, monkeypatch)
    names = [(item.order, item.capability.name) for item in port.capabilities()]
    assert names == [(110, "agent_service"), (120, "inference_connections")]


def test_a_users_connection_is_resolved_for_the_toolkit(private, monkeypatch):
    port, _ = serve(private.runtime, monkeypatch)
    private.runtime.agent_store = SimpleNamespace()
    created = private.inference.create(private.alice, "build", "Mine", "secret-one")

    def resolve(owner="alice", **request):
        return port.resolve_connection(
            created["id"], ConnectionResolutionRequest(owner_id=owner, **request)
        )

    resolved = resolve()
    assert resolved.credential is None and "secret_ref" not in resolved.connection
    assert resolved.gateway["id"] == "build"
    assert resolved.binding["connection_revision"] == 1
    assert resolve(binding=resolved.binding, credential=True).credential == "secret-one"
    private.inference.rotate(private.alice, created["id"], "secret-two")
    with pytest.raises(HTTPException) as renewed:
        resolve(binding=resolved.binding, credential=True)
    assert renewed.value.status_code == 409
    assert resolve(credential=True).credential == "secret-two"
    with pytest.raises(HTTPException) as hidden:
        resolve(owner="bob")
    assert hidden.value.status_code == 404
