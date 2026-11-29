# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit's orchestration port and what core does with it (#95, decisions P210-P216).

The orchestration here is a fake of the port; the agent service's own implementation and
its HTTP operations are tested with the agent service part.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from geonemo.client.discovery import ServiceCapability
from geonemo.client.orchestration import (
    DELEGATE_SCOPE,
    FrozenPublication,
    OrchestrationUnavailableError,
    OrderedCapability,
    ReplayedPage,
    WorkloadAdmission,
    WorkloadInstance,
    WorkloadState,
)
from geonemo.client.transport import HttpTransport
from geonemo.core import durable_calls, parts
from geonemo.core.access.context import current_principal
from geonemo.core.access.security import SCOPES, AccessService, Principal
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api import authorization
from geonemo.core.api.workloads import authorize_workload
from geonemo.core.config import Settings
from geonemo.core.conflicts import ConflictError
from geonemo.core.events.models import publication_origin
from geonemo.core.orchestration import current_workload, granted_tools
from geonemo.core.orchestration_http import HttpOrchestration, process_credential_name
from geonemo.core.workload_bindings import OrchestrationWorkloadBindings, workload_agent

INSTANCE = WorkloadInstance(
    id="instance",
    durable=True,
    project_id="coast",
    collections=["north"],
    publication_requested=True,
)


def admission(**changes):
    values = {
        "deployment_id": "deployment",
        "owner_id": "alice",
        "active": True,
        "instance": INSTANCE,
        "lease": "held",
        "activation_id": "activation",
    }
    return WorkloadAdmission(**{**values, **changes})


class Port:
    """The orchestration port in memory: every store keeps the first value it is given."""

    def __init__(self, admitted=...):
        self.admitted = admission() if admitted is ... else admitted
        self.calls, self.publications, self.pages = [], {}, {}
        self.assignments = []

    def admit(self, deployment_id, assignment):
        self.assignments.append(assignment)
        if isinstance(self.admitted, Exception):
            raise self.admitted
        return self.admitted

    def workload(self, deployment_id):
        if isinstance(self.admitted, Exception):
            raise self.admitted
        if self.admitted is None or self.admitted.deployment_id != deployment_id:
            return None
        return WorkloadState(**self.admitted.model_dump(include=set(WorkloadState.model_fields)))

    def record_call(self, deployment_id, call):
        self.calls.append((deployment_id, call))
        return f"{call.kind}:instance:{call.resource_id}"

    def publication(self, deployment_id, key):
        return self.publications.get((deployment_id, key))

    def freeze_publication(self, deployment_id, key, request):
        return self.publications.setdefault(
            (deployment_id, key),
            FrozenPublication(key=key, artifact_id=request.artifact_id, markdown=request.markdown),
        )

    def publication_committed(self, deployment_id, key, receipt):
        frozen = self.publications[(deployment_id, key)]
        if frozen.receipt not in (None, receipt):
            raise ConflictError("publication receipt changed on replay")
        self.publications[(deployment_id, key)] = frozen.model_copy(update={"receipt": receipt})
        return self.publications[(deployment_id, key)]

    def page(self, deployment_id, kind, activation_id, key):
        return self.pages.get((deployment_id, kind, activation_id, key))

    def save_page(self, deployment_id, kind, activation_id, key, page):
        return self.pages.setdefault(
            (deployment_id, kind, activation_id, key), ReplayedPage(page=page)
        )


@pytest.fixture(autouse=True)
def _clean_context():
    tokens = (current_workload.set(None), current_principal.set(None), publication_origin.set(None))
    yield
    current_workload.reset(tokens[0])
    current_principal.reset(tokens[1])
    publication_origin.reset(tokens[2])


def request(path, *, method="GET", headers=None, params=None):
    raw = {"x-geonemo-project-id": "coast", **(headers or {})}
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(k.encode(), v.encode()) for k, v in raw.items()],
            "path_params": params or {},
        }
    )


def workload(tools=("catalog_list_collections",), **grant):
    claims = {"project_id": "coast", "collections": ["north"], "tools": list(tools), **grant}
    return Principal("alice", frozenset(SCOPES), "deployment", claims)


def toolkit(port):
    return SimpleNamespace(orchestration=port, parts=parts.load_parts(()))


# --- Workload checks on the toolkit's routes (P212).


def test_a_workload_request_is_admitted_by_its_orchestration():
    port = Port(admission(origin={"instance_id": "instance", "run_id": "run"}))
    authorize_workload(
        request(
            "/v1/catalog/collections",
            headers={
                "x-geonemo-task-id": "task",
                "x-geonemo-assignment-token": "token",
                "x-geonemo-lease-epoch": "3",
            },
        ),
        toolkit(port),
        workload(),
        {},
    )
    (assignment,) = port.assignments
    assert (assignment.task_id, assignment.assignment_token, assignment.lease_epoch) == (
        "task",
        "token",
        "3",
    )
    assert current_workload.get() == port.admitted
    assert publication_origin.get().run_id == "run"


@pytest.mark.parametrize(
    ("admitted", "status", "detail"),
    [
        (None, 401, "workload credential is inactive"),
        (admission(active=False), 401, "workload credential is inactive"),
        (OrchestrationUnavailableError("down"), 503, "workload admission is unavailable"),
        (admission(lease="refused"), 403, "outside assigned execution lease"),
    ],
)
def test_the_admission_refuses_in_the_agent_services_order(admitted, status, detail):
    with pytest.raises(HTTPException) as refused:
        authorize_workload(
            request("/v1/catalog/collections"), toolkit(Port(admitted)), workload(), {}
        )
    assert (refused.value.status_code, refused.value.detail) == (status, detail)


def test_without_an_orchestration_workload_credentials_are_refused():
    with pytest.raises(HTTPException) as refused:
        authorize_workload(request("/v1/catalog/collections"), toolkit(None), workload(), {})
    assert (refused.value.status_code, refused.value.detail) == (
        403,
        "workload credentials are not accepted",
    )


def test_the_project_is_checked_before_the_lease():
    with pytest.raises(HTTPException) as refused:
        authorize_workload(
            request("/v1/catalog/collections", headers={"x-geonemo-project-id": "other"}),
            toolkit(Port(admission(lease="refused"))),
            workload(),
            {},
        )
    assert refused.value.detail == "outside workload project"


def test_route_tools_collections_and_route_grants():
    runtime = toolkit(Port(admission(route_grants={"ship_analyze": ["media_inspect"]})))
    # A route none of the registrations names needs a tool nobody grants.
    with pytest.raises(HTTPException, match="outside workload authority"):
        authorize_workload(request("/v1/unknown"), runtime, workload(), {})
    with pytest.raises(HTTPException, match="outside workload authority"):
        authorize_workload(request("/v1/media/asset"), runtime, workload(), {})
    # A use case's tool calls the routes of the service tools its route grants name.
    authorize_workload(request("/v1/media/asset"), runtime, workload(["ship_analyze"]), {})
    assert granted_tools(workload(["ship_analyze"])) == {"ship_analyze", "media_inspect"}
    with pytest.raises(HTTPException, match="outside workload collections"):
        authorize_workload(
            request("/v1/media/asset?collection=south"),
            runtime,
            workload(["media_inspect"]),
            {"collection": "south"},
        )


def test_core_checks_the_toolkits_routes_and_the_part_its_own():
    seen = []
    registry = parts.load_parts(())
    registry.add_workload_check(lambda *args: seen.append(args[0].url.path))
    principal = workload()
    access = SimpleNamespace(api_resource="api", authenticate=lambda token, audience: principal)
    runtime = SimpleNamespace(
        settings=SimpleNamespace(auth_enabled=True),
        access=access,
        parts=registry,
        orchestration=Port(),
    )

    def call(path):
        incoming = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(runtime=runtime)),
            url=SimpleNamespace(path=path),
            method="GET",
            headers={"authorization": "Bearer token", "x-geonemo-project-id": "coast"},
            query_params={},
            path_params={},
            state=SimpleNamespace(),
        )
        asyncio.run(authorization._authorize_request(incoming))

    import threading

    admitted_on = []
    admit = runtime.orchestration.admit

    def record_thread(deployment_id, assignment):
        admitted_on.append(threading.current_thread())
        return admit(deployment_id, assignment)

    runtime.orchestration.admit = record_thread
    call("/v1/catalog/collections")
    assert seen == [] and runtime.orchestration.assignments
    # The admission may cross processes, so it never blocks the event loop's thread.
    assert admitted_on and admitted_on[0] is not threading.main_thread()
    call("/v1/agent-instances/instance/execution/tasks/task/context")
    assert seen == ["/v1/agent-instances/instance/execution/tasks/task/context"]


# --- The toolkit's own credential (P211).


def test_only_an_in_process_issuer_grants_the_delegate_scope():
    access = AccessService(Settings(_env_file=None), MemoryAccessStore())
    issued = access.issue_service_token("toolkit.host", lifetime=3600, delegate=True)
    assert issued["scopes"] == ["services:read", DELEGATE_SCOPE]
    principal = access.authenticate(issued["token"], access.api_resource)
    assert principal.read_only and DELEGATE_SCOPE in principal.scopes
    assert access.issue_service_token("operator", lifetime=3600)["scopes"] == ["services:read"]
    with pytest.raises(HTTPException):
        access.issue("alice", ["services:read", DELEGATE_SCOPE], access.api_resource)
    assert process_credential_name("host/1") == "toolkit.host-1"


@pytest.mark.parametrize(
    ("path", "delegate", "allowed"),
    [
        ("/v1/orchestration/workloads/d/calls", True, True),
        ("/v1/orchestration/workloads/d/calls", False, False),
        ("/v1/gkb/artifacts", True, False),
    ],
)
def test_a_service_credential_changes_only_what_its_delegate_scope_is_for(path, delegate, allowed):
    scopes = {"services:read", *([DELEGATE_SCOPE] if delegate else [])}
    principal = Principal("service:toolkit.host", frozenset(scopes), read_only=True)
    registry = parts.load_parts(())
    registry.add_route_scope(("/v1/orchestration",), DELEGATE_SCOPE)
    runtime = SimpleNamespace(
        settings=SimpleNamespace(auth_enabled=True),
        access=SimpleNamespace(api_resource="api", authenticate=lambda *_: principal),
        parts=registry,
    )
    incoming = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(runtime=runtime)),
        url=SimpleNamespace(path=path),
        method="POST",
        headers={"authorization": "Bearer token"},
        state=SimpleNamespace(),
        body=lambda: asyncio.sleep(0, b""),
    )
    if allowed:
        asyncio.run(authorization._authorize_request(incoming))
    else:
        with pytest.raises(HTTPException) as refused:
            asyncio.run(authorization._authorize_request(incoming))
        assert refused.value.detail == "service credentials are read-only"


def _transports(responses):
    issued, made = [], []

    def factory(url, token):
        issued.append(token)

        def handler(request):
            made.append((token, request.method, request.url.path))
            return responses.pop(0)

        return HttpTransport(
            url, token=token, client=httpx.Client(transport=httpx.MockTransport(handler))
        )

    return issued, made, factory


def test_the_http_port_issues_its_credential_and_renews_it_when_refused():
    access = AccessService(Settings(_env_file=None), MemoryAccessStore())
    issued, made, factory = _transports(
        [
            httpx.Response(401),
            httpx.Response(200, json={"identifier": "detection:instance:run"}),
            httpx.Response(404),
        ]
    )
    port = HttpOrchestration(
        "http://agent-service-api:8000",
        access=lambda: access,
        name="toolkit.test",
        transport_factory=factory,
    )
    from geonemo.client.orchestration import RecordCallRequest

    call = RecordCallRequest(kind="detection", resource_id="run")
    assert port.record_call("deployment", call) == "detection:instance:run"
    assert len(set(issued)) == 2  # refused once, renewed once
    assert made[0][1:] == ("POST", "/v1/orchestration/workloads/deployment/calls")
    assert port.workload("unknown") is None
    assert access.store.get("service_credential", "toolkit.test")


def test_the_http_port_reports_an_absent_or_failing_agent_service():
    access = AccessService(Settings(_env_file=None), MemoryAccessStore())
    _, _, factory = _transports([httpx.Response(503), httpx.Response(409, json={"detail": "x"})])
    port = HttpOrchestration("http://a", access=lambda: access, transport_factory=factory)
    with pytest.raises(OrchestrationUnavailableError):
        port.workload("deployment")
    with pytest.raises(ConflictError, match="x"):
        port.publication_committed("deployment", "0" * 64, {"artifact_id": "a"})
    with pytest.raises(OrchestrationUnavailableError):
        HttpOrchestration("http://a", access=lambda: None).workload("deployment")


def test_discovery_marks_the_capabilities_last_read_unavailable():
    access = AccessService(Settings(_env_file=None), MemoryAccessStore())
    item = OrderedCapability(order=110, capability=ServiceCapability(name="agent_service"))
    clock = [0.0]
    _, _, factory = _transports(
        [httpx.Response(200, json={"items": [item.model_dump(mode="json")]}), httpx.Response(503)]
    )
    port = HttpOrchestration(
        "http://a", access=lambda: access, transport_factory=factory, clock=lambda: clock[0]
    )
    assert port.capabilities()[0].capability.available
    clock[0] = 31.0
    (unavailable,) = port.capabilities()
    assert unavailable.capability.name == "agent_service" and not unavailable.capability.available


# --- Durable calls (P213).


def _durable(port, principal=None):
    current_principal.set(principal or workload())
    current_workload.set(port.admitted)
    return SimpleNamespace(
        orchestration=port,
        parts=parts.load_parts(()),
        validate_artifact=lambda markdown: None,
        artifact_parser=lambda markdown: SimpleNamespace(
            artifact_id="artifact", markdown=markdown, metadata={"project_id": "coast"}
        ),
    )


def artifact(markdown="first"):
    return SimpleNamespace(
        artifact_id="artifact", markdown=markdown, metadata={"project_id": "coast"}
    )


def test_a_durable_tasks_publication_is_frozen_once():
    port = Port()
    runtime = _durable(port)
    frozen, identity = durable_calls.freeze_publication(runtime, artifact(), "key")
    assert frozen.markdown == "first" and identity[0] == "deployment"
    # A retry, or a racing first attempt, commits the bytes stored first.
    again, same = durable_calls.freeze_publication(runtime, artifact("second"), "key")
    assert again.markdown == "first" and same == identity
    durable_calls.publication_committed(
        runtime, identity, SimpleNamespace(to_dict=lambda: {"r": 1})
    )
    with pytest.raises(ConflictError, match="receipt"):
        durable_calls.publication_committed(
            runtime, identity, SimpleNamespace(to_dict=lambda: {"r": 2})
        )
    changed = SimpleNamespace(artifact_id="other", markdown="x", metadata={"project_id": "coast"})
    with pytest.raises(ConflictError, match="identity changed"):
        durable_calls.freeze_publication(runtime, changed, "key")
    outside = SimpleNamespace(artifact_id="a", markdown="x", metadata={"project_id": "other"})
    with pytest.raises(ConflictError, match="outside instance authority"):
        durable_calls.freeze_publication(runtime, outside, "another")


def test_the_parts_check_a_first_publication_before_it_is_frozen():
    port = Port()
    runtime = _durable(port)
    seen = []

    def check(runtime, workload, published):
        seen.append(workload.instance.id)
        return artifact("checked")

    runtime.parts.add_publication_check(check)
    frozen, _ = durable_calls.freeze_publication(runtime, artifact(), "key")
    assert frozen.markdown == "checked" and seen == ["instance"]
    durable_calls.freeze_publication(runtime, artifact(), "key")
    assert seen == ["instance"]  # a retry reuses the frozen bytes unchecked


def test_an_extension_that_needs_a_missing_check_is_refused():
    # The orchestration names the extensions whose evidence a part must check; without a
    # part that claims one, a durable task's publication carrying it is refused (P213).
    port = Port(admission(evidence_extensions=["example.finding/"]))
    runtime = _durable(port)
    finding = SimpleNamespace(
        artifact_id="artifact",
        markdown="finding",
        metadata={"project_id": "coast", "extensions": {"example.finding/v2": {}}},
    )
    with pytest.raises(ConflictError, match="example.finding/v2 publication needs the part"):
        durable_calls.freeze_publication(runtime, finding, "key")
    assert port.publications == {}
    # Other extensions need no check.
    note = SimpleNamespace(
        artifact_id="artifact",
        markdown="note",
        metadata={"project_id": "coast", "extensions": {"example.note/v1": {}}},
    )
    assert durable_calls.freeze_publication(runtime, note, "note")[1] is not None
    runtime.parts.add_publication_check(
        lambda runtime, workload, artifact: artifact, extensions=("example.finding/",)
    )
    assert durable_calls.freeze_publication(runtime, finding, "key")[0].markdown == "finding"


def test_calls_and_pages_of_a_durable_task():
    port = Port()
    runtime = _durable(port)
    assert durable_calls.record_call(runtime, workload(), "detection", "run") == (
        "detection:instance:run"
    )
    identity = durable_calls.page_identity(runtime, "catalog-page", "task", {"limit": 1})
    assert identity[:3] == ("deployment", "catalog-page", "activation")
    assert durable_calls.replay_page(runtime, identity, lambda: {"items": [1]}) == {"items": [1]}
    assert durable_calls.replay_page(runtime, identity, lambda: {"items": [2]}) == {"items": [1]}


def test_other_callers_run_their_calls_directly():
    port = Port(admission(instance=INSTANCE.model_copy(update={"durable": False})))
    runtime = _durable(port)
    assert durable_calls.record_call(runtime, workload(), "detection", "run") is None
    assert durable_calls.page_identity(runtime, "catalog-page", "task", {}) is None
    assert durable_calls.freeze_publication(runtime, artifact(), "key")[1] is None
    user = Principal("alice", frozenset(SCOPES))
    assert durable_calls.record_call(_durable(Port(), user), user, "detection", "run") is None
    assert port.calls == []


def test_an_unavailable_orchestration_fails_a_durable_call_with_503():
    class Down(Port):
        def record_call(self, deployment_id, call):
            raise OrchestrationUnavailableError("down")

    with pytest.raises(HTTPException) as refused:
        durable_calls.record_call(_durable(Down()), workload(), "detection", "run")
    assert refused.value.status_code == 503


# --- Workload origin and embedding bindings (P139, P214).


def test_workload_bindings_and_origin_come_from_the_orchestration():
    binding = {"owner_id": "alice", "connection_id": "c"}
    port = Port(admission(embedding_binding=binding))
    runtime = SimpleNamespace(orchestration=port)
    bindings = OrchestrationWorkloadBindings(runtime)
    assert bindings.embedding_binding(workload()) == ("active", binding)
    bob = Principal("bob", frozenset(SCOPES), "deployment", {})
    assert bindings.embedding_binding(bob) == ("inactive", None)
    gone = Principal("alice", frozenset(SCOPES), "gone", {})
    assert bindings.embedding_binding(gone) == ("unavailable", None)
    port.admitted = admission(active=False)
    assert bindings.embedding_binding(workload()) == ("inactive", None)
    port.admitted = OrchestrationUnavailableError("down")
    assert bindings.embedding_binding(workload()) == ("unavailable", None)
    assert workload_agent(runtime, "deployment") == {}
    assert OrchestrationWorkloadBindings(SimpleNamespace()).embedding_binding(workload()) == (
        "unavailable",
        None,
    )
    port.admitted = admission()
    assert workload_agent(runtime, "deployment") == {"agent_id": "instance"}
    # An inactive deployment runs no agent.
    port.admitted = admission(active=False)
    assert workload_agent(runtime, "deployment") == {}
    # In a request, the admission names the agent without asking again.
    current_workload.set(admission())
    assert workload_agent(SimpleNamespace(), "deployment") == {"agent_id": "instance"}


# --- The access records' own login (P217).


def test_the_access_login_is_granted_only_the_access_records(monkeypatch):
    from pydantic import SecretStr

    from geonemo.core import core_schema

    agents = "postgresql://geonemo_agents_runtime:a@postgres:5432/geonemo_agents"
    access = "postgresql://geonemo_access_runtime:b@postgres:5432/geonemo_agents"
    settings = Settings(
        _env_file=None,
        agents_database_url=SecretStr(agents),
        access_database_url=SecretStr(access),
    )
    assert settings.resolve_access_database_url() == access
    assert core_schema.access_login(settings) == "geonemo_access_runtime"
    same = settings.model_copy(update={"access_database_url": SecretStr(agents)})
    assert core_schema.access_login(same) is None
    unset = settings.model_copy(update={"access_database_url": None})
    assert core_schema.access_login(unset) is None
    assert unset.resolve_access_database_url() == agents

    executed, roles = [], [("geonemo_access_runtime",)]

    class Connection:
        info = SimpleNamespace(dbname="geonemo_agents")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, statement, params=None):
            if params is not None:
                return SimpleNamespace(fetchone=lambda: roles[0] if roles else None)
            executed.append(statement.as_string(None))
            return None

    monkeypatch.setattr(core_schema, "_connect", lambda url: Connection())
    assert core_schema.grant_access_login(settings)
    assert executed == [
        'GRANT CONNECT ON DATABASE "geonemo_agents" TO "geonemo_access_runtime"',
        'GRANT USAGE ON SCHEMA "geonemo_agents" TO "geonemo_access_runtime"',
        "GRANT SELECT, INSERT, UPDATE, DELETE ON "
        '"geonemo_agents".access_records TO "geonemo_access_runtime"',
    ]
    assert not core_schema.grant_access_login(unset)
    roles.clear()
    with pytest.raises(ConnectionError, match="geonemo_access_runtime does not exist"):
        core_schema.grant_access_login(settings)


# --- Which processes load the agent service part (P210).


@pytest.mark.parametrize("environment", ["production", "development", "disposable"])
def test_only_the_agent_services_api_process_loads_its_part(environment):
    from pathlib import Path

    listed = Path(__file__).resolve().parents[2] / "deploy" / environment / "parts.yaml"
    module = "geonemo.reference.orchestration.agent_service.part"
    environ = {parts.PARTS_FILE_ENV: str(listed)}

    def loads(role):
        return module in parts.part_names(environ, role=role)[0]

    assert not loads("toolkit") and not loads("monitoring")
    assert loads("agent-service")
    # Controllers, workers and administration commands load every listed part (P135).
    assert loads(None) and loads("all")
