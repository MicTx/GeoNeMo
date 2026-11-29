# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent identities, parent spans, durable associations, and outage-safe history."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from geonemo.client.agent_runs import AgentTraceContext, AgentTraceRelation, request_uuid
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.reference.orchestration.agent_service.service_reader import (
    attach as attach_service_reader,
)
from geonemo.reference.orchestration.agent_service.store import AgentConflictError
from geonemo.reference.orchestration.agent_service.trace_export import AgentTraceExporter
from test_agent_hosting import _healthy_store


def context(
    run_id="3bde1876-8d53-4fee-beea-3091d2d313c9", conversation_id="conversation-1", **values
):
    return AgentTraceContext(
        environment="development",
        phoenix_project="dev-agents",
        project_id="project-1",
        agent_id="agent-1",
        release_id="release-1",
        deployment_id="deployment-1",
        conversation_id=conversation_id,
        run_id=run_id,
        **values,
    )


@pytest.mark.parametrize("identifier", ["0" * 32, "abcdef12-1234-4321-0000-000000000000", "legacy"])
def test_invalid_uuid_components_have_stable_valid_native_ids(identifier):
    first = request_uuid(identifier)
    assert first == request_uuid(identifier)
    assert first.int and first.int & ((1 << 64) - 1)


def test_parentless_root_has_real_request_ids_and_conversation_identity():
    memory = InMemorySpanExporter()
    exporter = AgentTraceExporter("unused", "dev-agents", exporter=memory)
    identity = context()
    try:
        with exporter.turn(identity, predecessors=["6aef0125-fd3e-47bc-89df-60eb7471c5cb"]):
            pass
        exporter.provider.force_flush()
        (root,) = memory.get_finished_spans()
        assert root.parent is None
        assert root.name == "geonemo.agent.turn"
        assert f"{root.context.trace_id:032x}" == request_uuid(identity.run_id).hex
        assert f"{root.context.span_id:016x}" == request_uuid(identity.run_id).hex[-16:]
        assert root.attributes["session.id"] == identity.session_id
        assert json.loads(root.attributes["metadata"])["geonemo"]["agent_id"] == identity.agent_id
        assert (
            root.links[0].context.trace_id
            == request_uuid("6aef0125-fd3e-47bc-89df-60eb7471c5cb").int
        )
        assert "input.value" not in root.attributes
    finally:
        exporter.close()


def test_concurrent_failures_and_cancellation_do_not_leak_context_or_capture_errors():
    memory = InMemorySpanExporter()
    exporter = AgentTraceExporter("unused", "dev-agents", exporter=memory)
    identities = [
        context(run_id=str(request_uuid(f"run-{i}")), conversation_id=f"conversation-{i}")
        for i in range(8)
    ]

    def execute(identity):
        try:
            with exporter.turn(identity):
                raise RuntimeError("private credential and prompt")
        except RuntimeError:
            pass

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(execute, identities))
        exporter.provider.force_flush()
        spans = memory.get_finished_spans()
        assert {span.context.trace_id for span in spans} == {
            request_uuid(c.run_id).int for c in identities
        }
        assert {span.attributes["session.id"] for span in spans} == {
            c.session_id for c in identities
        }
        assert all(span.status.description == "RuntimeError" and not span.events for span in spans)
    finally:
        exporter.close()


def test_durable_filters_memberships_pagination_and_safe_api_without_phoenix():
    store, agent, release, deployment = _healthy_store()
    store.trace_project = "dev-agents"
    store.deployments[deployment.id].trace_phoenix_project = "dev-agents"
    runs = []
    for i in range(3):
        conversation = store.create_conversation(
            agent_id=agent.id,
            deployment_id=deployment.id,
            project_id=deployment.project_id,
            title=None,
        )
        memberships = [
            AgentTraceRelation(workflow_execution_id="shared"),
            AgentTraceRelation(workflow_execution_id=f"own-{i}"),
        ]
        run = store.create_run(conversation.id, "private prompt", trace_relations=memberships)
        identity = run.trace_context
        store.bind_trace_context(run.id, identity)
        memberships = [
            AgentTraceRelation(workflow_execution_id="shared"),
            AgentTraceRelation(workflow_execution_id=f"own-{i}"),
        ]
        store.add_trace_relations(run.id, memberships)
        store.add_trace_relations(run.id, memberships)
        runs.append(run)
    with pytest.raises(AgentConflictError):
        store.bind_trace_context(run.id, identity.model_copy(update={"conversation_id": "other"}))
    settings = Settings(agents_enabled=True)
    runtime = SimpleNamespace(settings=settings, agent_store=store)
    # The agent part attaches monitoring's reads (service_reader) to a real runtime.
    attach_service_reader(runtime)
    application = create_app(settings=settings, runtime=runtime)
    application.state.runtime = runtime
    with TestClient(application) as client:
        response = client.get(
            "/v1/agent-traces", params={"workflow_execution_id": "shared", "limit": 1, "offset": 1}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 3 and len(body["items"]) == 1
        assert body["items"][0]["trace_available"] is False
        assert "private prompt" not in response.text and "secret_ref" not in response.text
        assert client.get("/v1/agent-traces", params={"release_id": "other"}).json()["total"] == 0
        assert (
            client.get(
                "/v1/agent-traces", params={"conversation_id": runs[0].conversation_id}
            ).json()["total"]
            == 1
        )
        related = client.get(f"/v1/agent-traces/{runs[0].id}/relations?limit=1").json()
        assert related["total"] == 2 and len(related["related_runs"]) == 1
        assert len(related["relations"]) == 2
        assert client.get("/v1/agent-traces/unknown/relations").status_code == 404
        assert client.get("/v1/agent-traces?limit=501").status_code == 422
        assert client.get("/v1/agent-traces?status=unknown").status_code == 422


def test_explicit_predecessors_are_related_bidirectionally_without_invented_membership():
    store, agent, _, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id, deployment_id=deployment.id, project_id=deployment.project_id, title=None
    )
    source = store.create_run(conversation.id, "source")
    store.fail_run(source.id, "fixture source finalized")
    target = store.create_run(
        conversation.id,
        "target",
        trace_relations=[AgentTraceRelation(predecessor_run_id=source.id)],
    )
    store.fail_run(target.id, "fixture target finalized")
    unrelated = store.create_run(
        conversation.id, "other", trace_relations=[AgentTraceRelation(predecessor_run_id="unknown")]
    )
    assert store.list_runs(related_to_run_id=source.id)[0][0].id == target.id
    assert store.list_runs(related_to_run_id=target.id)[0][0].id == source.id
    assert unrelated.id not in {r.id for r in store.list_runs(related_to_run_id=source.id)[0]}


def test_cancellation_finishes_root_and_exporter_failures_do_not_replace_outcome(monkeypatch):
    import asyncio

    memory = InMemorySpanExporter()
    exporter = AgentTraceExporter("unused", "dev-agents", exporter=memory)
    try:
        with pytest.raises(asyncio.CancelledError):
            with exporter.turn(context()):
                raise asyncio.CancelledError("private prompt")
        exporter.provider.force_flush()
        root = memory.get_finished_spans()[0]
        assert root.attributes["geonemo.outcome"] == "cancelled"
        assert root.end_time and not root.events

        class FailedSpan:
            def set_attribute(self, *args):
                raise ConnectionError("outage")

            def end(self):
                raise ConnectionError("outage")

        monkeypatch.setattr(exporter.tracer, "start_span", lambda *a, **kw: FailedSpan())
        with exporter.turn(context()):
            result = "succeeded despite exporter outage"
        assert result.startswith("succeeded")
        with pytest.raises(RuntimeError, match="original failure"):
            with exporter.turn(context()):
                raise RuntimeError("original failure")
    finally:
        exporter.close()


def test_new_project_settings_do_not_relocate_existing_deployment_conversations():
    store, agent, _, deployment = _healthy_store()
    original = store.trace_project
    store.trace_project = "next-environment-project"
    store.trace_environment = "next-environment"
    conversation = store.create_conversation(
        agent_id=agent.id, deployment_id=deployment.id, project_id=deployment.project_id, title=None
    )
    run = store.create_run(conversation.id, "follow-up")
    assert run.trace_context.phoenix_project == original
    assert run.trace_context.environment == deployment.trace_environment


def test_membership_metadata_is_bounded_while_durable_relations_remain_complete():
    store, agent, _, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id, deployment_id=deployment.id, project_id=deployment.project_id, title=None
    )
    memberships = [
        AgentTraceRelation(workflow_execution_id=f"membership-{i:03}") for i in range(140)
    ]
    run = store.create_run(conversation.id, "fixture", trace_relations=memberships)
    assert run.trace_context.workflow_execution_count == 140
    assert len(run.trace_context.workflow_execution_ids) == 128
    assert len(store.run_trace_relations(run.id)) == 140
    assert run.trace_context.invocation_context()["workflow_execution_ids"] == list(
        run.trace_context.workflow_execution_ids
    )


@pytest.mark.parametrize("root_state", ["created", "start_failed", "setup_failed"])
def test_sdk_only_receipts_and_propagates_a_root_that_was_actually_created(monkeypatch, root_state):
    import httpx

    from geonemo.reference.orchestration.agent_service.platform import SdkNeMoPlatformClient

    store, _, _, deployment = _healthy_store()
    deployment = deployment.model_copy(
        update={"platform_deployment_id": "private-id", "platform_deployment_name": "private-name"}
    )
    identity = context()
    requests, receipts = [], []

    def handler(request):
        requests.append(request)
        assert json.loads(request.content)["request_id"] == identity.run_id
        return httpx.Response(
            200, text='data: {"choices":[{"delta":{"content":"completed"}}]}\n\ndata: [DONE]\n\n'
        )

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    memory = InMemorySpanExporter()
    exporter = AgentTraceExporter("unused", identity.phoenix_project, exporter=memory)
    if root_state == "setup_failed":

        def unavailable(*args, **kwargs):
            raise ConnectionError("offline fixture")

        monkeypatch.setattr(
            "geonemo.reference.orchestration.agent_service.platform.AgentTraceExporter", unavailable
        )
    else:
        platform._trace_exporters[identity.phoenix_project] = exporter
        if root_state == "start_failed":

            def unavailable(*args, **kwargs):
                raise ConnectionError("offline fixture")

            monkeypatch.setattr(exporter.tracer, "start_span", unavailable)
    try:
        result = platform.invoke(
            deployment,
            [],
            run_id=identity.run_id,
            session_id="existing",
            trace_context=identity,
            on_trace=lambda trace, span: receipts.append((trace, span)),
        )
        assert result.content == "completed"
        exporter.provider.force_flush()
        if root_state == "created":
            (root,) = memory.get_finished_spans()
            expected = (f"{root.context.trace_id:032x}", f"{root.context.span_id:016x}")
            assert receipts == [expected]
            assert requests[0].headers["traceparent"] == (
                f"00-{expected[0]}-{expected[1]}-{int(root.context.trace_flags):02x}"
            )
        else:
            assert not receipts and not memory.get_finished_spans()
            assert "traceparent" not in requests[0].headers
    finally:
        platform.close()
        exporter.close()


@pytest.mark.parametrize("root_created", [False, True])
def test_controller_links_only_root_receipts_confirmed_by_invocation(root_created):
    from geonemo.reference.orchestration.agent_service.controller import AgentController

    store, agent, _, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id, deployment_id=deployment.id, project_id=deployment.project_id, title=None
    )
    predecessors = []

    class InstrumentedPlatform:
        def ensure_session(self, deployment, *, conversation_id):
            return SimpleNamespace(id="private-session", name="private-session")

        def invoke(self, deployment, messages, *, run_id, trace_context, on_trace, **kwargs):
            predecessors.append(kwargs["predecessors"])
            if root_created:
                value = request_uuid(run_id).hex
                on_trace(value, value[-16:])
            return SimpleNamespace(
                content="done",
                session_id="private-session",
                trace_id=request_uuid(run_id).hex,
                trace_url=None,
            )

    controller = AgentController(store, InstrumentedPlatform())
    source = store.create_run(conversation.id, "source")
    with store.owned_run() as owned:
        assert controller._execute_run(owned) == 0
    receipt = store.get_run(source.id)
    assert bool(receipt.trace_root_span_id) == root_created
    target = store.create_run(
        conversation.id,
        "target",
        trace_relations=[AgentTraceRelation(predecessor_run_id=source.id)],
    )
    with store.owned_run() as owned:
        assert owned.id == target.id and controller._execute_run(owned) == 0
    assert predecessors == [
        [],
        [(receipt.trace_id, receipt.trace_root_span_id)] if root_created else [],
    ]
    assert store.run_trace_relations(target.id)[0].predecessor_run_id == source.id
