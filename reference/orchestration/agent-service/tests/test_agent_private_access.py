# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authorization of users' own provider connections, private gateways and agent workloads.

Moved from core/tests/test_private_access.py: the connections, workloads and launches
belong to the agent service.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from starlette.testclient import TestClient

from geonemo.core.access.security import COOKIE, SCOPES, AccessService, Principal
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.knowledge.inference_gateways import (
    Gateway,
    InferenceGateways,
    OpenAICompatibleAdapter,
)
from geonemo.reference.orchestration.agent_service import admission
from geonemo.reference.orchestration.agent_service.connections import InferenceService
from geonemo.reference.orchestration.agent_service.orchestration import StoreOrchestration
from geonemo.reference.orchestration.agent_service.tool_requirements import (
    AGENT_SERVICE,
    ToolRequirements,
)

# A use case with a vision tool, which sends images to the model itself. The maritime use
# case's ship_analyze is one; its tests check that file.
VISION = ToolRequirements(
    tools=AGENT_SERVICE.tools | {"picture_describe"},
    collection_tools=AGENT_SERVICE.collection_tools,
    vision_tools=frozenset({"picture_describe"}),
)


class Secrets:
    def __init__(self):
        self.values = {}

    def put(self, name, value):
        # Reviewed PlatformSecretCreateRequest constraint from Platform 0.5.0.
        # Use the real boundary so UUID-sized launches cannot pass with invalid names.
        assert len(name) <= 63 and re.fullmatch(r"[a-z](?!.*--)[a-z0-9\-@.+_]{1,62}(?<!-)", name)
        self.values["default/" + name] = value
        return "default/" + name

    def get(self, reference):
        return self.values[reference]


@pytest.fixture
def system(monkeypatch):
    monkeypatch.setattr("geonemo.core.api.app.configure_tracing", lambda **kwargs: None)
    settings = Settings(
        _env_file=None, auth_enabled=True, mcp_delegation_key="internal-fixture-key"
    )
    store = MemoryAccessStore()
    access = AccessService(settings, store)
    secret_store = Secrets()
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "CaseSensitive/model"}]})

    adapter = OpenAICompatibleAdapter(httpx.Client(transport=httpx.MockTransport(handler)))
    registry = [
        Gateway(id=name, name=name, base_url=f"https://{name}.test/v1")
        for name in ["build", "inference", "third-gateway"]
    ]
    inference = InferenceService.attach(
        InferenceGateways(access, registry, {"openai-compatible": adapter}), secret_store
    )
    runtime = SimpleNamespace(settings=settings, access=access, inference=inference)
    # The toolkit's routes ask this service to admit workloads, in process (decision P212).
    runtime.orchestration = StoreOrchestration(runtime)
    app = create_app(settings=settings, runtime=runtime)
    app.state.runtime = runtime
    return SimpleNamespace(
        settings=settings,
        store=store,
        access=access,
        secrets=secret_store,
        inference=inference,
        requests=requests,
        runtime=runtime,
        app=app,
        alice=Principal("alice", frozenset(SCOPES)),
        bob=Principal("bob", frozenset(SCOPES)),
    )


def _workload(request, runtime, principal, body):
    """Check a workload request as its API process does (decision P212).

    Core checks the toolkit's routes, with this service's admission in process; this
    service checks its own.
    """
    from geonemo.core.api.routing import service_for
    from geonemo.core.api.workloads import authorize_workload
    from geonemo.core.events.models import publication_origin
    from geonemo.core.orchestration import current_workload
    from geonemo.reference.orchestration.agent_service.authorization import (
        _workload as own_routes,
    )

    if service_for(request.url.path) != "toolkit":
        return own_routes(request, runtime, principal, body)
    runtime.orchestration = StoreOrchestration(runtime)
    # A request has its own context; here the check's request-scoped values are undone.
    tokens = current_workload.set(None), publication_origin.set(None)
    try:
        return authorize_workload(request, runtime, principal, body)
    finally:
        current_workload.reset(tokens[0])
        publication_origin.reset(tokens[1])


def agents(deployment, instance=None, **more):
    """An agent store with one deployment and the instance it runs, if any."""
    return SimpleNamespace(
        get_deployment=lambda key: deployment,
        instance_for_deployment=lambda key: instance,
        **more,
    )


def bearer(system, user="alice", audience="api", scopes=None):
    token, row = system.access.issue(
        user,
        scopes or SCOPES,
        system.access.api_resource if audience == "api" else system.access.mcp_resource,
    )
    return {"Authorization": "Bearer " + token}, row


def test_model_refresh_bypasses_cache_without_crossing_connection_ownership(system):
    available = ["Exact/first"]

    def handler(request):
        system.requests.append(request)
        return httpx.Response(200, json={"data": [{"id": model} for model in available]})

    system.inference.adapters["openai-compatible"].client = httpx.Client(
        transport=httpx.MockTransport(handler)
    )
    connection = system.inference.create(system.alice, "build", "Alice", "alice-provider-key")
    path = f"/v1/inference-connections/{connection['id']}/models"
    with TestClient(system.app) as client:
        alice, _ = bearer(system)
        bob, _ = bearer(system, "bob")
        assert client.get(path, headers=alice).json()["items"] == [{"id": "Exact/first"}]
        available[:] = ["Exact/current"]
        assert client.get(path, headers=alice).json()["items"] == [{"id": "Exact/first"}]
        assert len(system.requests) == 1
        response = client.get(path, params={"refresh": True}, headers=alice)
        assert response.json()["items"] == [{"id": "Exact/current"}]
        assert len(system.requests) == 2
        assert system.requests[-1].headers["authorization"] == "Bearer alice-provider-key"
        assert "alice-provider-key" not in response.text and "secret_ref" not in response.text
        assert client.get(path, params={"refresh": True}, headers=bob).status_code == 404
        assert len(system.requests) == 2


def test_connections_are_private_and_destinations_are_revision_bound(system):
    with TestClient(system.app) as client:
        headers, _ = bearer(system)
        assert client.get("/v1/inference-gateways").status_code == 401
        for gateway in ["build", "inference", "third-gateway"]:
            response = client.post(
                "/v1/inference-connections",
                headers=headers,
                json={"name": gateway, "gateway_id": gateway, "api_key": "alice-secret"},
            )
            assert response.status_code == 201, response.text
            assert "alice-secret" not in response.text and "secret_ref" not in response.text
        connection = response.json()
        bob_headers, _ = bearer(system, "bob")
        assert client.get("/v1/inference-connections", headers=bob_headers).json()["items"] == []
        assert (
            client.post(
                f"/v1/inference-connections/{connection['id']}/disable", headers=bob_headers
            ).status_code
            == 404
        )
        assert client.get(
            f"/v1/inference-connections/{connection['id']}/models", headers=headers
        ).json()["items"] == [{"id": "CaseSensitive/model"}]
        assert system.requests[-1].headers["authorization"] == "Bearer alice-secret"
        old_binding = system.inference.binding(
            system.alice, connection["id"], "CaseSensitive/model"
        )
        client.post(
            f"/v1/inference-connections/{connection['id']}/rotate",
            headers=headers,
            json={"api_key": "new-secret"},
        )
        assert system.secrets.get(old_binding["secret_ref"]) == "alice-secret"
        assert (
            system.inference.binding(system.alice, connection["id"], "CaseSensitive/model")[
                "connection_revision"
            ]
            == 2
        )
        system.inference.gateways["third-gateway"].base_url = "https://replacement.test/v1"
        before = len(system.requests)
        assert (
            client.get(
                f"/v1/inference-connections/{connection['id']}/models", headers=headers
            ).status_code
            == 409
        )
        assert len(system.requests) == before


def test_user_gateways_are_private_and_credentials_follow_selected_destination(system):
    with TestClient(system.app) as client:
        alice, _ = bearer(system)
        bob, _ = bearer(system, "bob")
        response = client.post(
            "/v1/inference-connections",
            headers=alice,
            json={
                "name": "My embedder",
                "custom_gateway": {
                    "name": "My private gateway",
                    "base_url": "https://private-provider.test/v1",
                },
                "api_key": "alice-private-provider-key",
            },
        )
        assert response.status_code == 201, response.text
        connection = response.json()
        assert connection["custom_gateway"] is True
        assert connection["gateway_url"] == "https://private-provider.test/v1"
        assert "alice-private-provider-key" not in response.text
        gateway_id = connection["gateway_id"]
        own_gateways = client.get("/v1/inference-gateways", headers=alice).json()["items"]
        private = next(g for g in own_gateways if g["id"] == gateway_id)
        assert private["custom"] and private["base_url"] == connection["gateway_url"]
        assert gateway_id not in {
            g["id"] for g in client.get("/v1/inference-gateways", headers=bob).json()["items"]
        }
        path = f"/v1/inference-connections/{connection['id']}/models"
        assert client.get(path, headers=bob).status_code == 404
        assert not system.requests
        assert client.get(path, headers=alice).status_code == 200
        assert str(system.requests[-1].url) == "https://private-provider.test/v1/models"
        assert system.requests[-1].headers["authorization"] == "Bearer alice-private-provider-key"
        assert (
            client.post(
                "/v1/inference-connections",
                headers=bob,
                json={"name": "Stolen", "gateway_id": gateway_id, "api_key": "bob-key"},
            ).status_code
            == 404
        )
        # A second owned connection can reuse the private destination, but not its key.
        second = client.post(
            "/v1/inference-connections",
            headers=alice,
            json={"name": "Second", "gateway_id": gateway_id, "api_key": "alice-second-key"},
        ).json()
        assert (
            client.get(
                f"/v1/inference-connections/{second['id']}/models", headers=alice
            ).status_code
            == 200
        )
        assert system.requests[-1].headers["authorization"] == "Bearer alice-second-key"
        assert "alice-private-provider-key" not in json.dumps(system.store.list("private_gateway"))


@pytest.mark.parametrize(
    "destination",
    [
        "ftp://provider.test/v1",
        "https://user:secret@provider.test/v1",
        "https://provider.test/v1?api_key=secret",
        "https://provider.test/v1#secret",
        "https://provider.test:99999/v1",
        "https://provider.test/\\other",
        "https://provider.test/\nother",
    ],
)
def test_private_gateway_rejects_credential_urls_without_exposing_inputs(system, destination):
    with TestClient(system.app) as client:
        alice, _ = bearer(system)
        response = client.post(
            "/v1/inference-connections",
            headers=alice,
            json={
                "name": "Bad",
                "custom_gateway": {"name": "Bad", "base_url": destination},
                "api_key": "secret-provider-value",
            },
        )
        assert response.status_code == 422, response.text
        assert "secret-provider-value" not in response.text
        assert destination not in response.text
        assert not system.requests and not system.secrets.values


def test_embedding_connection_binding_rechecks_rotation_revocation_and_ownership(system):
    created = system.inference.create(system.alice, "build", "Owned", "first-key")
    identifier = created["id"]
    binding = system.inference.snapshot_connection(system.alice, identifier)
    assert "secret_ref" not in binding and "first-key" not in json.dumps(binding)
    row, gateway = system.inference.resolve_connection(system.alice, identifier, binding=binding)
    assert gateway.id == "build" and row["revision"] == 1
    with pytest.raises(HTTPException) as denied:
        system.inference.resolve_connection(system.bob, identifier, binding=binding)
    assert denied.value.status_code == 404
    system.inference.rotate(system.alice, identifier, "second-key")
    with pytest.raises(HTTPException) as rotated:
        system.inference.resolve_connection(system.alice, identifier, binding=binding)
    assert rotated.value.status_code == 409
    current = system.inference.snapshot_connection(system.alice, identifier)
    row, _ = system.inference.resolve_connection(system.alice, identifier, binding=current)
    assert system.secrets.get(row["secret_ref"]) == "second-key"
    row["disabled"] = True
    system.store.put("connection", identifier, row)
    with pytest.raises(HTTPException) as disabled:
        system.inference.resolve_connection(system.alice, identifier, binding=current)
    assert disabled.value.status_code == 409
    assert not system.requests


def test_owner_controls_all_execution_routes_and_shared_reads(system):
    from geonemo.reference.orchestration.agent_service.models import DeploymentStatus

    deployment = SimpleNamespace(id="deployment", owner_id="alice", status=DeploymentStatus.HEALTHY)
    store = SimpleNamespace(
        get_deployment=lambda key: deployment,
        get_instance=lambda key: SimpleNamespace(deployment_id="deployment"),
        get_conversation=lambda key: SimpleNamespace(deployment_id="deployment"),
        get_run=lambda key: SimpleNamespace(deployment_id="deployment"),
    )
    system.runtime.agent_store = store
    with TestClient(system.app) as client:
        bob, _ = bearer(system, "bob")
        for path, payload in [
            ("/v1/deployments/deployment/stop", {}),
            ("/v1/deployments/deployment/retry", {}),
            ("/v1/agent-instances/instance/stop", {}),
            ("/v1/agent-instances/instance/wake", {}),
            ("/v1/agent-instances/instance/tasks", {"message": "private followup"}),
            ("/v1/conversations/conversation/turns", {"message": "private followup"}),
            ("/v1/conversations/conversation/close", {}),
            ("/v1/runs/run/cancel", {}),
            ("/v1/conversations", {"deployment_id": "deployment"}),
        ]:
            assert client.post(path, headers=bob, json=payload).status_code == 403, path
        assert (
            client.put(
                "/v1/agent-instances/instance/wake-policy",
                headers=bob,
                json={"catalog_changes": True},
            ).status_code
            == 403
        )
        assert client.post("/v1/conversations", headers=bob, json={}).status_code == 422
        assert client.get("/v1/inference-gateways", headers=bob).status_code == 200


def test_workload_grant_survives_logout_and_revokes_on_stop(system):
    from geonemo.reference.orchestration.agent_service.models import DeploymentStatus

    deployment = SimpleNamespace(
        id="owned",
        owner_id="alice",
        project_id="coast",
        collections=["north"],
        datasets=["conus"],
        status=DeploymentStatus.HEALTHY,
    )
    system.runtime.agent_store = agents(deployment)
    ref = system.inference.workload(deployment, ["catalog_search"])
    token = system.secrets.get(ref)
    with TestClient(system.app) as client:
        client.cookies.set(COOKIE, system.access.session("alice"))
        assert (
            client.post(
                "/v1/auth/logout",
                headers={"Origin": system.settings.public_console_endpoint},
                follow_redirects=False,
            ).status_code
            == 303
        )
        authenticated = system.access.authenticate(token, system.access.api_resource)
        assert authenticated.deployment_id == "owned"
        assert authenticated.grant["datasets"] == ["conus"]
        headers = {"Authorization": "Bearer " + token, "X-GeoNemo-Project-ID": "coast"}
        assert client.get("/v1/agent-traces", headers=headers).status_code == 403
        assert client.get("/v1/agent-traces/owned/relations", headers=headers).status_code == 403
        assert client.get("/v1/inference-connections", headers=headers).status_code == 403
        assert (
            client.post(
                "/v1/catalog/search", headers=headers, json={"collection": "south"}
            ).status_code
            == 403
        )
        system.access.revoke_workload("owned")
        assert client.get("/v1/inference-gateways", headers=headers).status_code == 401


def test_workload_secret_uuid_names_fit_platform_and_reissue_without_collisions(system):
    deployment = SimpleNamespace(
        id="12345678-1234-4234-9234-123456789abc",
        owner_id="alice",
        project_id="coast",
        collections=["north"],
        datasets=[],
    )
    original = system.inference.workload(deployment, ["catalog_search"])
    assert len(original.split("/", 1)[1]) == 62
    assert deployment.id.replace("-", "") in original
    assert system.inference.workload(deployment, ["catalog_search"]) == original
    assert len(system.secrets.values) == 1
    system.access.revoke_workload(deployment.id)
    replacement = system.inference.workload(deployment, ["catalog_search"])
    assert replacement != original
    assert len(replacement.split("/", 1)[1]) == 62
    assert system.secrets.get(replacement) != system.secrets.get(original)


def test_explicit_unsupported_inputs_are_rejected_before_launch(system):
    from geonemo.reference.orchestration.agent_service.api.agents import _require_inference_inputs

    connection = system.inference.create(system.alice, "third-gateway", "private", "key")
    system.inference.gateways["third-gateway"].capabilities = {"images": False, "tools": True}
    binding = system.inference.binding(system.alice, connection["id"], "Exact/model")
    assert binding["capabilities"]["streaming"] is True
    _require_inference_inputs(binding, ["catalog_search"])
    # Without a use case that makes it a vision tool, a tool needs no image input.
    _require_inference_inputs(binding, ["picture_describe"])
    with pytest.raises(HTTPException) as error:
        _require_inference_inputs(binding, ["picture_describe"], VISION)
    assert error.value.status_code == 422
    assert "images" in error.value.detail
    row = system.store.get("connection", connection["id"])
    row["disabled"] = True
    system.store.put("connection", row["id"], row)
    with pytest.raises(HTTPException) as error:
        system.inference.binding(system.alice, connection["id"], "Exact/model")
    assert error.value.status_code == 409


def test_two_owners_launch_same_model_with_isolated_injection_and_idempotency(system, monkeypatch):
    from geonemo.reference.orchestration.agent_service.api.agent_instances import launch_instance
    from geonemo.reference.orchestration.agent_service.platform import SdkNeMoPlatformClient
    from test_agent_instances import body
    from test_agent_instances import runtime as fixture_runtime

    runtime = fixture_runtime.__wrapped__()
    runtime.access, runtime.inference = system.access, system.inference
    runtime.settings.auth_enabled = True
    # Ownership/idempotency fixture uses a synthetic release; transport hashes are
    # exercised separately against the exported companion roots.
    monkeypatch.setattr(admission, "verify_runtime_transport", lambda archive: "offline-transport")
    rows = []
    for principal, credential in ((system.alice, "alice-private"), (system.bob, "bob-private")):
        connection = system.inference.create(principal, "third-gateway", "mine", credential)
        request = SimpleNamespace(state=SimpleNamespace(principal=principal))
        payload = body(runtime).model_copy(update={"connection_id": connection["id"]})
        accepted = launch_instance(request, payload, runtime, "same-client-key")
        assert (
            launch_instance(request, payload, runtime, "same-client-key").instance.id
            == accepted.instance.id
        )
        deployment = runtime.agent_store.get_deployment(accepted.instance.deployment_id)
        assert deployment.owner_id == principal.user_id
        assert deployment.inference_binding["model_id"] == payload.model_id
        rows.append(deployment)
    assert rows[0].id != rows[1].id
    specifications = []
    platform = object.__new__(SdkNeMoPlatformClient)
    platform.inference_service, platform.workspace = system.inference, "default"
    platform.tool_requirements = VISION
    platform.services_endpoint = "http://services-api:8000"
    platform._ensure_named_resource = lambda kind, payload: specifications.append((kind, payload))
    for row in rows:
        platform._ensure_deployment_environment(
            runtime.release.model_copy(
                update={"allowed_tools": ["catalog_search", "picture_describe"]}
            ),
            row,
        )
    environments = [payload for kind, payload in specifications if kind == "environment-specs"]
    assert len(environments) == 2
    for env in environments:
        mcp = env["mcp"]["geonemo"]
        assert mcp["env"]["GEONEMO_MODEL_TIMEOUT_SECONDS"] == "120"
        assert mcp["secrets"]["NVIDIA_API_KEY"] == env["secrets"]["NVIDIA_API_KEY"]
        assert mcp["secrets"]["GEONEMO_SERVICES_TOKEN"] == env["secrets"]["GEONEMO_SERVICES_TOKEN"]
    provider_refs = [env["secrets"]["NVIDIA_API_KEY"] for env in environments]
    assert provider_refs[0] != provider_refs[1]
    assert [system.secrets.get(ref) for ref in provider_refs] == ["alice-private", "bob-private"]
    workload_refs = [env["secrets"]["GEONEMO_SERVICES_TOKEN"] for env in environments]
    assert workload_refs[0] != workload_refs[1]
    assert "alice-private" not in json.dumps(environments)
    assert "bob-private" not in json.dumps(environments)


def test_discovered_model_capabilities_are_private_safe_and_enforced_for_manual_launch(system):
    from geonemo.reference.orchestration.agent_service.api.agents import _require_inference_inputs

    def handler(request):
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "Exact/chat",
                        "model_type": "chat",
                        "supports_tools": True,
                        "capabilities": {
                            "images": False,
                            "temperature": True,
                            "secret_ref": "private",
                        },
                        "api_key": "provider-secret",
                    },
                    {
                        "id": "Exact/embedding",
                        "model_type": "embedding",
                        "capabilities": {"chat": True},
                    },
                    {"id": "Exact/unknown", "supports_tools": "true"},
                    {"id": "Exact/duplicate", "supports_tools": True},
                    {
                        "id": "Exact/duplicate",
                        "supports_tools": False,
                        "capabilities": {"tools": True},
                    },
                    {"id": "Exact/duplicate", "supports_tools": True},
                ]
            },
        )

    system.inference.adapters["openai-compatible"].client = httpx.Client(
        transport=httpx.MockTransport(handler)
    )
    connection = system.inference.create(system.alice, "third-gateway", "Private", "key")
    path = f"/v1/inference-connections/{connection['id']}/model-catalog"
    with TestClient(system.app) as client:
        headers, _ = bearer(system)
        response = client.get(path, headers=headers)
        assert response.status_code == 200
        models = {item["id"]: item.get("capabilities", {}) for item in response.json()["items"]}
        assert models["Exact/chat"] == {
            "chat": True,
            "tools": True,
            "images": False,
            "temperature": True,
        }
        assert models["Exact/embedding"]["chat"] is False
        assert models["Exact/unknown"] == {}
        assert models["Exact/duplicate"]["tools"] is False
        assert "provider-secret" not in response.text and "secret_ref" not in response.text
        ids_only = client.get(path.replace("/model-catalog", "/models"), headers=headers)
        assert all(set(item) == {"id"} for item in ids_only.json()["items"])
        bob, _ = bearer(system, "bob")
        assert client.get(path, headers=bob).status_code == 404

    binding = system.inference.binding(system.alice, connection["id"], "Exact/chat")
    _require_inference_inputs(binding, ["catalog_search"])
    for model_id, tools, reason in [
        ("Exact/embedding", [], "chat"),
        ("Exact/duplicate", ["catalog_search"], "tools"),
        ("Exact/chat", ["picture_describe"], "images"),
    ]:
        with pytest.raises(HTTPException) as error:
            _require_inference_inputs(
                system.inference.binding(system.alice, connection["id"], model_id), tools, VISION
            )
        assert error.value.status_code == 422 and reason in error.value.detail
    # Another owner's identical model cannot reuse these connection-specific capabilities.
    other = system.inference.create(system.bob, "third-gateway", "Other", "other-key")
    _require_inference_inputs(
        system.inference.binding(system.bob, other["id"], "Exact/embedding"), []
    )


def test_registry_metadata_applies_without_discovery_and_cannot_relax_denials(system):
    from geonemo.reference.orchestration.agent_service.api.agents import _require_inference_inputs

    gateway = system.inference.gateway("third-gateway")
    revision = gateway.revision
    gateway.model_capabilities = {
        "Exact/classifier": {"agent_llm": False},
        "Exact/chat": {"chat": True, "tools": True, "images": True},
    }
    gateway.capabilities = {"images": False}
    assert gateway.revision == revision
    connection = system.inference.create(system.alice, gateway.id, "Private", "key")
    with pytest.raises(HTTPException) as error:
        _require_inference_inputs(
            system.inference.binding(system.alice, connection["id"], "Exact/classifier"), []
        )
    assert "agent_llm" in error.value.detail
    binding = system.inference.binding(system.alice, connection["id"], "Exact/chat")
    assert binding["capabilities"]["images"] is False
    assert not system.requests


@pytest.mark.parametrize("representation", ["markdown", "draft"])
def test_workload_publication_authorizes_the_canonical_commit_project(system, representation):
    from datetime import UTC, datetime

    from geonemo.client import ArtifactDraft, Source
    from geonemo.reference.orchestration.agent_service.models import DeploymentStatus

    deployment = SimpleNamespace(
        id="report-workload",
        owner_id="alice",
        project_id="coast",
        collections=["north"],
        datasets=[],
        status=DeploymentStatus.HEALTHY,
    )
    system.runtime.agent_store = agents(deployment)
    system.runtime.settings.gkb_enabled = True
    committed = []

    def contribute(artifact, **kwargs):
        committed.append(artifact)
        return SimpleNamespace(
            artifact_id=artifact.artifact_id,
            content_hash=artifact.content_hash,
            durability="committed",
            projection_state="pending",
            event_sequence=1,
            duplicate=False,
            warnings=[],
            projections={},
        )

    system.runtime.knowledge_sink = SimpleNamespace(
        contribute_artifact=contribute,
        contribute=lambda draft, **kwargs: contribute(draft.to_artifact(), **kwargs),
    )
    ref = system.inference.workload(deployment, ["gkb_publish"], publication=True)
    headers = {
        "Authorization": "Bearer " + system.secrets.get(ref),
        "X-GeoNemo-Project-ID": "coast",
        "Idempotency-Key": "offline-report-commit",
    }

    def body(project):
        draft = ArtifactDraft(
            artifact_id="gkb_report_fixture",
            document_type="summary",
            kind="inference",
            title="Collection reconnaissance",
            summary="Bounded catalog evidence",
            finding="No vessel count is asserted.",
            confidence=0.7,
            project_id=project,
            source=Source("offline-test"),
            created_at=datetime(2026, 10, 6, tzinfo=UTC),
        )
        if representation == "markdown":
            return {"markdown": draft.render()}
        return {
            "draft": {
                "artifact_id": draft.artifact_id,
                "document_type": "summary",
                "kind": "inference",
                "title": draft.title,
                "summary": draft.summary,
                "finding": draft.finding,
                "confidence": draft.confidence,
                "project_id": project,
                "source": {"name": "offline-test"},
                "created_at": "2026-10-06T00:00:00Z",
            }
        }

    with TestClient(system.app) as client:
        accepted = client.post("/v1/gkb/artifacts", headers=headers, json=body("coast"))
        assert accepted.status_code == 201, accepted.text
        assert accepted.json()["artifact_id"] == "gkb_report_fixture"
        assert len(committed) == 1
        outside = client.post("/v1/gkb/artifacts", headers=headers, json=body("other"))
        assert outside.status_code == 403
        forged = {**body("other"), "metadata": {"project_id": "coast"}}
        assert client.post("/v1/gkb/artifacts", headers=headers, json=forged).status_code == 422
        assert len(committed) == 1
        ref_without = system.inference.workload(
            SimpleNamespace(**{**vars(deployment), "id": "read-only-workload"}),
            ["gkb_publish"],
            publication=False,
        )
        denied_headers = {**headers, "Authorization": "Bearer " + system.secrets.get(ref_without)}
        assert (
            client.post("/v1/gkb/artifacts", headers=denied_headers, json=body("coast")).status_code
            == 403
        )
        assert len(committed) == 1


@pytest.mark.parametrize(
    ("suffix", "tool"),
    [
        ("regional-discovery/begin", "regional_discover"),
        ("regional-assessment/publish", "regional_report_publish"),
        ("items/work/publish", "collection_work_get"),
    ],
)
def test_removed_collection_workflow_routes_are_outside_workload_authority(system, suffix, tool):
    # The retired collection-workflow routes are gone (#91); a workload credential that
    # still names their tools gets no authority from them.
    from starlette.requests import Request

    from geonemo.reference.orchestration.agent_service.models import DeploymentStatus

    deployment = SimpleNamespace(id="owned", owner_id="alice", status=DeploymentStatus.HEALTHY)
    instance = SimpleNamespace(deployment_id="owned")
    system.runtime.agent_store = agents(deployment, get_instance=lambda key: instance)
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/agent-instances/instance/collection-workflows/workflow/" + suffix,
            "query_string": b"",
            "headers": [(b"x-geonemo-project-id", b"coast")],
            "path_params": {"instance_id": "instance", "workflow_id": "workflow"},
        }
    )
    grant = {"project_id": "coast", "collections": ["north"], "tools": [tool]}
    principal = Principal("alice", frozenset(SCOPES), "owned", grant)
    with pytest.raises(HTTPException) as denied:
        _workload(request, system.runtime, principal, {})
    assert denied.value.status_code == 403


@pytest.mark.parametrize(
    ("method", "path", "tool"),
    [
        ("GET", "/v1/catalog/collections/layers/stats", "catalog_summary"),
        ("GET", "/v1/catalog/collections/layers/metadata-fields", "catalog_summary"),
        ("GET", "/v1/catalog/collections/records/layers", "collection_layers_list"),
        ("GET", "/v1/catalog/collections/records/layers/scene", "collection_layers_list"),
        ("GET", "/v1/catalog/collections/layers/layers", "collection_layers_list"),
        ("GET", "/v1/catalog/collections/records/layers/scene/records", "collection_layer_read"),
        (
            "GET",
            "/v1/catalog/collections/layers/layers/records/records/records",
            "collection_layer_read",
        ),
        (
            "POST",
            "/v1/catalog/collections/records/layers/window/records/r/assets/a/window",
            "collection_layer_window",
        ),
    ],
)
def test_workload_layer_routes_match_segments_after_the_collection_id(system, method, path, tool):
    from starlette.requests import Request

    from geonemo.reference.orchestration.agent_service.models import DeploymentStatus

    collection = path.split("/")[4]
    system.runtime.agent_store = agents(
        SimpleNamespace(id="owned", owner_id="alice", status=DeploymentStatus.HEALTHY)
    )
    request = Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"x-geonemo-project-id", b"coast")],
            "path_params": {"collection_id": collection},
        }
    )
    tools = {
        "catalog_summary",
        "collection_layers_list",
        "collection_layer_read",
        "collection_layer_window",
    }
    grant = {"project_id": "coast", "collections": [collection]}
    _workload(
        request,
        system.runtime,
        Principal("alice", frozenset(SCOPES), "owned", {**grant, "tools": [tool]}),
        {},
    )
    with pytest.raises(HTTPException) as denied:
        _workload(
            request,
            system.runtime,
            Principal(
                "alice", frozenset(SCOPES), "owned", {**grant, "tools": sorted(tools - {tool})}
            ),
            {},
        )
    assert denied.value.status_code == 403


@pytest.mark.parametrize(
    "selection,accepted",
    [
        ("old", True),
        ("new", True),
        ("trace", True),
        ("mixed", False),
        ("changed", False),
        ("missing_guard", False),
        ("changed_guard", False),
    ],
)
def test_owned_runtime_requires_one_complete_approved_bridge_revision(
    system, monkeypatch, tmp_path, selection, accepted
):
    import hashlib
    import io
    import tarfile

    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    versions = {
        "old": {"src/config.py": b"# old config", "src/bridge.py": b"# old bridge"},
        "new": {"src/config.py": b"# new config", "src/bridge.py": b"# new bridge"},
        "trace": {
            "src/config.py": b"# trace config",
            "src/bridge.py": b"# trace bridge",
            "src/trace_context.py": b"# reviewed identity guard",
        },
    }

    def manifest(version):
        return {
            "contract": "geonemo-direct-inference/v1",
            "files": {
                name: hashlib.sha256(value).hexdigest() for name, value in versions[version].items()
            },
        }

    review = manifest("old")
    review["additional_runtimes"] = [manifest("new"), manifest("trace")]
    (tmp_path / "configs/agent-inference-transport.json").write_text(json.dumps(review))
    files = versions.get(
        selection,
        {
            "src/config.py": versions["old"]["src/config.py"],
            "src/bridge.py": versions["new"]["src/bridge.py"]
            if selection == "mixed"
            else b"# unreviewed",
        },
    )
    if selection in {"missing_guard", "changed_guard"}:
        files = dict(versions["trace"])
        if selection == "missing_guard":
            del files["src/trace_context.py"]
        else:
            files["src/trace_context.py"] = b"# unreviewed identity guard"
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, value in {"agent.yaml": b"name: runtime-fixture\n", **files}.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(value)
            archive.addfile(entry, io.BytesIO(value))
    if accepted:
        assert admission.verify_runtime_transport(output.getvalue()) == review["contract"]
    else:
        with pytest.raises(HTTPException) as rejected:
            admission.verify_runtime_transport(output.getvalue())
        assert rejected.value.status_code == 409


@pytest.mark.parametrize("suffix", ["map-page", "timeline-overview"])
def test_viewer_post_queries_require_only_read_scope_and_workload_project(system, suffix):
    from starlette.requests import Request

    from geonemo.reference.orchestration.agent_service.models import DeploymentStatus

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/gkb/" + suffix,
            "headers": [(b"x-geonemo-project-id", b"coast")],
            "query_string": b"",
            "path_params": {},
        }
    )
    headers, _ = bearer(system, scopes=["services:read"])
    invalid = {"viewport_boxes": []} if suffix == "map-page" else {"bucket_count": 201}
    with TestClient(system.app) as client:
        assert client.post("/v1/gkb/" + suffix, json=invalid, headers=headers).status_code == 422
    system.runtime.agent_store = agents(
        SimpleNamespace(id="owned", owner_id="alice", status=DeploymentStatus.HEALTHY)
    )
    workload = Principal(
        "alice",
        frozenset({"services:read"}),
        "owned",
        {"project_id": "coast", "collections": [], "tools": ["gkb_search"]},
    )
    _workload(request, system.runtime, workload, {"project_id": "coast"})
    with pytest.raises(HTTPException) as denied:
        _workload(request, system.runtime, workload, {"project_id": "other"})
    assert denied.value.status_code == 403


@pytest.mark.parametrize("runtime_files", [{}, {"src/runtime.py": b"# unreviewed"}])
def test_incompatible_publication_cannot_replace_the_latest_release(
    system, monkeypatch, tmp_path, runtime_files
):
    import hashlib

    from geonemo.reference.orchestration.agent_service.store import MemoryAgentStore
    from test_agent_hosting import (
        IMAGE_PREFIX,
        IMAGE_REF,
        LOCKED_VALIDATOR,
        _archive,
        admit_agent_root,
    )

    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    approved = {"src/runtime.py": b"# approved"}
    (tmp_path / "configs/agent-inference-transport.json").write_text(
        json.dumps(
            {
                "contract": "geonemo-direct-inference/v1",
                "files": {
                    path: hashlib.sha256(data).hexdigest() for path, data in approved.items()
                },
            }
        )
    )
    store = system.runtime.agent_store = MemoryAgentStore()
    system.runtime.agent_platform = LOCKED_VALIDATOR
    system.settings.agent_allowed_image_prefixes = [IMAGE_PREFIX]
    headers, _ = bearer(system)
    with TestClient(system.app) as client:
        response = client.post(
            "/v1/agent-imports",
            headers=headers,
            data={"image_ref": IMAGE_REF},
            files={"agent_root": ("root.tar.gz", _archive(extra=approved), "application/gzip")},
        )
        assert response.status_code == 201, response.text
        good_id = response.json()["id"]
        committed = client.post(f"/v1/agent-imports/{good_id}/commit", headers=headers)
        assert committed.status_code == 200, committed.text
        release = committed.json()
        assert store.get_agent(release["agent_id"]).latest_release_id == release["id"]
        assert client.post(f"/v1/agent-imports/{good_id}/commit", headers=headers).json() == release

        archive = _archive(extra=runtime_files)
        rejected = client.post(
            "/v1/agent-imports",
            headers=headers,
            data={"image_ref": IMAGE_REF},
            files={"agent_root": ("root.tar.gz", archive, "application/gzip")},
        )
        assert rejected.status_code == 409, rejected.text
        assert "published direct-inference runtime" in rejected.json()["detail"]
        assert len(store.imports) == 1

        # An import staged before rollout must also fail before registration or
        # release/catalog mutation when retried against the new approval.
        admitted = admit_agent_root(archive, image_ref=IMAGE_REF)
        staged = store.create_import(
            admitted,
            source_repository=None,
            source_revision=None,
            ci_provenance={},
        )
        before = store.get_agent(release["agent_id"])
        assert store.import_archive(staged.id) == admitted.archive
        rejected = client.post(f"/v1/agent-imports/{staged.id}/commit", headers=headers)
        assert rejected.status_code == 409, rejected.text
        assert store.get_import(staged.id).committed_release_id is None
        assert len(store.releases) == 1
        assert store.get_agent(release["agent_id"]) == before
        assert (
            client.post(
                "/v1/agent-imports/00000000-0000-0000-0000-000000000000/commit", headers=headers
            ).status_code
            == 404
        )
