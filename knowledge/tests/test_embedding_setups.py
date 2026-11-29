# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owner-scoped reusable configuration and retained vector compatibility."""

import copy
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from geonemo.client.agent_records import DeploymentStatus
from geonemo.core.access.security import SCOPES, AccessService, Principal
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.knowledge.embedding_models import EmbeddingProfile
from geonemo.knowledge.embedding_service import EmbeddingService
from geonemo.knowledge.embedding_setups import EmbeddingSetups
from geonemo.knowledge.inference_gateways import Gateway
from test_embedding_profiles import Secrets, connection, user_connections
from test_embedding_profiles import system as system


def create(api, name="Nemotron on my gateway", selection=None, user="alice"):
    return api.client.post(
        "/v1/embedding-setups",
        headers=api.headers(user),
        json={
            "name": name,
            "embedding": selection or api.selection,
        },
    )


def test_existing_defaults_are_reusable_without_writes_or_secret_reads(api):
    api.embedding.set_default(api.alice, api.selection)
    headers = api.headers()
    before = copy.deepcopy(api.runtime.access.store.records)
    api.runtime.inference.secrets.get = lambda *args: pytest.fail("setup reads must not read keys")
    response = api.client.get("/v1/embedding-setups", headers=headers)
    assert response.status_code == 200, response.text
    setup = response.json()["items"][0]
    assert response.json()["default_setup_id"] == "saved-default"
    assert setup["embedding"] == api.selection
    assert setup["connection_name"] == "Alice"
    assert setup["available"] and not setup["editable"]
    assert api.runtime.access.store.records == before
    assert api.requests == []


def test_setup_crud_default_and_owner_scope(api):
    setup = create(api).json()
    assert setup["embedding"] == api.selection
    assert setup["embedding_space_id"] == api.embedding.profiles["one"].space_id
    assert "owner_id" not in setup and "secret" not in str(setup)
    assert api.client.get("/v1/embedding-setups", headers=api.headers("bob")).json()["items"] == []
    path = "/v1/embedding-setups/" + setup["id"]
    for method in ("put", "delete", "post"):
        endpoint = path + "/default" if method == "post" else path
        kwargs = {"json": {"name": "Stolen", "embedding": api.selection}} if method == "put" else {}
        assert (
            getattr(api.client, method)(endpoint, headers=api.headers("bob"), **kwargs).status_code
            == 404
        )
    assert (
        api.client.post(path + "/default", headers=api.headers()).json()["default_setup_id"]
        == setup["id"]
    )
    assert (
        api.client.get("/v1/embedding-default", headers=api.headers()).json()["embedding"]
        == api.selection
    )
    other = api.selection | {"profile_id": "two"}
    changed = api.client.put(
        path, headers=api.headers(), json={"name": "Revision two", "embedding": other}
    )
    assert changed.status_code == 200, changed.text
    assert changed.json()["embedding_space_id"] != setup["embedding_space_id"]
    assert (
        api.client.get("/v1/embedding-default", headers=api.headers()).json()["embedding"] == other
    )
    assert api.client.delete(path, headers=api.headers()).json()["items"] == []
    assert (
        api.client.get("/v1/embedding-default", headers=api.headers()).json()["embedding"] is None
    )


def test_default_conversion_reuses_keys_and_keeps_legacy_wire_contract(api):
    api.embedding.set_default(api.alice, api.selection)
    setup = create(api).json()
    listed = api.client.get("/v1/embedding-setups", headers=api.headers()).json()
    assert [s["id"] for s in listed["items"]] == [setup["id"]]
    assert listed["default_setup_id"] == setup["id"]
    assert api.client.get("/v1/embedding-default", headers=api.headers()).json() == {
        "embedding": api.selection
    }
    # Existing clients can still set/clear a selection without a setup ID.
    assert (
        api.client.put(
            "/v1/embedding-default", headers=api.headers(), json={"embedding": api.selection}
        ).status_code
        == 200
    )
    assert (
        api.client.get("/v1/embedding-setups", headers=api.headers()).json()["default_setup_id"]
        == setup["id"]
    )


def test_configuration_scope_validation_and_workload_denial(api):
    assert create(api, selection=api.selection, user="bob").status_code == 404
    assert create(api).status_code == 201
    assert create(api).status_code == 409  # Duplicate owner/name.
    assert create(api, name=" ").status_code == 422
    assert (
        api.client.post(
            "/v1/embedding-setups",
            headers=api.headers(scopes=["services:read"]),
            json={"name": "No permission", "embedding": api.selection},
        ).status_code
        == 403
    )
    assert (
        api.client.get("/v1/embedding-setups", headers=api.headers(workload=True)).status_code
        == 403
    )
    assert (
        api.client.delete("/v1/embedding-setups/saved-default", headers=api.headers()).status_code
        == 422
    )


def test_named_setup_reuses_rotated_credentials_but_workloads_keep_captured_binding(system):
    from fastapi import HTTPException

    conn = connection(system)
    service = EmbeddingSetups(system.embedding)
    setup = service.save(
        system.alice, {"name": "Mine", "embedding": {"profile_id": "demo", "connection_id": conn}}
    )
    bound = system.embedding.snapshot(system.alice, setup["embedding"])
    assert system.secrets.reads == []
    system.inference.rotate(system.alice, conn, "rotated-user-key")
    assert service.list(system.alice)["items"][0]["available"]
    with pytest.raises(HTTPException):
        system.embedding.resolve(system.alice, binding=bound)
    fresh = system.embedding.resolve(system.alice, setup["embedding"])
    assert fresh.embed_text(["offline input"]) == [[1, 2, 3]]
    assert system.requests[-1].headers["authorization"] == "Bearer rotated-user-key"
    system.embedding.profiles["demo"].model_revision = "changed"
    changed = service.list(system.alice)["items"][0]
    assert not changed["available"] and changed["embedding_space_id"] == setup["embedding_space_id"]
    assert "contract changed" in changed["unavailable_reason"]


@pytest.fixture
def api(monkeypatch, request):
    monkeypatch.setattr("geonemo.core.api.app.configure_tracing", lambda **kwargs: None)
    settings = Settings(
        _env_file=None,
        auth_enabled=True,
        embedding_dimension=3,
        embedding_api_key="forbidden-global-key",
    )
    store, secrets, requests = MemoryAccessStore(), Secrets(), []
    access = AccessService(settings, store)
    inference = user_connections(request)(
        access,
        secrets,
        [
            Gateway(id="remote", name="Remote", base_url="https://provider.test/v1"),
            Gateway(id="local", name="Local", base_url="http://fixture/v1", authentication="none"),
        ],
    )

    def handler(request):
        requests.append(request)
        values = json.loads(request.content)["input"]
        return httpx.Response(
            200,
            json={
                "data": [{"index": index, "embedding": [1, 2, 3]} for index in range(len(values))]
            },
        )

    profiles = [
        EmbeddingProfile(
            id=identifier,
            name=identifier,
            model_id="provider/model",
            model_identity="canonical/model",
            model_revision=revision,
            preprocessing_revision="1",
            dimension=3,
            input_types=["text"],
            adapter="openai-text",
            gateway_id="remote",
        )
        for identifier, revision in (("one", "1"), ("two", "2"))
    ]
    embedding = EmbeddingService(
        inference, profiles, client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    alice = Principal("alice", frozenset(SCOPES))
    conn = inference.create(alice, "remote", "Alice", "alice-provider-key")["id"]
    selection = {"profile_id": "one", "connection_id": conn}
    deployment = SimpleNamespace(
        id="deployment",
        owner_id="alice",
        status=DeploymentStatus.HEALTHY,
        expires_at=None,
        inference_binding={"embedding": embedding.snapshot(alice, selection)},
    )
    runtime = SimpleNamespace(
        settings=settings,
        access=access,
        inference=inference,
        embedding_service=embedding,
        error_reporter=SimpleNamespace(capture=lambda *args, **kwargs: None),
        agent_store=SimpleNamespace(get_deployment=lambda _: deployment),
    )
    app = create_app(settings=settings, runtime=runtime)
    app.state.runtime = runtime

    def headers(user="alice", scopes=SCOPES, workload=False):
        kwargs = (
            {
                "deployment_id": "deployment",
                "grant": {
                    "project_id": "default",
                    "tools": ["catalog_search", "catalog_get_record"],
                    "collections": ["sentinel"],
                },
            }
            if workload
            else {}
        )
        token, _ = access.issue(user, scopes, access.api_resource, **kwargs)
        return {"Authorization": "Bearer " + token}

    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client,
            headers=headers,
            selection=selection,
            requests=requests,
            embedding=embedding,
            alice=alice,
            deployment=deployment,
            runtime=runtime,
        )
