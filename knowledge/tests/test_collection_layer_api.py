# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from geonemo.client import GeoNeMoClient
from geonemo.client.layers import SemanticQuery
from geonemo.core.access.security import AccessService
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.knowledge.collection_layers.planning import SemanticPlanner
from test_collection_layer_ontology import setup_ontology


def test_authenticated_api_sdk_discovery_exact_evidence_and_denial():
    layers, descriptor, _, ontology, document = setup_ontology()
    ontology.propose("alice", document)
    ontology.publish("alice", document.version_id)
    settings = Settings(_env_file=None, auth_enabled=True)
    access = AccessService(settings, MemoryAccessStore())
    runtime = SimpleNamespace(
        settings=settings,
        access=access,
        layer_service=layers,
        ontology_service=ontology,
        semantic_planner=SemanticPlanner(layers, ontology),
    )
    app = create_app(runtime=runtime)
    app.state.runtime = runtime
    client = TestClient(app)
    token, _ = access.issue("alice", ["services:read"], access.api_resource)

    def dispatch(request):
        response = client.request(
            request.method, str(request.url), headers=dict(request.headers), content=request.content
        )
        return httpx.Response(response.status_code, content=response.content)

    http = httpx.Client(transport=httpx.MockTransport(dispatch))
    sdk = GeoNeMoClient("http://testserver", token=token, client=http)
    assert sdk.layers.list(descriptor.collection_id).items == [descriptor]
    row = sdk.layers.records(descriptor.collection_id, descriptor.id).items[0]
    assert (
        sdk.layers.read(
            descriptor.collection_id, descriptor.id, row.id, revision_id=row.revision_id
        )
        == row
    )
    assert sdk.layers.ontology(document.version_id).status == "published"
    result = sdk.layers.search(
        SemanticQuery(ontology_version=document.version_id, concept="Reading")
    )
    assert result.evidence == [row] and not result.partial
    path = f"/v1/catalog/collections/{descriptor.collection_id}/layers"
    assert client.get(path).status_code == 401
    bob, _ = access.issue("bob", ["services:read"], access.api_resource)
    assert client.get(path, headers={"Authorization": "Bearer " + bob}).status_code == 403
    runtime.layer_service = None
    assert client.get(path, headers={"Authorization": "Bearer " + token}).status_code == 503
    http.close()


def test_native_asset_openapi_declares_binary_bytes_and_exact_revision_headers():
    from geonemo.core.api.app import create_app

    spec = create_app().openapi()
    path = (
        "/v1/catalog/collections/{collection_id}/layers/{layer_id}"
        "/records/{record_id}/assets/{asset_id}"
    )
    response = spec["paths"][path]["get"]["responses"]["200"]
    assert set(response["content"]) == {"application/octet-stream"}
    assert response["content"]["application/octet-stream"]["schema"]["format"] == "binary"
    assert "X-GeoNemo-Record-Revision" in response["headers"]
