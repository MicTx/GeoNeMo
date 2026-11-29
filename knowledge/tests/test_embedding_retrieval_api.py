# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public API/SDK exercises the same core without exposing execution bindings."""

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from geonemo.client import GeoNeMoClient
from geonemo.client.retrieval import RetrievalJobCreate, RetrievalSearch, SnapshotCreate
from geonemo.core.access.security import AccessService
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile, Retriever
from geonemo.knowledge.embedding_retrieval.service import RetrievalService
from geonemo.knowledge.embedding_retrieval.sources import CatalogSources
from geonemo.knowledge.spatial_catalog.types import SearchHit
from test_embedding_retrieval_core import setup as core_setup

setup = core_setup


@pytest.mark.parametrize(
    "acquired",
    [
        datetime(2026, 11, 3, 12, 30, 0, 123456, tzinfo=UTC),
        datetime(2026, 11, 3, 5, 30, tzinfo=timezone(timedelta(hours=-7))),
        datetime(2026, 11, 3, 12, 30),
        "2026-11-03T12:30:00Z",
    ],
)
def test_resolve_catalog_source_serializes_acquisition_timestamps(api, acquired):
    client, runtime, _, alice, _ = api
    content = b"catalog raster"
    record = SearchHit(
        "scene",
        0.0,
        {
            "source_checksum": hashlib.sha256(content).hexdigest(),
            "acquired_start": acquired,
            "acquired_end": acquired,
            "sensor": "sentinel-2",
            "source_locator": "/private/scene",
            "provider_token": "private-token",
        },
    )
    adapter = CatalogSources(
        lambda _: SimpleNamespace(get_records=lambda _: [record]),
        allowed=lambda *_: True,
        read_content=lambda *args, **kwargs: content,
    )
    runtime.retrieval_service.reader.sources["catalog"] = adapter
    response = client.post(
        "/v1/retrieval/sources/resolve",
        headers={"Authorization": "Bearer " + alice},
        json={"authority": "catalog", "collection": "imagery", "source_id": "scene"},
    )
    assert response.status_code == 200, response.text
    metadata = json.loads(response.json()["source"]["metadata_json"])
    expected = acquired.isoformat() if isinstance(acquired, datetime) else acquired
    assert metadata == {
        "acquired_start": expected,
        "acquired_end": expected,
        "sensor": "sentinel-2",
        "collection": "imagery",
    }
    source = adapter.source("imagery", "scene")
    assert adapter.read(source, max_bytes=100) == content
    assert adapter.eligible([source], historical=False) == {source.id}


def test_missing_corpus_is_not_a_legacy_corpus_without_visibility(api):
    client, runtime, _, alice, _ = api
    headers = {"Authorization": "Bearer " + alice}
    assert client.get("/v1/retrieval/corpora/absent", headers=headers).status_code == 404
    service = runtime.retrieval_service
    service.lifecycle.create_corpus("legacy")
    with service.lifecycle.registry.transaction("legacy") as tx:
        tx.delete("legacy", "dataset", "visibility")
    response = client.get("/v1/retrieval/corpora/legacy", headers=headers)
    assert response.status_code == 403
    assert "authoritative inventory" in response.json()["detail"]


@pytest.mark.parametrize("component", [True, "1.0"])
def test_query_components_cannot_be_coerced(component):
    with pytest.raises(ValueError):
        RetrievalSearch(
            corpus_id="test",
            profile_id="profile",
            queries={"space": {"kind": "vector", "values": [component]}},
        )


def test_dataset_discovery_exposes_ids_and_filters_workload_scope(api):
    from geonemo.core.access.security import Principal

    client, runtime, _, alice, _ = api
    runtime.retrieval_service.reader.sources["dataset"] = SimpleNamespace(
        configs={"conus": "/private/root", "outside": "/other/private/root"},
        permitted=lambda *_: True,
    )
    response = client.get("/v1/retrieval/contracts", headers={"Authorization": "Bearer " + alice})
    assert response.json()["datasets"] == ["conus", "outside"]
    assert "/private/" not in response.text
    workload = Principal("alice", frozenset(), "deployment", {"datasets": ["conus"]})
    assert runtime.retrieval_service.contracts(workload)["datasets"] == ["conus"]


@pytest.fixture
def api(setup, monkeypatch):
    monkeypatch.setenv("GEONEMO_AUTH_ENABLED", "1")
    sources, _, recipe, space, _, lifecycle, _, _, index, _ = setup
    profile = RetrievalProfile((space.id,))
    reader = Retriever(lifecycle, {"gkb": sources}, {space.id: space}, index)
    settings = Settings(_env_file=None, auth_enabled=True)
    access = AccessService(settings, MemoryAccessStore())

    def authorize(principal, corpus_id, operation):
        principal.require("services:read" if operation == "read" else "tools:execute")
        if corpus_id == "restricted":
            raise HTTPException(403, "source policy denies this corpus")

    service = RetrievalService(
        lifecycle,
        reader,
        {recipe.id: recipe},
        {space.id: space},
        {profile.id: profile},
        authorize=authorize,
        execution_grant=lambda principal, setup_id, space: "private-grant/" + principal.user_id,
        artifacts=setup[7],
    )
    runtime = SimpleNamespace(settings=settings, access=access, retrieval_service=service)
    app = create_app(runtime=runtime)
    app.state.runtime = runtime
    alice, _ = access.issue("alice", ["services:read", "tools:execute"], access.api_resource)
    bob, _ = access.issue("bob", ["services:read", "tools:execute"], access.api_resource)
    return TestClient(app), runtime, profile, alice, bob


def test_api_and_sdk_submit_search_and_publish_snapshot(setup, api):
    client, _, profile, alice, _ = api
    _, source, recipe, space, _, _, _, artifacts, _, pipeline = setup

    # Starlette's locked TestClient uses httpx2; adapt at the test boundary while
    # exercising the portable SDK's actual httpx transport and response parsing.
    def dispatch(request):
        response = client.request(
            request.method,
            str(request.url),
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(
            response.status_code, content=response.content, headers=dict(response.headers)
        )

    http = httpx.Client(transport=httpx.MockTransport(dispatch))
    sdk = GeoNeMoClient("http://testserver", token=alice, client=http)
    contracts = sdk.retrieval.contracts()
    assert contracts.spaces[0]["id"] == space.id
    job = sdk.retrieval.submit(
        "test",
        RetrievalJobCreate(
            source_key=source.key,
            space_id=space.id,
            execution_setup_id="my-setup",
            idempotency_key="api-job",
        ),
    )
    assert job.state == "queued"
    completed = pipeline.run("test", job.id, recipe, space)
    from geonemo.knowledge.embedding_retrieval.pipeline import artifact_ref

    ref = artifact_ref(completed["receipts"]["artifacts"][0])
    snapshot = sdk.retrieval.snapshot("test", SnapshotCreate(profile_id=profile.id))
    result = sdk.retrieval.search(
        RetrievalSearch(
            corpus_id="test",
            profile_id=profile.id,
            queries={space.id: {"kind": "vector", "values": list(artifacts.read(ref, space))}},
            snapshot_id=snapshot.snapshot_id,
        )
    )
    assert len(result.items) == 1
    assert result.items[0].matches[0].source.revision == source.revision
    assert not result.partial
    assert "private-grant" not in sdk.retrieval.job("test", job.id).model_dump_json()
    original = sdk.retrieval.artifact("test", ref.id)
    assert original.values == list(artifacts.read(ref, space))
    assert original.vector_digest == ref.vector_digest
    assert "shard_id" not in original.model_dump_json()
    assert sdk.retrieval.artifact("test", ref.id, require_current=True) == original
    http.close()


def test_execution_control_is_owned_but_corpus_is_shared(setup, api):
    client, _, _, alice, bob = api
    _, source, _, space, *_ = setup
    body = {
        "source_key": source.key,
        "space_id": space.id,
        "execution_setup_id": "setup",
        "idempotency_key": "shared-test",
    }
    response = client.post(
        "/v1/retrieval/corpora/test/jobs", json=body, headers={"Authorization": "Bearer " + alice}
    )
    assert response.status_code == 202
    assert "grant" not in response.text and "owner_id" not in response.text
    job_id = response.json()["id"]
    headers = {"Authorization": "Bearer " + bob}
    assert client.get("/v1/retrieval/corpora/test", headers=headers).status_code == 200
    denied = client.post(
        f"/v1/retrieval/corpora/test/jobs/{job_id}/actions",
        json={"action": "cancel"},
        headers=headers,
    )
    assert denied.status_code == 404


def test_persisted_original_is_available_before_index_and_remains_authority_checked(setup, api):
    client, runtime, profile, alice, bob = api
    sources, source, recipe, space, _, lifecycle, _, artifacts, index, pipeline = setup
    headers = {"Authorization": "Bearer " + alice}
    response = client.post(
        "/v1/retrieval/corpora/test/jobs",
        headers=headers,
        json={
            "source_key": source.key,
            "space_id": space.id,
            "execution_setup_id": "setup",
            "idempotency_key": "original-before-index",
        },
    )
    assert response.status_code == 202 and response.json()["artifact_ids"] == []
    job_id = response.json()["id"]
    index.ready = lambda generation: False
    persisted = pipeline.run("test", job_id, recipe, space)
    assert persisted["stage"] == "persisted"
    job_url = f"/v1/retrieval/corpora/test/jobs/{job_id}"
    job = client.get(job_url, headers=headers).json()
    assert len(job["artifact_ids"]) == 1
    assert client.get(job_url, headers={"Authorization": "Bearer " + bob}).status_code == 404
    artifact_id = job["artifact_ids"][0]

    def no_provider(*args):
        pytest.fail("original-vector delivery acquired a provider grant")

    runtime.retrieval_service.execution_grant = no_provider
    url = f"/v1/retrieval/corpora/test/artifacts/{artifact_id}"
    original = client.get(url, headers=headers)
    assert original.status_code == 200
    assert len(original.json()["values"]) == space.dimension
    assert "shard_id" not in original.text and "attempt_id" not in original.text
    assert lifecycle.corpus("test")["manifest_id"] is None
    result = runtime.retrieval_service.reader.search(
        "test", profile, {space.id: original.json()["values"]}, limit=1
    )
    assert result["partial"] and not result["items"]
    # Cancelling future indexing preserves the independently retained original.
    client.post(job_url + "/actions", headers=headers, json={"action": "cancel"})
    assert client.get(url, headers=headers).status_code == 200
    sources.revoked.add(source.key)
    assert client.get(url, headers=headers).status_code == 404


def test_api_rejects_forged_source_and_unavailable_capability(setup, api):
    client, runtime, _, alice, _ = api
    source = setup[1]
    headers = {"Authorization": "Bearer " + alice}
    response = client.post(
        "/v1/retrieval/corpora",
        headers=headers,
        json={
            "id": "forged",
            "sources": [asdict(source) | {"revision": "forged-revision"}],
        },
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "STALE_SOURCE"
    assert client.get("/v1/retrieval/corpora/restricted", headers=headers).status_code == 403
    runtime.retrieval_service = None
    unavailable = client.get("/v1/retrieval/contracts", headers=headers)
    assert unavailable.status_code == 503
    assert unavailable.json()["detail"]["code"] == "DISABLED_CAPABILITY"


def test_raw_queries_never_resolve_provider_credentials(setup, api):
    client, runtime, profile, alice, _ = api

    def unexpected(*args):
        pytest.fail("stored/raw-vector search attempted credential admission")

    runtime.retrieval_service.execution_grant = unexpected
    response = client.post(
        "/v1/retrieval/search",
        headers={"Authorization": "Bearer " + alice},
        json={
            "corpus_id": "test",
            "profile_id": profile.id,
            "queries": {setup[3].id: {"kind": "vector", "values": [1.0] * setup[3].dimension}},
        },
    )
    assert response.status_code == 200
    assert response.json()["partial"]


def test_sdk_is_portable_and_rejects_invalid_query_values():
    with pytest.raises(ValueError, match="finite"):
        RetrievalSearch(
            corpus_id="test",
            profile_id="profile",
            queries={"space": {"kind": "vector", "values": [float("nan")]}},
        )
    seen = []

    def respond(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"spaces": [], "recipes": [], "profiles": []})

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        sdk = GeoNeMoClient("https://example.invalid", client=transport)
        assert sdk.retrieval.contracts().spaces == []
    assert seen == ["/v1/retrieval/contracts"]


def test_text_query_uses_query_role_and_admitted_execution(setup, api):
    from contextlib import nullcontext

    from geonemo.knowledge.embedding_retrieval.query import QueryEncoder
    from geonemo.knowledge.embedding_retrieval.reference import FixtureEncoder

    client, runtime, profile, alice, _ = api
    _, _, recipe, space, _, _, job, _, _, pipeline = setup
    pipeline.run("test", job["id"], recipe, space)
    calls = []

    class Encoder(FixtureEncoder):
        def encode(self, inputs, space, *, role):
            calls.append(("role", role))
            return super().encode(inputs, space, role=role)

    def admit(grant, space, stage):
        assert grant.startswith("private-grant/")
        calls.append(("stage", stage))
        return nullcontext()

    runtime.retrieval_service.query_encoder = QueryEncoder(
        {recipe.id: recipe}, pipeline.preparers, {space.id: Encoder()}, admit=admit
    )
    response = client.post(
        "/v1/retrieval/search",
        headers={"Authorization": "Bearer " + alice},
        json={
            "corpus_id": "test",
            "profile_id": profile.id,
            "execution_setup_id": "setup",
            "queries": {space.id: {"kind": "text", "text": "coastal observations"}},
        },
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["items"]) == 1
    assert calls == [("stage", "prepare"), ("stage", "encode"), ("role", "query")]
    assert "private-grant" not in response.text


def test_incompatible_text_queries_never_invoke_encoder(setup):
    from contextlib import nullcontext
    from dataclasses import replace

    from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
    from geonemo.knowledge.embedding_retrieval.query import QueryEncoder

    recipe, space, pipeline = setup[2], setup[3], setup[-1]

    class ForbiddenEncoder:
        def encode(self, *args, **kwargs):
            pytest.fail("incompatible query reached encoder")

    encoder = QueryEncoder(
        {recipe.id: recipe},
        pipeline.preparers,
        {space.id: ForbiddenEncoder()},
        admit=lambda *args: nullcontext(),
    )
    with pytest.raises(RetrievalError, match="one representation"):
        encoder.text("x" * 2048, space, "grant")
    with pytest.raises(RetrievalError, match="requested query preparation"):
        encoder.text("query", replace(space, roles=("document",)), "grant")


def test_original_vector_read_rechecks_source_authority(setup, api):
    client, _, _, alice, _ = api
    sources, source, recipe, space, _, _, job, artifacts, _, pipeline = setup
    completed = pipeline.run("test", job["id"], recipe, space)
    artifact_id = completed["receipts"]["artifacts"][0]["id"]
    read = artifacts.read

    def revoke_during_read(ref, contract):
        values = read(ref, contract)
        sources.revoked.add(source.key)
        return values

    artifacts.read = revoke_during_read
    response = client.get(
        f"/v1/retrieval/corpora/test/artifacts/{artifact_id}",
        headers={"Authorization": "Bearer " + alice},
    )
    assert response.status_code == 404
    assert "values" not in response.json()["detail"]


def test_content_query_uses_declared_recipe_without_persisting_input(setup, api):
    import base64
    import hashlib
    from contextlib import nullcontext

    from geonemo.knowledge.embedding_retrieval.contracts import (
        EmbeddingSpace,
        PreparedInput,
        Recipe,
        Representation,
    )
    from geonemo.knowledge.embedding_retrieval.query import QueryEncoder
    from geonemo.knowledge.embedding_retrieval.reference import FixtureEncoder

    client, runtime, _, alice, _ = api
    service = runtime.retrieval_service
    recipe = Recipe("fixture-bytes", "fixture-v1", "application/octet-stream", "fixture-bytes")
    space = EmbeddingSpace("synthetic-offline-fixture", "fixture-v1", recipe.id, 8)
    profile = RetrievalProfile((space.id,))
    observed = []

    class BytesPreparer:
        def prepare(self, source, content, recipe):
            observed.append(content)
            yield PreparedInput(
                Representation(
                    source,
                    recipe.id,
                    "{}",
                    hashlib.sha256(content).hexdigest(),
                    recipe.output_schema,
                ),
                content,
            )

    service.recipes[recipe.id] = recipe
    service.spaces[space.id] = space
    service.reader.spaces[space.id] = space
    service.profiles[profile.id] = profile
    service.query_encoder = QueryEncoder(
        service.recipes,
        {recipe.preparer: BytesPreparer()},
        {space.id: FixtureEncoder()},
        admit=lambda *args: nullcontext(),
    )
    before = str(service.lifecycle.registry.records)
    response = client.post(
        "/v1/retrieval/search",
        headers={"Authorization": "Bearer " + alice},
        json={
            "corpus_id": "test",
            "profile_id": profile.id,
            "execution_setup_id": "setup",
            "queries": {
                space.id: {
                    "kind": "content",
                    "media_type": "application/octet-stream",
                    "content_base64": base64.b64encode(b"fixture bytes").decode(),
                }
            },
        },
    )
    assert response.status_code == 200, response.text
    assert observed == [b"fixture bytes"]
    assert str(service.lifecycle.registry.records) == before


def test_all_query_preparation_and_filters_validate_before_inference(setup, api):
    from contextlib import nullcontext
    from dataclasses import replace

    from geonemo.knowledge.embedding_retrieval.query import QueryEncoder

    client, runtime, _, alice, _ = api
    service, space = runtime.retrieval_service, setup[3]
    second = replace(space, weights_digest="another-fixture")
    profile = RetrievalProfile((space.id, second.id))
    service.spaces[second.id] = second
    service.profiles[profile.id] = profile

    class ForbiddenEncoder:
        def encode(self, *args, **kwargs):
            pytest.fail("invalid query reached model invocation")

    service.query_encoder = QueryEncoder(
        service.recipes,
        setup[-1].preparers,
        {space.id: ForbiddenEncoder(), second.id: ForbiddenEncoder()},
        admit=lambda *args: nullcontext(),
    )
    body = {
        "corpus_id": "test",
        "profile_id": profile.id,
        "execution_setup_id": "setup",
        "queries": {
            space.id: {"kind": "text", "text": "valid"},
            second.id: {"kind": "text", "text": "x" * 2048},
        },
    }
    headers = {"Authorization": "Bearer " + alice}
    assert client.post("/v1/retrieval/search", json=body, headers=headers).status_code == 422
    body["queries"][second.id]["text"] = "valid"
    body["filters"] = [{"field": "private.field", "op": "eq", "value": 1}]
    assert client.post("/v1/retrieval/search", json=body, headers=headers).status_code == 422


@pytest.mark.parametrize("content", ["!bad", "====", ""])
def test_content_query_rejects_invalid_base64(content):
    with pytest.raises(ValueError):
        RetrievalSearch(
            corpus_id="test",
            profile_id="profile",
            execution_setup_id="fixture",
            queries={
                "space": {"kind": "content", "media_type": "image/tiff", "content_base64": content}
            },
        )


def test_artifact_query_keeps_vectors_internal_and_checks_source_authority(setup, api):
    client, runtime, profile, _, bob = api
    sources, source, recipe, space, _, _, job, _, _, pipeline = setup
    result = pipeline.run("test", job["id"], recipe, space)
    identifier = result["receipts"]["artifacts"][0]["id"]

    def unexpected(*args):
        pytest.fail("artifact query tried to acquire provider credentials")

    runtime.retrieval_service.execution_grant = unexpected
    body = {
        "corpus_id": "test",
        "profile_id": profile.id,
        "queries": {space.id: {"kind": "artifact", "artifact_id": identifier}},
        "require_current": True,
    }
    headers = {"Authorization": "Bearer " + bob}
    response = client.post("/v1/retrieval/search", headers=headers, json=body)
    assert response.status_code == 200
    assert response.json()["items"][0]["matches"][0]["artifact_id"] == identifier
    assert '"values"' not in response.text
    setup[5].create_corpus("empty")
    assert (
        client.post(
            "/v1/retrieval/search", headers=headers, json=body | {"corpus_id": "empty"}
        ).status_code
        == 404
    )
    sources.revoked.add(source.key)
    denied = client.post("/v1/retrieval/search", headers=headers, json=body)
    assert denied.status_code == 404
    assert denied.json()["detail"]["code"] == "NOT_FOUND"


def test_artifact_query_rejects_a_different_scientific_space(setup, api):
    from dataclasses import replace

    client, runtime, profile, alice, _ = api
    _, source, recipe, space, _, lifecycle, _, _, _, pipeline = setup
    other = replace(space, weights_digest="other-weights")
    runtime.retrieval_service.spaces[other.id] = other
    pipeline.encoders[other.id] = pipeline.encoders[space.id]
    job = lifecycle.submit(
        "test",
        source=source,
        recipe_id=recipe.id,
        space_id=other.id,
        grant_id="fixture",
        idempotency_key="other-space",
    )
    result = pipeline.run("test", job["id"], recipe, other)
    identifier = result["receipts"]["artifacts"][0]["id"]
    response = client.post(
        "/v1/retrieval/search",
        headers={"Authorization": "Bearer " + alice},
        json={
            "corpus_id": "test",
            "profile_id": profile.id,
            "queries": {space.id: {"kind": "artifact", "artifact_id": identifier}},
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "INCOMPATIBLE_SPACE"


def import_body(source, space, **updates):
    import hashlib
    import struct

    values = [1.0] + [0.0] * (space.dimension - 1)
    return {
        "source_key": source.key,
        "space_id": space.id,
        "idempotency_key": "import-1",
        "producer": "offline-example",
        "producer_revision": "a" * 40,
        "dataset_revision": "b" * 64,
        "items": [
            {
                "values": values,
                "vector_digest": hashlib.sha256(
                    struct.pack(f"<{space.dimension}f", *values)
                ).hexdigest(),
                "content_digest": "c" * 64,
                "locator_json": '{"chip_id":"chip-1"}',
            }
        ],
        **updates,
    }


def test_external_vectors_use_durable_lifecycle_without_model_execution(setup, api):
    client, runtime, profile, alice, bob = api
    _, source, recipe, space, _, lifecycle, _, artifacts, _, pipeline = setup
    service = runtime.retrieval_service
    service.allow_vector_imports = True
    service.execution_grant = lambda *args: pytest.fail(
        "import must not borrow provider credentials"
    )
    pipeline.admit = lambda *args: pytest.fail("import must not run preparation or inference")
    body = import_body(source, space)
    headers = {"Authorization": "Bearer " + alice}
    path = "/v1/retrieval/corpora/test/imports"
    response = client.post(path, headers=headers, json=body)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["state"] == "queued" and job["stage"] == "persisted"
    assert len(job["artifact_ids"]) == 1
    files = list(artifacts.root.iterdir())
    assert client.post(path, headers=headers, json=body).json() == job
    assert list(artifacts.root.iterdir()) == files
    original = client.get(
        f"/v1/retrieval/corpora/test/artifacts/{job['artifact_ids'][0]}",
        headers={"Authorization": "Bearer " + bob},
    ).json()
    assert original["origin"] == "external"
    assert original["producer"]["producer_revision"] == "a" * 40
    assert original["values"] == body["items"][0]["values"]
    assert "encoder_execution" not in original
    assert lifecycle.job("test", job["id"])["receipts"].get("inference_started") is None
    complete = pipeline.run("test", job["id"], recipe, space)
    assert complete["state"] == "completed"
    result = service.search(
        SimpleNamespace(require=lambda _: None, user_id="bob", deployment_id=None),
        RetrievalSearch(
            corpus_id="test",
            profile_id=profile.id,
            queries={
                space.id: {"kind": "artifact", "artifact_id": job["artifact_ids"][0]},
            },
        ),
    )
    assert not result["partial"]
    assert result["items"][0]["matches"][0]["origin"] == "external"
    assert (
        client.post(
            path,
            headers=headers,
            json=import_body(
                source,
                space,
                producer_revision="d" * 40,
            ),
        ).status_code
        == 409
    )
    assert list(artifacts.root.iterdir()) == files


@pytest.mark.parametrize("mutation", ["checksum", "dimension", "duplicate", "source", "space"])
def test_external_vector_batch_validation_is_atomic(setup, api, mutation):
    client, runtime, _, alice, _ = api
    _, source, _, space, _, _, _, artifacts, _, _ = setup
    runtime.retrieval_service.allow_vector_imports = True
    body = import_body(source, space)
    if mutation == "checksum":
        body["items"][0]["vector_digest"] = "0" * 64
    elif mutation == "dimension":
        body["items"][0]["values"].pop()
    elif mutation == "duplicate":
        body["items"] *= 2
    elif mutation == "source":
        body["source_key"] = "missing-source"
    else:
        body["space_id"] = "missing-space"
    response = client.post(
        "/v1/retrieval/corpora/test/imports",
        json=body,
        headers={
            "Authorization": "Bearer " + alice,
        },
    )
    assert response.status_code in {409, 422}
    assert list(artifacts.root.iterdir()) == []


def test_vector_import_requires_explicit_operator_enablement(setup, api):
    client, _, _, alice, _ = api
    _, source, _, space, *_ = setup
    response = client.post(
        "/v1/retrieval/corpora/test/imports",
        json=import_body(source, space),
        headers={"Authorization": "Bearer " + alice},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "DISABLED_CAPABILITY"


def test_source_revocation_during_import_cannot_register_artifacts(setup, api, monkeypatch):
    client, runtime, _, alice, _ = api
    sources, source, _, space, _, lifecycle, _, artifacts, _, _ = setup
    runtime.retrieval_service.allow_vector_imports = True
    write = artifacts.write_imported

    def revoke_after_write(*args, **kwargs):
        result = write(*args, **kwargs)
        sources.revoked.add(source.key)
        return result

    monkeypatch.setattr(artifacts, "write_imported", revoke_after_write)
    response = client.post(
        "/v1/retrieval/corpora/test/imports",
        json=import_body(source, space),
        headers={"Authorization": "Bearer " + alice},
    )
    assert response.status_code == 409
    with lifecycle.registry.transaction("test") as tx:
        assert tx.page("test", "artifact") == []
        assert len(tx.page("test", "job")) == 1  # only the original unrelated fixture job


def test_shared_discovery_pages_hide_vectors_and_other_users_jobs(setup, api):
    client, _, _, alice, bob = api
    sources, source, recipe, space, _, lifecycle, _, _, _, pipeline = setup
    headers = {"Authorization": "Bearer " + alice}
    lifecycle.create_corpus("aaa")
    first = client.get("/v1/retrieval/corpora?limit=1", headers=headers).json()
    assert [row["id"] for row in first["items"]] == ["aaa"]
    assert first["next_after"] == "aaa"
    matching = client.get(
        "/v1/retrieval/corpora", params={"source_key": source.key}, headers=headers
    ).json()
    assert [row["id"] for row in matching["items"]] == ["test"]
    second = client.get("/v1/retrieval/corpora?limit=1&after=aaa", headers=headers).json()
    assert [row["id"] for row in second["items"]] == ["test"]
    assert second["next_after"] is None
    listed = client.get("/v1/retrieval/corpora/test/sources", headers=headers).json()
    assert listed["items"][0]["source_key"] == source.key
    submitted = client.post(
        "/v1/retrieval/corpora/test/jobs",
        headers=headers,
        json={
            "source_key": source.key,
            "space_id": space.id,
            "execution_setup_id": "setup",
            "idempotency_key": "alice-discovery",
        },
    ).json()
    pipeline.run("test", submitted["id"], recipe, space)
    mine = client.get("/v1/retrieval/corpora/test/jobs", headers=headers).json()
    assert [row["id"] for row in mine["items"]] == [submitted["id"]]
    others = client.get(
        "/v1/retrieval/corpora/test/jobs",
        headers={
            "Authorization": "Bearer " + bob,
        },
    ).json()
    assert others["items"] == []
    path = "/v1/retrieval/corpora/test/artifacts?source_key=" + source.key
    artifacts = client.get(path, headers=headers).json()
    assert artifacts["items"][0]["artifact_id"] == mine["items"][0]["artifact_ids"][0]
    assert artifacts["items"][0]["dimension"] == space.dimension
    assert all("values" not in item for item in artifacts["items"])
    assert artifacts["items"][0]["origin"] == "geonemo"
    sources.revoked.add(source.key)
    assert client.get(path, headers=headers).json()["items"] == []
    assert client.get("/v1/retrieval/corpora/test/sources", headers=headers).json()["items"] == []
    assert (
        client.get("/v1/retrieval/corpora/test/artifacts?limit=101", headers=headers).status_code
        == 422
    )
    assert (
        client.get("/v1/retrieval/corpora/restricted/artifacts", headers=headers).status_code == 403
    )


def test_discovery_sdk_uses_bounded_query_parameters(api):
    client, _, _, alice, _ = api

    def dispatch(request):
        response = client.request(request.method, str(request.url), headers=dict(request.headers))
        return httpx.Response(
            response.status_code, content=response.content, headers=dict(response.headers)
        )

    with httpx.Client(transport=httpx.MockTransport(dispatch)) as http:
        sdk = GeoNeMoClient("http://testserver", token=alice, client=http)
        assert sdk.retrieval.corpora(limit=1).items[0].id == "test"
        source = sdk.retrieval.sources("test").items[0]
        assert source.source.authority == "gkb"
        assert sdk.retrieval.jobs("test").items == []
        assert sdk.retrieval.artifacts("test", source_key=source.source_key).items == []


@pytest.mark.parametrize("maintained", [False, True])
@pytest.mark.parametrize("interrupted_kind", ["source", "outbox"])
def test_public_corpus_creation_rolls_back_membership_and_can_retry(
    setup, api, monkeypatch, maintained, interrupted_kind
):
    client, runtime, _, alice, _ = api
    sources, first, *_ = setup
    second = sources.add("gkb", "document-2", b"another authoritative source")
    registry = runtime.retrieval_service.lifecycle.registry
    put = registry.put
    writes = 0

    def interrupted(corpus_id, kind, key, value):
        nonlocal writes
        put(corpus_id, kind, key, value)
        if corpus_id == "atomic" and kind == interrupted_kind:
            writes += 1
            if writes == 2:
                raise OSError("interrupted initial capture")

    monkeypatch.setattr(registry, "put", interrupted)
    body = {
        "id": "atomic",
        "maintained": maintained,
        "sources": [asdict(first), asdict(second)],
    }
    headers = {"Authorization": "Bearer " + alice}
    with pytest.raises(OSError, match="interrupted initial capture"):
        client.post("/v1/retrieval/corpora", json=body, headers=headers)
    with registry.transaction("atomic") as tx:
        assert tx.get("atomic", "corpus", "atomic") is None
        assert tx.page("atomic", "source") == []
        assert tx.page("atomic", "outbox") == []
    monkeypatch.setattr(registry, "put", put)
    response = client.post("/v1/retrieval/corpora", json=body, headers=headers)
    assert response.status_code == 201
    assert response.json()["counts"]["sources"] == 2
    assert response.json()["revision"] == 1
    with registry.transaction("atomic") as tx:
        assert len(tx.page("atomic", "source")) == 2
        assert len(tx.page("atomic", "outbox")) == 2
    assert client.post("/v1/retrieval/corpora", json=body, headers=headers).status_code == 409


def test_search_timing_headers_cover_handled_auth_errors_without_exposing_request(api):
    client, _, profile, alice, _ = api
    payload = {
        "corpus_id": "restricted",
        "profile_id": profile.id,
        "queries": {profile.spaces[0]: {"kind": "vector", "values": [1.0]}},
    }
    for headers, status in [({}, 401), ({"Authorization": "Bearer " + alice}, 403)]:
        response = client.post("/v1/retrieval/search", json=payload, headers=headers)
        assert response.status_code == status
        stages = response.headers["server-timing"].split(", ")
        assert {part.split(";")[0] for part in stages} == {"api", "auth"}
        assert all(float(part.split("dur=")[1]) >= 0 for part in stages)
        assert len(response.headers["x-correlation-id"]) == 32
        assert alice not in response.headers["server-timing"]
        assert "restricted" not in response.headers["server-timing"]
    assert "server-timing" not in client.get("/v1/health/live").headers
