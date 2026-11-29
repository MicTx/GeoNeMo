# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline model contracts, private credential admission and projection isolation."""

from __future__ import annotations

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from geonemo.client.embedding import EmbeddingSelection
from geonemo.core.access.security import SCOPES, AccessService, Principal
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.config import Settings
from geonemo.core.parts import PartRegistry, environment_parts
from geonemo.knowledge.embedding_models import EmbeddingProfile, load_profiles
from geonemo.knowledge.embedding_service import EmbeddingService, OpenAITextAdapter
from geonemo.knowledge.inference_gateways import Gateway
from user_connections_fake import UserConnections


class Secrets:
    def __init__(self):
        self.values = {}
        self.reads = []

    def put(self, name, value):
        self.values[name] = value
        return name

    def get(self, reference):
        self.reads.append(reference)
        return self.values[reference]


# A multimodal embedding model for these tests: an OpenAI-compatible request with an input
# role and modality, as embedding packs send. Packs run the same tests with their real adapter
# by naming it in the test module's ``EMBEDDING_ADAPTER`` (the Nemotron pack does).
FIXTURE_ADAPTER = "fixture-vl"


class FixtureVisionAdapter:
    def body(self, profile, values, *, is_query, images):
        if is_query and images:
            raise HTTPException(422, "the fixture model accepts images as passages only")
        return {
            "model": profile.model_id,
            "input": values,
            "encoding_format": "float",
            "input_type": "query" if is_query else "passage",
            "modality": "image" if images else "text",
            "truncate": "END",
        }


def fixture_parts():
    """A parts registry that provides only the fixture model's adapter."""
    parts = PartRegistry()
    parts.add_embedding_adapter(FIXTURE_ADAPTER, FixtureVisionAdapter)
    return parts


def embedding_adapters():
    """The toolkit's adapter, the parts list's, and the fixture model's."""
    adapters = {"openai-text": OpenAITextAdapter(), FIXTURE_ADAPTER: FixtureVisionAdapter()}
    adapters.update(
        (name, factory()) for name, factory in environment_parts().embedding_adapters.items()
    )
    return adapters


def adapter_name(request):
    """The adapter of the fixture's profiles: ``EMBEDDING_ADAPTER`` of the test module."""
    return getattr(request.module, "EMBEDDING_ADAPTER", FIXTURE_ADAPTER)


def profile(**changes):
    return EmbeddingProfile.model_validate(
        {
            "id": "demo",
            "name": "Demo",
            "model_id": "provider/model",
            "model_identity": "canonical/model",
            "model_revision": "1",
            "preprocessing_revision": "1",
            "dimension": 3,
            "input_types": ["text", "image"],
            "adapter": FIXTURE_ADAPTER,
            "gateway_id": "remote",
            **changes,
        }
    )


def test_profile_file_loads_multiple_independent_model_contracts(tmp_path, system):
    import yaml

    configured = [
        profile(id="images", input_types=["image"], distance="dot"),
        profile(id="text", input_types=["text"], distance="euclid"),
    ]
    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump({"profiles": [item.model_dump() for item in configured]}))
    assert load_profiles(path) == configured
    service = EmbeddingService.from_file(system.inference, path, parts=fixture_parts())
    assert list(service.profiles.values()) == configured


def test_profile_adapters_come_only_from_the_parts_list(tmp_path, system, monkeypatch):
    # An installed package cannot add an adapter: the parts list decides them (R4).
    import yaml

    installed = tmp_path / "site" / "rogue-1.0.dist-info"
    installed.mkdir(parents=True)
    (installed / "METADATA").write_text("Metadata-Version: 2.1\nName: rogue\nVersion: 1.0\n")
    (installed / "entry_points.txt").write_text(
        "[geonemo_services.embedding_adapters]\nrogue = rogue_adapter:factory\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump({"profiles": [profile().model_dump()]}))
    parts = PartRegistry()
    parts.add_embedding_adapter(FIXTURE_ADAPTER, object)
    service = EmbeddingService.from_file(system.inference, path, parts=parts)
    assert set(service.adapters) == {"openai-text", FIXTURE_ADAPTER}


@pytest.mark.parametrize(
    "changes",
    [
        {"dimension": 0},
        {"input_types": ["text", "text"]},
        {"gateway_id": None, "service_credential_env": "GEONEMO_MODEL_KEY"},
    ],
)
def test_profile_file_preserves_individual_model_validation(tmp_path, changes):
    import yaml

    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump({"profiles": [{**profile().model_dump(), **changes}]}))
    with pytest.raises(ValueError):
        load_profiles(path)


def test_profile_file_rejects_duplicate_identifiers(tmp_path):
    import yaml

    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump({"profiles": [profile().model_dump()] * 2}))
    with pytest.raises(ValueError, match="duplicate embedding profile"):
        load_profiles(path)


def user_connections(request):
    """The user-connections service to test with: the toolkit's fake, unless the requesting
    test module names another in ``USER_CONNECTIONS`` (the agent service's tests do)."""
    return getattr(request.module, "USER_CONNECTIONS", UserConnections)


@pytest.fixture
def system(request):
    # A poisoned legacy global key must never influence provider admission.
    settings = Settings(_env_file=None, embedding_api_key="forbidden-global-key")
    store, secrets, requests = MemoryAccessStore(), Secrets(), []
    access = AccessService(settings, store)
    gateways = [
        Gateway(id="remote", name="Remote", base_url="https://provider.test/v1"),
        Gateway(
            id="local",
            name="Local fixture",
            base_url="http://fixture:8400/v1",
            authentication="none",
        ),
    ]
    inference = user_connections(request)(access, secrets, gateways)

    def handler(request):
        requests.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [1, 2, 3]} for index in range(len(body["input"]))
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = adapter_name(request)
    embedding = EmbeddingService(
        inference,
        [profile(adapter=adapter), profile(id="local", gateway_id="local", adapter=adapter)],
        client=client,
        adapters=embedding_adapters(),
    )
    alice, bob = [Principal(name, frozenset(SCOPES)) for name in ("alice", "bob")]
    return SimpleNamespace(
        settings=settings,
        store=store,
        secrets=secrets,
        requests=requests,
        inference=inference,
        embedding=embedding,
        adapter=adapter,
        alice=alice,
        bob=bob,
    )


def connection(s, owner=None, key="owned-key"):
    return s.inference.create(owner or s.alice, "remote", "Owned", key)["id"]


def test_spaces_depend_on_model_contract_not_gateway_alias_or_credentials():
    original = profile()
    assert (
        original.space_id == profile(model_id="new-provider-alias", gateway_id="another").space_id
    )
    assert original.space_id != profile(model_revision="2").space_id
    assert original.space_id != profile(preprocessing_revision="2").space_id
    assert original.space_id != profile(model_identity="other/model").space_id
    assert original.space_id != profile(dimension=4).space_id


def test_missing_connection_never_falls_back_and_local_no_auth_is_explicit(system):
    assert system.embedding.snapshot(system.alice) is None
    with pytest.raises(HTTPException, match="409"):
        system.embedding.resolve(system.alice)
    with pytest.raises(HTTPException, match="409"):
        system.embedding.resolve(system.alice, {"profile_id": "demo"})
    system.embedding.client.headers["Authorization"] = "Bearer forbidden-global-key"
    local = system.embedding.resolve(system.alice, {"profile_id": "local"})
    assert local.embed_text(["fixture"]) == [[1.0, 2.0, 3.0]]
    assert "authorization" not in system.requests[-1].headers
    assert not system.secrets.reads


def test_caller_credentials_body_and_image_inputs_are_isolated(system):
    selections = [
        EmbeddingSelection(profile_id="demo", connection_id=connection(system, owner, key))
        for owner, key in [(system.alice, "alice-key"), (system.bob, "bob-key")]
    ]
    bounds = [
        system.embedding.resolve(owner, selection)
        for owner, selection in zip((system.alice, system.bob), selections, strict=True)
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(
            executor.map(
                lambda bound: bound.embed_text([bound.principal.user_id], is_query=True), bounds
            )
        )
    observed = {
        json.loads(request.content)["input"][0]: request.headers["authorization"]
        for request in system.requests
    }
    assert observed == {"alice": "Bearer alice-key", "bob": "Bearer bob-key"}
    image = "data:image/jpeg;base64," + base64.b64encode(b"fixture-image").decode()
    bounds[0].embed_images([image])
    assert json.loads(system.requests[-1].content) == {
        "model": "provider/model",
        "input": [image],
        "input_type": "passage",
        "modality": "image",
        "truncate": "END",
        "encoding_format": "float",
    }
    assert all("forbidden-global-key" not in str(request.headers) for request in system.requests)
    with pytest.raises(HTTPException, match="404"):
        system.embedding.resolve(system.bob, selections[0])


def test_invocation_rechecks_rotation_disable_and_workload_override(system):
    identifier = connection(system)
    selection = EmbeddingSelection(profile_id="demo", connection_id=identifier)
    bound = system.embedding.resolve(system.alice, selection)
    system.inference.rotate(system.alice, identifier, "new-key")
    with pytest.raises(HTTPException, match="409"):
        bound.embed_text(["must not send"])
    assert not system.requests
    bound = system.embedding.resolve(system.alice, selection)
    bound.embed_text(["new binding"])
    assert system.requests[-1].headers["authorization"] == "Bearer new-key"
    row = system.store.get("connection", identifier)
    row["disabled"] = True
    system.store.put("connection", identifier, row)
    with pytest.raises(HTTPException, match="409"):
        bound.embed_text(["must not send"])
    assert len(system.requests) == 1
    with pytest.raises(HTTPException, match="403"):
        system.embedding.resolve(system.alice, {"profile_id": "local"}, binding=bound.binding)


@pytest.mark.parametrize(
    "data",
    [
        [{"index": 0, "embedding": [1, 2, 3]}, {"index": 0, "embedding": [1, 2, 3]}],
        [{"index": 0, "embedding": [1, 2]}],
        [{"index": 0, "embedding": [1, "2", 3]}],
        [{"index": True, "embedding": [1, 2, 3]}],
    ],
)
def test_bad_vectors_and_duplicate_indices_are_rejected(system, data):
    system.embedding.client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"data": data}))
    )
    bound = system.embedding.resolve(
        system.alice, {"profile_id": "demo", "connection_id": connection(system)}
    )
    with pytest.raises(HTTPException, match="502"):
        bound.embed_text(["one", "two"] if len(data) == 2 else ["one"])


@pytest.mark.parametrize(
    "status,expected", [(401, 401), (403, 403), (429, 429), (500, 502), (302, 502)]
)
def test_failures_are_sanitized_without_retry_or_fallback(system, status, expected):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            status,
            text="owned-key provider sensitive response",
            headers={"location": "https://another-provider.test"},
        )

    system.embedding.client = httpx.Client(transport=httpx.MockTransport(handler))
    bound = system.embedding.resolve(
        system.alice, {"profile_id": "demo", "connection_id": connection(system)}
    )
    with pytest.raises(HTTPException) as error:
        bound.embed_text(["one"])
    assert error.value.status_code == expected
    assert "owned-key" not in error.value.detail
    assert len(calls) == 1


def test_injected_client_auth_and_cookies_cannot_supply_global_credentials(system):
    observed = []

    def handle(request):
        observed.append(request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2, 3]}]})

    system.embedding.client = httpx.Client(
        auth=httpx.BasicAuth("service-owned", "poison-global"),
        cookies={"provider_session": "poison-cookie"},
        headers={"X-API-Key": "poison-api-key", "Proxy-Authorization": "poison-proxy"},
        transport=httpx.MockTransport(handle),
    )
    system.embedding.resolve(system.alice, {"profile_id": "local"}).embed_text(["local"])
    assert "authorization" not in observed[-1].headers
    assert not any(
        key in observed[-1].headers for key in ("cookie", "x-api-key", "proxy-authorization")
    )
    system.embedding.resolve(
        system.alice, {"profile_id": "demo", "connection_id": connection(system)}
    ).embed_text(["remote"])
    assert observed[-1].headers["authorization"] == "Bearer owned-key"
    assert "poison" not in str(observed[-1].headers)


def test_no_auth_gateway_rejects_incompatible_protocol_without_provider_call(system, request):
    other = Gateway(
        id="other",
        name="Other",
        base_url="http://fixture/v1",
        protocol="other-protocol",
        authentication="none",
    )
    inference = user_connections(request)(
        system.inference.access,
        system.secrets,
        [other],
        adapters={"other-protocol": SimpleNamespace()},
    )
    service = EmbeddingService(
        inference,
        [profile(id="other", gateway_id="other", adapter=system.adapter)],
        client=system.embedding.client,
        adapters=embedding_adapters(),
    )
    with pytest.raises(HTTPException) as error:
        service.resolve(system.alice, {"profile_id": "other"})
    assert error.value.status_code == 422
    assert not system.requests and not system.secrets.reads
