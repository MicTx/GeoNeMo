# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public retirement boundaries retain authoritative data and explicit retrieval."""

import hashlib
from types import SimpleNamespace as N

import pytest
from PIL import Image

from geonemo.client import CatalogIngestRequest, CatalogRecordDraft
from geonemo.client.gkb import ArtifactQuery
from geonemo.core.api.health import _retrieval_probe, runtime_service_probes
from geonemo.core.config import Settings
from geonemo.core.parts import PartRegistry
from test_api_contract import service_clients as service_clients


def test_only_shared_similarity_routes_and_client_are_available(service_clients):
    http, sdk, _ = service_clients
    routes = http.get("/openapi.json").json()["paths"]
    assert "/v1/retrieval/search" in routes
    assert "/v1/retrieval/corpora/{corpus_id}/jobs" in routes
    for prefix in ("/v1/vector", "/v1/embeddings/clay", "/v1/embedding-jobs"):
        assert not any(path.startswith(prefix) for path in routes)
    assert "/v1/catalog/embeddings" not in routes
    assert not hasattr(sdk, "clay")
    assert not hasattr(sdk.catalog, "vector_search")
    assert not hasattr(sdk.embeddings, "start_collection")
    capabilities = {row.name for row in sdk.discover().capabilities}
    assert "retrieval" in capabilities and "vector" not in capabilities


def test_catalog_ingest_and_literal_search_never_invoke_a_provider(service_clients):
    http, sdk, _ = service_clients
    runtime = http.app.state.runtime

    def forbidden(*args, **kwargs):
        pytest.fail("authoritative metadata operations must not invoke a model")

    runtime.embedding_service = N(resolve=forbidden, snapshot=forbidden)
    receipt = sdk.catalog.ingest(
        CatalogIngestRequest(
            collection="imagery",
            records=(
                CatalogRecordDraft(id="literal", text="Port_100% observation"),
                CatalogRecordDraft(id="other", text="PortX1000 observation"),
            ),
        )
    )
    assert receipt.persisted == 2 and receipt.warnings == ()
    response = http.post(
        "/v1/catalog/search-page",
        json={
            "collection": "imagery",
            "text": "PORT_100%",
        },
    )
    assert response.status_code == 200, response.text
    assert [item["id"] for item in response.json()["items"]] == ["literal"]
    record = runtime.spatial_catalog.get_records(["literal"])[0]
    assert "vector_status" not in record.payload


@pytest.mark.parametrize(
    "extra", [{"vector": [1.0]}, {"vector_policy": "auto"}, {"embedding_model": "old-model"}]
)
def test_retired_ingest_inputs_fail_before_persistence(service_clients, extra):
    http, _, _ = service_clients
    record = {"id": "rejected"}
    body = {"collection": "imagery", "records": [record]}
    if "vector" in extra:
        record.update(extra)
    else:
        body.update(extra)
    assert (
        http.post(
            "/v1/catalog/ingest", json=body, headers={"Idempotency-Key": "retired-input"}
        ).status_code
        == 422
    )
    assert http.app.state.runtime.spatial_catalog.get_records(["rejected"]) == []


def test_gkb_lexical_contract_does_not_accept_hidden_hybrid_execution():
    assert ArtifactQuery(text="coastal change").ranking == "lexical"
    with pytest.raises(ValueError):
        ArtifactQuery(text="coastal change", ranking="hybrid")


def test_retrieval_health_performs_a_bounded_backend_request():
    calls = []
    runtime = N(
        retrieval_host=object(),
        _retrieval_client=N(list_collections=lambda **kwargs: calls.append(kwargs)),
    )
    state, _ = _retrieval_probe(runtime)
    assert state.value == "ready" and calls == [{"timeout": 5}]
    runtime._retrieval_client = None
    assert _retrieval_probe(runtime)[0].value == "failed"


def test_unconfigured_retrieval_health_reports_only_current_service_probes():
    # The toolkit's own probes; each part adds its own (core's part tests list them).
    runtime = N(settings=Settings(_env_file=None), retrieval_host=None, parts=PartRegistry())
    probes = runtime_service_probes(runtime)
    assert {probe.service_id for probe in probes} == {
        "geonemo-services-api",
        "services-mcp",
        "telemetry-postgres",
        "gkb-postgres",
        "gkb-writer-set",
        "catalog-postgres",
        "embedding-retrieval",
        "retrieval-worker",
        "gkb-projection-worker",
        "gkb-maintenance",
        "health-monitor",
        "phoenix",
    }
    assert (
        next(probe for probe in probes if probe.service_id == "embedding-retrieval").enabled
        is False
    )


def test_directory_media_is_a_verified_shared_retrieval_source_without_provider(service_clients):
    from geonemo.knowledge.directory_ingest import discover_media
    from geonemo.knowledge.embedding_retrieval.catalog import CatalogProducts
    from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError

    http, _, _ = service_clients
    runtime = http.app.state.runtime
    root = runtime.settings.media_roots[0]
    incoming = root / "retrieval-incoming"
    incoming.mkdir()
    path = incoming / "scene.png"
    Image.new("RGB", (4, 3), "green").save(path)
    original = path.read_bytes()
    runtime.settings.media_gateway_enabled = True

    def forbidden(*args, **kwargs):
        pytest.fail("directory registration must not invoke an embedding provider")

    runtime.embedding_service = N(resolve=forbidden, snapshot=forbidden)
    response = http.post(
        "/v1/catalog/ingest-directory",
        json={"path": "retrieval-incoming", "replace_existing": False},
    )
    assert response.status_code == 200 and '"upserted": 1' in response.text
    record_id = discover_media(incoming, root, limit=1)[0].record_id
    authority = CatalogProducts(runtime, allowed=lambda *_args: True)
    source = authority.source(runtime.settings.catalog_collection, record_id)
    assert source.revision == hashlib.sha256(original).hexdigest()
    assert source.media_type == "image/png"
    assert authority.read(source, max_bytes=len(original)) == original
    # A filesystem edit without a newly registered catalog revision must not silently
    # become a new scientific input under the captured source identity.
    Image.new("RGB", (4, 3), "blue").save(path)
    with pytest.raises(RetrievalError) as error:
        authority.read(source, max_bytes=1024)
    assert error.value.code == "UNVERIFIED_SOURCE"
    with pytest.raises(RetrievalError) as error:
        authority.read(source, max_bytes=1)
    assert error.value.code == "BUDGET_EXHAUSTED"


def test_catalog_source_rechecks_revision_and_access_after_content_read():
    from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
    from geonemo.knowledge.embedding_retrieval.sources import CatalogSources

    content, allowed = b"verified source", [True]
    row = N(id="source", payload={"source_checksum": hashlib.sha256(content).hexdigest()})
    authority = CatalogSources(
        lambda _: N(get_records=lambda _: [row]),
        allowed=lambda *_: allowed[0],
        read_content=lambda *_args, **_kwargs: content,
    )
    source = authority.source("images", row.id)

    def revoke(*_args, **_kwargs):
        allowed[0] = False
        return content

    authority.read_content = revoke
    with pytest.raises(RetrievalError) as error:
        authority.read(source, max_bytes=1024)
    assert error.value.code == "SOURCE_UNAVAILABLE"
    allowed[0] = True

    def revise(*_args, **_kwargs):
        row.payload["source_checksum"] = "0" * 64
        return content

    authority.read_content = revise
    with pytest.raises(RetrievalError) as error:
        authority.read(source, max_bytes=1024)
    assert error.value.code == "STALE_SOURCE"
