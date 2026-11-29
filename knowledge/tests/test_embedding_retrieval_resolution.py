# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative source discovery closes the public discovery-to-submission path."""

from dataclasses import replace

import httpx
import pytest

from geonemo.client import GeoNeMoClient
from geonemo.client.retrieval import CorpusCreate, SourceResolve
from mcp_fixtures import catalog as skills_fixture
from test_embedding_retrieval_api import api as api_fixture
from test_embedding_retrieval_api import setup as setup_fixture
from test_embedding_retrieval_catalog import catalog_product as product_fixture

api, setup, catalog_product, catalog = api_fixture, setup_fixture, product_fixture, skills_fixture


def sdk_for(client, token):
    def dispatch(request):
        response = client.request(
            request.method, str(request.url), headers=dict(request.headers), content=request.content
        )
        return httpx.Response(
            response.status_code, content=response.content, headers=dict(response.headers)
        )

    return GeoNeMoClient(
        "http://testserver",
        token=token,
        client=httpx.Client(transport=httpx.MockTransport(dispatch)),
    )


def test_resolve_safe_from_public_ids_then_create_corpus_without_private_metadata(
    api, catalog_product
):
    client, runtime, _, alice, _ = api
    products, record, _, allowed = catalog_product
    runtime.retrieval_service.reader.sources["catalog"] = products
    source = products.source("images", record.id)
    request = SourceResolve(authority="catalog", collection="images", source_id=record.id)
    # Resolution is a read: neither execution grants nor source payload reads are needed.
    runtime.retrieval_service.execution_grant = lambda *_: pytest.fail("unexpected model grant")
    products.read_content = lambda *_: pytest.fail("unexpected payload read")
    read_token, _ = runtime.access.issue("alice", ["services:read"], runtime.access.api_resource)
    with sdk_for(client, read_token) as reader:
        resolved = reader.retrieval.resolve_source(request)
    assert resolved.source_key == source.key and resolved.source.revision == source.revision
    assert "private-root" not in resolved.model_dump_json()
    with sdk_for(client, alice) as sdk:
        created = sdk.retrieval.create_corpus(
            CorpusCreate(id="resolved", sources=[resolved.source])
        )
    assert created.counts["sources"] == 1
    with runtime.retrieval_service.lifecycle.registry.transaction("resolved") as tx:
        assert (
            tx.get("resolved", "source", resolved.source_key)["source"]["revision"]
            == source.revision
        )
    url = "/v1/retrieval/sources/resolve"
    assert client.post(url, json=request.model_dump()).status_code == 401
    allowed[0] = False
    assert (
        client.post(
            url, json=request.model_dump(), headers={"Authorization": "Bearer " + alice}
        ).status_code
        == 404
    )


def test_resolution_rechecks_authority_before_returning_descriptor(api, catalog_product):
    client, runtime, _, alice, _ = api
    products, record, _, _ = catalog_product
    runtime.retrieval_service.reader.sources["catalog"] = products
    original = products.source("images", record.id)
    products.source = lambda *_: replace(original, revision="0" * 64)
    response = client.post(
        "/v1/retrieval/sources/resolve",
        headers={"Authorization": "Bearer " + alice},
        json={"authority": "catalog", "collection": "images", "source_id": record.id},
    )
    assert response.status_code == 404
