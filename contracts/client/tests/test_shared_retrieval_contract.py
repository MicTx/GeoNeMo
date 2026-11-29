# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Similarity is explicit and separate from authoritative browse and ingest."""

import httpx
import pytest
from pydantic import ValidationError

from geonemo.client import ArtifactQuery, FakeCatalogClient, GeoNeMoClient
from geonemo.client.catalog import CatalogSearchRequest
from geonemo.client.retrieval import RetrievalSearch


def test_sdk_exposes_shared_retrieval_without_retired_backend_surfaces():
    with GeoNeMoClient("https://services.test", token="fixture") as client:
        for name in ("vector_search", "vector_sample", "vector_record", "vector_neighbors"):
            assert not hasattr(client.catalog, name)
            assert not hasattr(FakeCatalogClient(), name)
        assert not hasattr(client, "clay")
        assert not hasattr(client.embeddings, "index_collection")
        assert callable(client.catalog.search)
        assert callable(client.media.product_manifest)
        assert callable(client.embeddings.setups)
        assert callable(client.retrieval.search)
        assert callable(client.retrieval.artifact)


def test_browse_does_not_accept_hidden_semantic_or_vector_search():
    with pytest.raises(ValidationError):
        ArtifactQuery(text="coast", ranking="hybrid")
    with pytest.raises(ValidationError):
        CatalogSearchRequest(collection="imagery", vector=[1.0, 0.0])
    with pytest.raises(ValidationError):
        RetrievalSearch(queries={"space": {"kind": "text", "text": "coast"}})


def test_similarity_preserves_explicit_corpus_profile_spaces_and_freshness():
    seen = []

    def request(request):
        import json

        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "items": [],
                "profile_id": "profile",
                "manifest_id": "manifest",
                "snapshot_id": "snapshot",
                "historical": False,
                "membership_revision": 4,
                "source_watermark": "watermark",
                "coverage": {"eligible": 3, "searchable": 2},
                "partial": True,
                "truncated": False,
                "fusion": "reciprocal_rank_fusion",
            },
        )

    body = RetrievalSearch(
        corpus_id="coast",
        profile_id="profile",
        queries={"clay-space": {"kind": "vector", "values": [1.0, 0.0]}},
        require_current=True,
        limit=5,
    )
    with httpx.Client(transport=httpx.MockTransport(request)) as http:
        with GeoNeMoClient("https://services.test", token="fixture", client=http) as sdk:
            result = sdk.retrieval.search(body)
    assert seen == [("/v1/retrieval/search", body.model_dump(mode="json"))]
    assert result.partial and result.coverage == {"eligible": 3, "searchable": 2}
    assert result.manifest_id == "manifest" and result.source_watermark == "watermark"
