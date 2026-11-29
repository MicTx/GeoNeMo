# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieval query options use the transport's separate query parameter channel."""

import httpx

from geonemo.client import GeoNeMoClient


def test_original_vector_currentness_is_sent_as_a_query_parameter():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "artifact_id": "artifact-1",
                "representation_id": "representation-1",
                "source": {
                    "authority": "catalog",
                    "source_id": "scene-1",
                    "revision": "revision-1",
                    "media_type": "image/jpeg",
                },
                "recipe_id": "recipe-1",
                "space_id": "space-1",
                "locator": {},
                "vector_digest": "a" * 64,
                "dtype": "float32",
                "values": [1.0, 2.0],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        with GeoNeMoClient("https://services.test", token="owner", client=http) as client:
            original = client.retrieval.artifact("corpus", "artifact-1")
            assert (
                client.retrieval.artifact("corpus", "artifact-1", require_current=True) == original
            )
    assert seen[0].url.query == b""
    assert seen[1].url.query == b"require_current=true"
    assert all(r.url.path == "/v1/retrieval/corpora/corpus/artifacts/artifact-1" for r in seen)


def test_prepared_submission_preserves_the_explicit_producer_contract():
    import base64
    import hashlib
    import json

    from geonemo.client.retrieval import PreparedImportCreate

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            202,
            json={
                "id": "job",
                "corpus_id": "corpus",
                "state": "queued",
                "stage": "queued",
            },
        )

    content = b"validated producer input"
    body = PreparedImportCreate(
        source_key="source",
        space_id="space",
        recipe_id="recipe",
        execution_setup_id="owner-setup",
        idempotency_key="intent",
        producer="example",
        producer_revision="a" * 40,
        items=[
            {
                "locator_json": '{"member":0}',
                "schema_id": "text/utf8-v1",
                "content_digest": hashlib.sha256(content).hexdigest(),
                "content_base64": base64.b64encode(content).decode(),
            }
        ],
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        sdk = GeoNeMoClient("https://services.test", token="owner", client=http)
        assert sdk.retrieval.submit_prepared("corpus", body).state == "queued"
    assert seen[0].url.path == "/v1/retrieval/corpora/corpus/prepared-inputs"
    assert json.loads(seen[0].content) == body.model_dump()


def test_prepared_contract_rejects_invalid_encodings_and_aggregate_overruns():
    import base64

    import pytest

    from geonemo.client.retrieval import PreparedImportCreate, PreparedMember

    member = {
        "locator_json": "{}",
        "schema_id": "tensor/v1",
        "content_digest": "a" * 64,
        "content_base64": base64.b64encode(b"x" * (8 * 1024 * 1024)).decode(),
    }
    with pytest.raises(ValueError):
        PreparedMember(**(member | {"content_base64": "not-base64!"}))
    with pytest.raises(ValueError, match="aggregate"):
        PreparedImportCreate(
            source_key="source",
            space_id="space",
            recipe_id="recipe",
            execution_setup_id="owner-setup",
            idempotency_key="intent",
            producer="example",
            producer_revision="a" * 40,
            items=[member] * 3,
        )
