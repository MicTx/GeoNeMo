# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from geonemo.client import (
    ArtifactDraft,
    ArtifactQuery,
    GkbClient,
    KnowledgeArtifact,
    KnowledgeReader,
    KnowledgeSink,
    ProtocolError,
    Source,
)


def artifact() -> KnowledgeArtifact:
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id="gkb_01J00000000000000000000042",
            kind="observation",
            project_id="overlap-curation",
            title="Nine acquisitions overlap",
            summary="Independent acquisitions overlap this location.",
            source=Source("overlap-curator", "1"),
            created_at=datetime(2026, 7, 29, 12, tzinfo=UTC),
            confidence=1.0,
            finding="The catalog contains nine independently acquired footprints.",
            limitations=["Catalog geometry does not measure valid pixels."],
        )
    )


def receipt(item: KnowledgeArtifact, **updates) -> dict:
    value = {
        "artifact_id": item.artifact_id,
        "artifact_uri": f"gkb://artifact/{item.artifact_id}",
        "content_hash": item.content_hash,
        "durability": "committed",
        "projection_state": "pending",
        "event_sequence": 41,
        "duplicate": False,
        "warnings": ["projection is asynchronous"],
        "projections": {"artifact-search": {"status": "pending"}},
    }
    value.update(updates)
    return value


def test_gkb_client_contributes_exact_canonical_markdown_and_validates_receipt():
    item = artifact()
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json=receipt(item), request=request)

    client = GkbClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert isinstance(client, KnowledgeSink)
    result = client.contribute_artifact(item)

    assert result.artifact_id == item.artifact_id
    assert seen[0].url.path == "/v1/gkb/artifacts"
    assert seen[0].headers["Idempotency-Key"] == f"gkb-artifact:{item.content_hash}"
    assert json.loads(seen[0].content) == {"markdown": item.markdown}


def test_gkb_client_contribute_draft_preserves_explicit_replay_key():
    item = artifact()
    seen_key = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_key
        seen_key = request.headers["Idempotency-Key"]
        return httpx.Response(200, json=receipt(item, duplicate=True), request=request)

    client = GkbClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    draft = ArtifactDraft(
        kind="observation",
        title="Nine acquisitions overlap",
        summary="Independent acquisitions overlap this location.",
        source=Source("overlap-curator", "1"),
        confidence=1.0,
        finding="The catalog contains nine independently acquired footprints.",
        artifact_id=item.artifact_id,
        project_id="overlap-curation",
        created_at=datetime(2026, 7, 29, 12, tzinfo=UTC),
        limitations=["Catalog geometry does not measure valid pixels."],
    )
    result = client.contribute(draft, idempotency_key="skill-run:42")

    assert result.duplicate is True
    assert seen_key == "skill-run:42"


@pytest.mark.parametrize("field", ["artifact_id", "content_hash"])
def test_gkb_client_rejects_mismatched_commit_identity(field):
    item = artifact()
    response = receipt(item)
    response[field] = "gkb_01J00000000000000000000099" if field == "artifact_id" else "0" * 64

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json=response, request=request)

    client = GkbClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProtocolError, match=field):
        client.contribute_artifact(item)


def test_gkb_client_reads_exact_canonical_markdown():
    item = artifact()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/v1/gkb/artifacts/{item.artifact_id}"
        return httpx.Response(
            200,
            json={
                "artifact_id": item.artifact_id,
                "artifact_uri": f"gkb://artifact/{item.artifact_id}",
                "markdown": item.markdown,
                "content_hash": item.content_hash,
                "schema_version": item.schema_version,
                "metadata": item.metadata,
            },
            request=request,
        )

    client = GkbClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.get(item.artifact_id) == item


def test_gkb_client_returns_none_for_missing_artifact():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "missing"}, request=request)

    client = GkbClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.get("gkb_01J00000000000000000000042") is None


def test_gkb_client_queries_with_exact_markdown_hits():
    item = artifact()
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "access_path": "postgres_projection",
                "hits": [
                    {
                        "artifact_id": item.artifact_id,
                        "artifact_uri": f"gkb://artifact/{item.artifact_id}",
                        "markdown": item.markdown,
                        "metadata": item.metadata,
                        "score": 0.9,
                        "access_path": "postgres_projection",
                    }
                ],
            },
            request=request,
        )

    client = GkbClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert isinstance(client, KnowledgeReader)
    hits = client.search(
        ArtifactQuery(
            text="acquisitions",
            project_id="overlap-curation",
            when_from=datetime(2026, 7, 1, tzinfo=UTC),
            limit=5,
        )
    )

    assert [hit.artifact_id for hit in hits] == [item.artifact_id]
    assert seen == [
        {
            "ranking": "lexical",
            "text": "acquisitions",
            "project_id": "overlap-curation",
            "when_from": "2026-07-01T00:00:00Z",
            "limit": 5,
        }
    ]


def test_gkb_client_rejects_query_hit_with_invalid_canonical_markdown():
    item = artifact()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_path": "projection",
                "hits": [
                    {
                        "artifact_id": item.artifact_id,
                        "artifact_uri": f"gkb://artifact/{item.artifact_id}",
                        "markdown": "not canonical",
                        "metadata": item.metadata,
                    }
                ],
            },
            request=request,
        )

    client = GkbClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProtocolError, match="canonical Markdown"):
        client.query(ArtifactQuery())


def test_gkb_validate_uses_versioned_validation_route():
    item = artifact()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/gkb/artifacts/validate"
        assert json.loads(request.content) == {"markdown": item.markdown}
        return httpx.Response(
            200,
            json={
                "valid": True,
                "errors": [],
                "artifact_id": item.artifact_id,
                "content_hash": item.content_hash,
                "metadata": item.metadata,
                "extension_validation": [
                    {
                        "namespace": "future.example/v1",
                        "status": "unverified",
                        "message": "",
                    }
                ],
            },
            request=request,
        )

    client = GkbClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.validate(item)
    assert result.valid is True
    assert result.extension_validation[0].status == "unverified"
