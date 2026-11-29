# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError

from geonemo.client import (
    ArtifactDraft,
    ArtifactQuery,
    CatalogFacetRequest,
    CatalogIngestRequest,
    CatalogRecordBatchRequest,
    CatalogRecordDraft,
    CatalogSearchRequest,
    ConflictError,
    FakeCatalogClient,
    FakeGeoNeMoClient,
    FakeGkbClient,
    FakeStatusClient,
    GeoNeMoClient,
    Incident,
    IncidentQuery,
    KnowledgeArtifact,
    ProbeState,
    ServiceEndpoints,
    ServiceStatus,
    Source,
    StatusHistoryQuery,
    StatusObservation,
)
from geonemo.client.catalog_scan import CatalogScanRequest
from geonemo.client.errors import ServicesNotFoundError

NOW = datetime(2026, 8, 15, 12, tzinfo=UTC)


def make_artifact(
    *,
    artifact_id: str = "gkb_01J00000000000000000000042",
    finding: str = "Nine acquisitions overlap the selected location.",
) -> KnowledgeArtifact:
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id=artifact_id,
            kind="observation",
            project_id="overlap-curation",
            title="Overlapping acquisitions",
            summary="Independent acquisitions overlap this location.",
            source=Source("overlap-curator", "1"),
            created_at=NOW,
            confidence=1.0,
            finding=finding,
            limitations=["Catalog geometry does not measure valid pixels."],
            geometry={"type": "Point", "coordinates": [10.0, 20.0]},
        )
    )


def test_aggregate_client_discovers_non_secret_versioned_endpoints():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "service": "geonemo-services",
                "api_version": "v1",
                "server_version": "0.1.0",
                "trusted_network": True,
                "endpoints": {
                    "api": "/v1",
                    "phoenix": "http://phoenix:6006",
                    "otlp": "http://phoenix:6006/v1/traces",
                },
                "generated_at": NOW.isoformat(),
                "capabilities": [
                    {
                        "name": "gkb",
                        "version": "v1",
                        "available": True,
                        "routes": ["/v1/gkb"],
                    }
                ],
            },
            request=request,
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = GeoNeMoClient(
        "https://services.example.test",
        project_id="contract-project",
        token="trusted-network-token",
        client=http_client,
    )
    discovery = client.discover()

    assert discovery.server_version == "0.1.0"
    assert discovery.trusted_network is True
    assert discovery.endpoints.api == "/v1"
    assert discovery.capabilities[0].name == "gkb"
    assert seen[0].url.path == "/v1/discovery"
    assert seen[0].headers["Authorization"] == "Bearer trusted-network-token"
    assert seen[0].headers["X-GeoNemo-Project-ID"] == "contract-project"
    assert client.project_id == "contract-project"
    assert client.gkb.base_url == client.catalog.base_url == client.status.base_url
    client.close()
    assert not http_client.is_closed


def test_discovery_endpoints_reject_embedded_credentials_or_query_secrets():
    with pytest.raises(ValidationError, match="credentials"):
        ServiceEndpoints(phoenix="https://user:secret@phoenix.example.test")
    with pytest.raises(ValidationError, match="query"):
        ServiceEndpoints(otlp="https://collector.example.test/v1/traces?token=secret")


def test_fake_gkb_preserves_idempotent_replay_and_identity_conflicts():
    item = make_artifact()
    fake = FakeGkbClient()

    first = fake.contribute_artifact(item, idempotency_key="run:42")
    replay = fake.contribute_artifact(item, idempotency_key="run:42")

    assert first.duplicate is False
    assert replay.duplicate is True
    assert first.artifact_id == replay.artifact_id
    assert fake.get(item.artifact_id) == item

    conflicting = make_artifact(finding="Different canonical content.")
    with pytest.raises(ConflictError, match="idempotency"):
        fake.contribute_artifact(conflicting, idempotency_key="run:42")
    with pytest.raises(ConflictError, match="canonical bytes"):
        fake.contribute_artifact(conflicting, idempotency_key="run:43")


def test_fake_gkb_queries_canonical_artifacts_by_text_project_space_and_time():
    item = make_artifact()
    fake = FakeGkbClient([item])

    response = fake.query(
        ArtifactQuery(
            text="nine acquisitions",
            project_id="overlap-curation",
            bbox=(9.0, 19.0, 11.0, 21.0),
            when_from=NOW - timedelta(hours=1),
            when_to=NOW + timedelta(hours=1),
        )
    )
    assert response.access_path == "fake_canonical"
    assert response.hits[0].markdown == item.markdown
    assert fake.query(ArtifactQuery(text="not present")).hits == ()


def test_fake_catalog_exercises_authoritative_ingest_search_facets_and_batch():
    fake = FakeCatalogClient()
    request = CatalogIngestRequest(
        collection="imagery",
        records=(
            CatalogRecordDraft(
                id="scene-1",
                source_uri="s3://imagery/scene-1.tif",
                text="Coastal multispectral scene",
                metadata={"sensor": "Sensor-A", "nested": {"season": "summer"}},
                geometry={"type": "Point", "coordinates": [10.0, 20.0]},
                acquired_at=NOW,
            ),
            CatalogRecordDraft(
                id="scene-2",
                text="Inland scene",
                metadata={"sensor": "Sensor-B"},
                acquired_at=NOW,
            ),
        ),
    )
    first = fake.ingest(request, idempotency_key="import:1")
    replay = fake.ingest(request, idempotency_key="import:1")

    assert first.persisted == 2
    assert replay.duplicate is True
    assert replay.persisted == first.persisted
    assert replay.record_ids == first.record_ids
    assert fake.list_collections()[0].record_count == 2
    search = fake.search_page(
        CatalogSearchRequest(
            collection="imagery",
            text="coastal",
            filters={"sensor": "Sensor-A"},
            bbox=(9.0, 19.0, 11.0, 21.0),
        )
    )
    assert [hit.id for hit in search.items] == ["scene-1"]
    assert search.total == 1
    assert search.next_cursor is None
    facets = fake.facets(
        CatalogFacetRequest(
            collection="imagery",
            fields=("sensor", "nested.season"),
        )
    )
    assert facets.matched == 2
    assert {value.value: value.count for value in facets.facets["sensor"]} == {
        "Sensor-B": 1,
        "Sensor-A": 1,
    }
    assert facets.coverage["nested.season"] == 0.5
    records = fake.get_records(
        CatalogRecordBatchRequest(collection="imagery", ids=("scene-1", "missing"))
    )
    assert [item.id for item in records.items] == ["scene-1"]
    assert records.missing_ids == ("missing",)


def test_fake_catalog_scan_pages_in_id_order_with_exact_filters():
    fake = FakeCatalogClient()
    fake.ingest(
        CatalogIngestRequest(
            collection="imagery",
            records=tuple(
                CatalogRecordDraft(
                    id=f"scene-{index}",
                    text="scene",
                    metadata={"sensor": "Sensor-A" if index != 2 else "Sensor-B"},
                )
                for index in (3, 1, 2, 4)
            ),
        )
    )
    seen, cursor = [], None
    while True:
        page = fake.scan(
            CatalogScanRequest(
                collection="imagery", cursor=cursor, limit=2, filters={"sensor": "Sensor-A"}
            )
        )
        seen.extend(record.id for record in page.items)
        cursor = page.next_cursor
        if cursor is None:
            break
    assert seen == ["scene-1", "scene-3", "scene-4"]
    with pytest.raises(ServicesNotFoundError):
        fake.scan(CatalogScanRequest(collection="missing"))


def test_fake_status_and_aggregate_client_are_route_independent():
    observation = StatusObservation(
        service_id="gkb-projection",
        state="degraded",
        observed_at=NOW,
        latency_ms=12,
    )
    incident = Incident(
        incident_id="inc-gkb-1",
        service_id="gkb-projection",
        opened_at=NOW,
        detected_at=NOW,
        current_state="degraded",
        worst_state="failed",
        status="open",
    )
    status = FakeStatusClient(
        status=ProbeState.DEGRADED,
        now=NOW,
        services=(
            ServiceStatus(
                service_id="gkb-projection",
                display_name="GKB projection",
                state="degraded",
            ),
        ),
        observations=(observation,),
        incidents=(incident,),
    )
    aggregate = FakeGeoNeMoClient(project_id="contract-project", status=status)

    assert aggregate.discover().trusted_network is True
    assert aggregate.project_id == "contract-project"
    assert aggregate.status.readiness().ready is False
    assert aggregate.status.summary(window="30d").window == "30d"
    assert aggregate.status.history("gkb-projection", StatusHistoryQuery(limit=1)).items == (
        observation,
    )
    assert aggregate.status.incidents(IncidentQuery(service_id="gkb-projection")).items == (
        incident,
    )
