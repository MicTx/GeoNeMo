# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime

from geonemo.client import (
    ArtifactDraft,
    CatalogBrowseRequest,
    CatalogRecord,
    FakeCatalogClient,
    FakeGkbClient,
    GkbSearchRequest,
    KnowledgeArtifact,
    Source,
)


def test_catalog_fake_supports_authoritative_console_browse_stats_and_fields() -> None:
    fake = FakeCatalogClient()
    fake.add_record(
        CatalogRecord(
            id="a",
            collection="imagery",
            metadata={"platform": "fixture"},
            acquired_at=datetime(2026, 8, 1, tzinfo=UTC),
        ),
    )
    fake.add_record(
        CatalogRecord(id="b", collection="imagery", metadata={"platform": "fixture"}),
    )
    page = fake.browse(CatalogBrowseRequest(collection="imagery", limit=1))
    assert page.total == 2
    assert page.next_cursor == "1"
    assert fake.get_record("imagery", "a") is not None
    stats = fake.collection_stats("imagery")
    assert stats.record_count == 2
    assert stats.acquired_min == datetime(2026, 8, 1, tzinfo=UTC)
    assert stats.acquired_max == stats.acquired_min
    assert fake.metadata_fields("imagery").items[0].name == "platform"


def test_gkb_fake_supports_projects_visualization_activity_and_cursor_search() -> None:
    artifact = KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id="gkb_01J00000000000000000000911",
            kind="observation",
            title="Fixture",
            summary="Console contract fixture.",
            source=Source("test", "1"),
            confidence=0.8,
            finding="A finding.",
            project_id="console",
            created_at=datetime(2026, 8, 1, tzinfo=UTC),
        )
    )
    fake = FakeGkbClient([artifact])
    assert fake.list_projects()[0].project_id == "console"
    assert fake.visualization("console").nodes[0].id == artifact.artifact_id
    assert fake.activity("console").items[0].content_hash == artifact.content_hash


def test_gkb_fake_keeps_created_and_valid_time_distinct_with_bidirectional_sort_pages() -> None:
    artifacts = [
        KnowledgeArtifact.from_draft(
            ArtifactDraft(
                artifact_id=f"gkb_01J0000000000000000000092{index}",
                kind="observation",
                title=f"Fixture {index}",
                summary="Console filter fixture.",
                source=Source("test", "1"),
                confidence=0.8,
                finding="A finding.",
                project_id="console",
                created_at=datetime(2026, 8, index, tzinfo=UTC),
                valid_time={"from": "2026-07-01T00:00:00Z", "to": "2026-07-31T00:00:00Z"},
            )
        )
        for index in (1, 2, 3)
    ]
    fake = FakeGkbClient(artifacts)
    request = GkbSearchRequest(
        project_id="console",
        created_from=datetime(2026, 8, 2, tzinfo=UTC),
        when_from=datetime(2026, 7, 15, tzinfo=UTC),
        when_to=datetime(2026, 7, 16, tzinfo=UTC),
        sort="created_asc",
        limit=1,
    )
    first = fake.structured_search_page(request)
    second = fake.structured_search_page(request.model_copy(update={"cursor": first.next_cursor}))

    assert first.hits[0].metadata["created_at"].startswith("2026-08-02")
    assert first.next_cursor is not None
    assert first.previous_cursor is None
    assert first.complete is True
    assert second.hits[0].metadata["created_at"].startswith("2026-08-03")
    assert second.previous_cursor == "0"
