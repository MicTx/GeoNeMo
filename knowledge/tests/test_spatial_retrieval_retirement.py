# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog facts do not claim coverage from the retired vector runtime."""

from datetime import UTC, datetime

import pytest

from disposable_postgres import disposable_database
from geonemo.knowledge.spatial_catalog.base import SpatialPatch, SpatialRecord
from geonemo.knowledge.spatial_catalog.memory import MemorySpatialCatalog
from geonemo.knowledge.spatial_catalog.postgres import PostgresSpatialCatalog


@pytest.fixture
def postgres_store():
    with disposable_database("spatial_retirement_test_") as database:
        yield database


def test_memory_hides_legacy_metadata_and_rejects_retired_facets_even_when_empty():
    catalog = MemorySpatialCatalog(collection="fixture")
    with pytest.raises(ValueError, match="retired"):
        catalog.count({"vector_status": "ready"})
    with pytest.raises(ValueError, match="retired"):
        catalog.facet("vector_status")
    catalog.upsert_many(
        [
            SpatialRecord(
                source_id="one",
                collection="fixture",
                payload={"vector_status": "ready", "sensor": "fixture"},
            )
        ]
    )
    row = catalog.get_records(["one"])[0]
    assert "vector_status" not in row.payload
    assert row.payload["sensor"] == "fixture"
    assert not hasattr(catalog, "set_vector_status")
    with pytest.raises(ValueError, match="unsupported or derived"):
        SpatialPatch(
            collection="fixture",
            source_id="one",
            values={"vector_status": "ready"},
            present=frozenset({"vector_status"}),
        )


def test_postgres_read_preserves_factual_positions_and_hides_old_metadata():
    timestamp = datetime(2026, 10, 30, tzinfo=UTC)
    row = (
        "one",
        "/private/file",
        {"vector_status": "ready", "title": "retained"},
        None,
        "missing",
        None,
        0,
        "locator",
        "checksum",
        timestamp,
        timestamp,
        "scene",
        "platform",
        "sensor",
        "modality",
        "product",
        ["quality"],
        timestamp,
        timestamp,
    )
    hit = PostgresSpatialCatalog._row_hit(row)
    assert "vector_status" not in hit.payload
    assert hit.payload["source_locator"] == "locator"
    assert hit.payload["source_checksum"] == "checksum"
    assert hit.payload["acquired_start"] == timestamp
    assert hit.payload["scene_id"] == "scene"
    assert hit.payload["catalog_quality_flags"] == ["quality"]
    assert hit.payload["updated_at"] == timestamp


def test_existing_postgres_vector_column_is_retained_but_never_read_or_written(postgres_store):
    catalog = PostgresSpatialCatalog(postgres_store.dsn, collection="fixture")
    catalog.ensure_schema()
    with catalog._connect() as connection:
        columns = connection.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema='catalog' AND table_name='image_records'"
        ).fetchall()
        assert ("vector_status",) not in columns
        # Model an already installed historical column; only this disposable DB is changed.
        connection.execute(
            "ALTER TABLE catalog.image_records ADD COLUMN "
            "vector_status text NOT NULL DEFAULT 'historic-default'"
        )
    catalog.upsert_many(
        [SpatialRecord(source_id="one", collection="fixture", payload={"title": "before"})]
    )
    with catalog._connect() as connection:
        connection.execute(
            "UPDATE catalog.image_records SET vector_status='historic-retained', "
            "metadata=metadata || '{\"vector_status\":\"ready\"}'::jsonb WHERE source_id='one'"
        )
    assert "vector_status" not in catalog.get_records(["one"])[0].payload
    catalog.upsert_many(
        [
            SpatialRecord(
                source_id="one",
                collection="fixture",
                payload={"title": "after", "vector_status": "ready"},
            )
        ]
    )
    with catalog._connect() as connection:
        row = connection.execute(
            "SELECT vector_status, metadata FROM catalog.image_records "
            "WHERE collection='fixture' AND source_id='one'"
        ).fetchone()
    assert row[0] == "historic-retained"
    assert row[1]["title"] == "after" and "vector_status" not in row[1]
    assert "vector_status" not in catalog.get_records(["one"])[0].payload
