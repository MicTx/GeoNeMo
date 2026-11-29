# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.sources import CatalogLayerAdapter, GkbLayerAdapter
from geonemo.knowledge.spatial_catalog.types import SearchHit
from test_collection_layer_storage import ALICE, composed
from test_gkb_core import _artifact


def test_read_only_gkb_fixture_preserves_exact_markdown_without_canonical_mutation():
    # Construct bytes only: no repository, sink, publication or canonical-root write.
    artifact = _artifact()
    runtime = SimpleNamespace(
        knowledge_reader=SimpleNamespace(
            get=lambda key: artifact if key == artifact.artifact_id else None
        )
    )
    _, _, layer = composed()
    layer = layer.model_copy(
        update={
            "authority": "gkb",
            "extensions": {
                "geonemo.gkb-source/v1": {
                    "project_id": "coast",
                    "artifact_ids": [artifact.artifact_id],
                }
            },
        }
    )
    adapter = GkbLayerAdapter(runtime)
    row = adapter.page(layer, ALICE, after="", limit=1)[0]
    assert row.properties["text"] == artifact.markdown
    assert row.source_revision == artifact.content_hash
    assert adapter.read(layer, ALICE, row.id, row.revision_id) == row
    wrong_project = layer.model_copy(
        update={
            "extensions": {
                "geonemo.gkb-source/v1": {
                    "project_id": "other",
                    "artifact_ids": [artifact.artifact_id],
                }
            }
        }
    )
    with pytest.raises(LayerError, match="project"):
        adapter.read(wrong_project, ALICE, row.id)


def test_catalog_adapter_uses_bounded_selected_members_and_sanitizes_private_metadata():
    hit = SearchHit(
        id="native-1",
        score=0,
        payload={
            "value": 4,
            "acquired_start": datetime(2026, 10, 1, tzinfo=UTC),
            "path": "/private/source.tif",
            "geo_footprint": {"type": "Point", "coordinates": [10, 20]},
        },
    )
    calls = []

    def get_records(ids):
        calls.append(ids)
        return [hit] if hit.id in ids else []

    runtime = SimpleNamespace(
        catalog_for_collection=lambda collection: SimpleNamespace(get_records=get_records)
    )
    _, _, layer = composed()
    layer = layer.model_copy(
        update={
            "authority": "catalog",
            "extensions": {
                "geonemo.catalog-source/v1": {"collection": "native", "record_ids": [hit.id]}
            },
        }
    )
    adapter = CatalogLayerAdapter(runtime)
    row = adapter.page(layer, ALICE, after="", limit=1)[0]
    assert calls == [[hit.id]]
    assert row.properties["geometry"]["type"] == "Point"
    assert row.properties["acquired_start"] == "2026-10-01T00:00:00Z"
    assert "/private" not in row.model_dump_json()
