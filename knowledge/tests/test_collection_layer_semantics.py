# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from geonemo.client.artifacts import ArtifactDraft, KnowledgeArtifact, Source
from geonemo.client.layers import (
    CollectionLayer,
    ConceptPredicate,
    LayerRecord,
    LayerRecordBatch,
    LayerSelection,
    LayerSnapshotRequest,
    LexicalCondition,
    OntologyConcept,
    OntologyDocument,
    OntologyRelationship,
    PropertyMapping,
    RelatedCondition,
    SemanticQuery,
    SpatialCondition,
    TemporalCondition,
)
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.ontology import OntologyService
from geonemo.knowledge.collection_layers.planning import SemanticPlanner
from geonemo.knowledge.collection_layers.snapshots import LayerSnapshots
from geonemo.knowledge.collection_layers.sources import GkbLayerAdapter
from test_collection_layer_storage import ALICE, composed

BOX = {"type": "Polygon", "coordinates": [[[9, 19], [11, 19], [11, 21], [9, 21], [9, 19]]]}


def advanced():
    storage, layers, _ = composed()
    schema = {
        "type": "object",
        "properties": {
            "geometry": {"type": "object", "x-geonemo-crs": "EPSG:4326"},
            "acquired_at": {"type": "string", "format": "date-time"},
            "text": {"type": "string"},
            "meta": {
                "type": "object",
                "properties": {"scene": {"type": "string"}, "magnitude/m": {"type": "array"}},
            },
        },
    }
    images = CollectionLayer(
        collection_id="mixed",
        id="images",
        name="Images",
        data_kind="image",
        schema_version="v1",
        data_schema=schema,
        authority="collection-import",
        policy_ref="collection",
        capabilities=[
            "enumerate",
            "exact_read",
            "attribute_query",
            "spatial_query",
            "temporal_query",
            "lexical_query",
        ],
    )
    layers.register(ALICE, images, "collection-import")
    rows = []
    for key, point, when, text, samples in [
        ("a", [10, 20], "2026-10-01T00:00:00Z", "cargo vessel", [1]),
        ("b", [30, 40], "2026-10-01T00:00:00Z", "cargo vessel", [True]),
        ("c", [10, 20], "2026-09-20T00:00:00Z", "fishing vessel", [True]),
    ]:
        rows.append(
            LayerRecord(
                collection_id="mixed",
                layer_id="images",
                layer_version=images.version_id,
                id=key,
                source_id="fixture/" + key,
                source_revision="v1",
                properties={
                    "geometry": {"type": "Point", "coordinates": point},
                    "acquired_at": when,
                    "text": text,
                    "meta": {"scene": key, "magnitude/m": samples},
                },
            )
        )
    storage.write(ALICE, images, LayerRecordBatch(items=rows))
    # Read-only canonical-format bytes. No repository/sink/publication is used.
    artifact = KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id="gkb_01J00000000000000000000027",
            kind="observation",
            title="Report",
            summary="Offline fixture",
            source=Source("fixture", "1"),
            confidence=1.0,
            finding="Cargo vessel evidence.",
            limitations=["Synthetic read-only fixture."],
            subject="a",
            project_id="coast",
            created_at=datetime(2026, 10, 1, tzinfo=UTC),
        )
    )
    runtime = SimpleNamespace(
        knowledge_reader=SimpleNamespace(
            get=lambda key: artifact if key == artifact.artifact_id else None
        )
    )
    layers.adapters["gkb"] = GkbLayerAdapter(runtime)
    reports = CollectionLayer(
        collection_id="mixed",
        id="reports",
        name="Reports",
        data_kind="document",
        schema_version="v1",
        data_schema={
            "type": "object",
            "properties": {"subject": {"type": "string"}, "text": {"type": "string"}},
        },
        authority="gkb",
        policy_ref="collection",
        capabilities=["enumerate", "exact_read", "attribute_query", "lexical_query"],
        extensions={
            "geonemo.gkb-source/v1": {"project_id": "coast", "artifact_ids": [artifact.artifact_id]}
        },
    )
    layers.register(ALICE, reports, "gkb")
    mappings = []
    for prop, field, extra in [
        ("location", "geometry", {"crs": "EPSG:4326"}),
        ("time", "acquired_at", {"time_basis": "source_acquisition"}),
        ("text", "text", {}),
        ("scene", "/meta/scene", {}),
        ("samples", "/meta/magnitude~1m", {}),
    ]:
        mappings.append(
            PropertyMapping(
                concept_id="image",
                property_id=prop,
                collection_id="mixed",
                layer_id="images",
                layer_version=images.version_id,
                field=field,
                **extra,
            )
        )
    for prop, field in [("scene", "subject"), ("text", "text")]:
        mappings.append(
            PropertyMapping(
                concept_id="report",
                property_id=prop,
                collection_id="mixed",
                layer_id="reports",
                layer_version=reports.version_id,
                field=field,
            )
        )
    doc = OntologyDocument(
        name="Mixed semantics",
        concepts=[
            OntologyConcept(id="image", name="Image"),
            OntologyConcept(id="report", name="Report"),
        ],
        mappings=mappings,
        relationships=[
            OntologyRelationship(
                id="supports",
                source_concept="image",
                target_concept="report",
                source_property="scene",
                target_property="scene",
            )
        ],
    )
    ontology = OntologyService(layers.registry, layers, authorize=lambda principal, operation: None)
    ontology.propose(ALICE, doc)
    ontology.publish(ALICE, doc.version_id)
    layers.snapshots = LayerSnapshots(layers)
    return (
        storage,
        layers,
        images,
        rows,
        SemanticPlanner(layers, ontology),
        SemanticQuery(ontology_version=doc.version_id, concept="image"),
    )


def test_spatial_time_and_text_conditions_are_independently_exact():
    _, _, _, _, planner, query = advanced()
    spatial = SpatialCondition(property_id="location", crs="EPSG:4326", geometry=BOX)
    temporal = TemporalCondition(
        property_id="time",
        time_basis="source_acquisition",
        start=datetime(2026, 10, 1, tzinfo=UTC),
        end=datetime(2026, 10, 2, tzinfo=UTC),
    )
    lexical = LexicalCondition(property_id="text", text="cargo")
    assert {
        r.id for r in planner.search(ALICE, query.model_copy(update={"spatial": spatial})).evidence
    } == {"a", "c"}
    assert {
        r.id
        for r in planner.search(ALICE, query.model_copy(update={"temporal": temporal})).evidence
    } == {"a", "b"}
    assert {
        r.id for r in planner.search(ALICE, query.model_copy(update={"lexical": lexical})).evidence
    } == {"a", "b"}
    result = planner.search(
        ALICE,
        query.model_copy(update={"spatial": spatial, "temporal": temporal, "lexical": lexical}),
    )
    assert [r.id for r in result.evidence] == ["a"] and not result.partial
    assert result.channel_scores[result.evidence[0].revision_id]["lexical_term_matches"] == 1
    with pytest.raises(LayerError, match="CRS"):
        planner.search(
            ALICE,
            query.model_copy(update={"spatial": spatial.model_copy(update={"crs": "EPSG:3857"})}),
        )
    with pytest.raises(LayerError, match="time basis"):
        planner.search(
            ALICE,
            query.model_copy(
                update={
                    "temporal": temporal.model_copy(update={"time_basis": "processing_completion"})
                }
            ),
        )


def test_reviewed_relationship_returns_exact_gkb_support_and_pointer_types_are_strict():
    _, _, _, _, planner, query = advanced()
    result = planner.search(
        ALICE,
        query.model_copy(
            update={
                "related": [
                    RelatedCondition(
                        relationship_id="supports",
                        lexical=LexicalCondition(property_id="text", text="cargo"),
                    )
                ]
            }
        ),
    )
    assert [r.id for r in result.evidence] == ["a"]
    assert result.joins[0].relationship_id == "supports"
    assert result.related_evidence[0].source_id == "gkb_01J00000000000000000000027"
    assert "Cargo vessel evidence." in result.related_evidence[0].properties["text"]
    exact = planner.search(
        ALICE,
        query.model_copy(
            update={"predicates": [ConceptPredicate(property_id="samples", op="eq", value=[1])]}
        ),
    )
    assert [r.id for r in exact.evidence] == ["a"]


def test_snapshot_query_keeps_old_source_values_and_stale_schema_is_not_substituted():
    storage, layers, images, rows, planner, query = advanced()
    snapshot = layers.snapshots.publish(
        ALICE,
        LayerSnapshotRequest(layers=[LayerSelection(collection_id="mixed", layer_id="images")]),
    )
    changed = rows[0].model_copy(
        update={
            "source_revision": "v2",
            "properties": rows[0].properties | {"text": "no longer cargo"},
        }
    )
    storage.write(ALICE, images, LayerRecordBatch(items=[changed]))
    old = planner.search(ALICE, query.model_copy(update={"source_snapshot_id": snapshot.id}))
    assert old.historical and old.evidence[0] == rows[0]
    layers.register(ALICE, images.model_copy(update={"schema_version": "v2"}), "collection-import")
    assert (
        planner.search(
            ALICE, query.model_copy(update={"source_snapshot_id": snapshot.id})
        ).evidence[0]
        == rows[0]
    )
    with pytest.raises(LayerError, match="schema"):
        planner.search(ALICE, query)
