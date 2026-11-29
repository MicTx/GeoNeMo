# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from geonemo.client.layers import ConceptPredicate, RelatedCondition, SemanticQuery
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.planning import SemanticPlanner
from test_collection_layer_ontology import setup_ontology


def setup_planner():
    layers, descriptor, adapter, ontology, document = setup_ontology()
    ontology.propose("alice", document)
    ontology.publish("alice", document.version_id)
    planner = SemanticPlanner(layers, ontology)
    return planner, adapter, SemanticQuery(ontology_version=document.version_id, concept="reading")


def test_reviewed_properties_produce_exact_evidence_and_enforce_units():
    planner, _, query = setup_planner()
    predicate = ConceptPredicate(property_id="magnitude", op="gte", value=3, unit="m")
    result = planner.search("alice", query.model_copy(update={"predicates": [predicate]}))
    assert len(result.evidence) == 1 and not result.partial
    assert result.source_pins[0].record_revision == result.evidence[0].revision_id
    assert planner.search("alice", query).plan_id != result.plan_id
    with pytest.raises(LayerError, match="conversion"):
        planner.search(
            "alice",
            query.model_copy(update={"predicates": [predicate.model_copy(update={"unit": "cm"})]}),
        )
    with pytest.raises(LayerError, match="policy"):
        planner.search("bob", query)


def test_budget_exhaustion_is_explicit_and_complete_queries_fail():
    planner, adapter, query = setup_planner()
    adapter.records["r2"] = adapter.records["r1"] | {"id": "r2", "source_id": "upstream/r2"}
    bounded = query.model_copy(update={"max_records": 1})
    result = planner.search("alice", bounded)
    assert result.partial and result.scanned == 1
    assert result.warnings == ["SCAN_BUDGET_EXHAUSTED"]
    with pytest.raises(LayerError, match="coverage"):
        planner.search("alice", bounded.model_copy(update={"require_complete": True}))


def test_numeric_equality_matches_gte_and_lte_across_int_and_float():
    from geonemo.knowledge.collection_layers import predicates

    assert predicates.attribute(4.0, "eq", 4)
    assert predicates.attribute(4, "in", [1, 4.0])
    assert not predicates.attribute(True, "eq", 1)
    assert not predicates.attribute("4", "eq", 4)


def test_malformed_stored_values_are_excluded_and_reported_not_fatal():
    from types import SimpleNamespace

    def state():
        return {"warnings": set(), "missing_values": 0}

    operation = {"mappings": {"when": {"field": "when"}}}
    condition = SimpleNamespace(
        predicates=[],
        spatial=None,
        temporal=SimpleNamespace(property_id="when", start=None, end=None),
        lexical=None,
    )
    good = SimpleNamespace(properties={"when": "2024-01-01T00:00:00Z"})
    bad = SimpleNamespace(properties={"when": "yesterday"})
    assert SemanticPlanner._matches(good, operation, condition, state()) == (True, 0.0)
    current = state()
    assert SemanticPlanner._matches(bad, operation, condition, current) == (False, 0.0)
    assert current["warnings"] == {"INVALID_SOURCE_VALUES_EXCLUDED"}
    # Errors in the caller's own query are still rejected.
    invalid = SimpleNamespace(
        predicates=[SimpleNamespace(property_id="when", op="exists", value="yes")],
        spatial=None,
        temporal=None,
        lexical=None,
    )
    with pytest.raises(LayerError, match="boolean"):
        SemanticPlanner._matches(good, operation, invalid, state())


def setup_related_planner(eligible):
    from types import SimpleNamespace

    from geonemo.client.layers import (
        CollectionLayer,
        LayerRecord,
        LayerRecordBatch,
        OntologyConcept,
        OntologyDocument,
        OntologyRelationship,
        PropertyMapping,
    )
    from geonemo.knowledge.collection_layers.ontology import OntologyService
    from test_collection_layer_storage import ALICE, composed

    storage, layers, _ = composed()
    schema = {"type": "object", "properties": {"scene": {"type": "string"}}}
    mappings, descriptors = [], {}
    for concept, layer_id, keys in (("site", "sites", ["s"]), ("note", "notes", ["n1", "n2"])):
        descriptor = CollectionLayer(
            collection_id="mixed",
            id=layer_id,
            name=layer_id,
            data_kind="custom",
            schema_version="v1",
            data_schema=schema,
            authority="collection-import",
            policy_ref="collection",
            capabilities=["enumerate", "exact_read", "attribute_query"],
        )
        layers.register(ALICE, descriptor, "collection-import")
        descriptors[layer_id] = descriptor
        rows = [
            LayerRecord(
                collection_id="mixed",
                layer_id=layer_id,
                layer_version=descriptor.version_id,
                id=key,
                source_id="fixture/" + key,
                source_revision="v1",
                properties={"scene": "x"},
            )
            for key in keys
        ]
        storage.write(ALICE, descriptor, LayerRecordBatch(items=rows))
        mappings.append(
            PropertyMapping(
                concept_id=concept,
                property_id="scene",
                collection_id="mixed",
                layer_id=layer_id,
                layer_version=descriptor.version_id,
                field="scene",
            )
        )
    document = OntologyDocument(
        name="Related eligibility",
        concepts=[OntologyConcept(id="site", name="Site"), OntologyConcept(id="note", name="Note")],
        mappings=mappings,
        relationships=[
            OntologyRelationship(
                id="noted",
                source_concept="site",
                target_concept="note",
                source_property="scene",
                target_property="scene",
            )
        ],
    )
    ontology = OntologyService(layers.registry, layers, authorize=lambda principal, operation: None)
    ontology.propose(ALICE, document)
    ontology.publish(ALICE, document.version_id)
    layers.derived_outputs = SimpleNamespace(eligible=eligible)
    query = SemanticQuery(
        ontology_version=document.version_id,
        concept="site",
        related=[RelatedCondition(relationship_id="noted")],
    )
    return ALICE, SemanticPlanner(layers, ontology), query


def test_stale_derived_join_target_does_not_hide_an_eligible_alternative():
    principal, planner, query = setup_related_planner(lambda principal, row: row.id != "n1")
    result = planner.search(principal, query.model_copy(update={"require_complete": True}))
    assert [r.id for r in result.evidence] == ["s"]
    assert [j.target.record_id for j in result.joins] == ["n2"]
    assert not result.partial
    assert result.warnings == ["STALE_DERIVED_OUTPUT_EXCLUDED"]


def test_derived_output_that_becomes_stale_during_execution_is_partial():
    seen = set()

    def eligible(principal, row):
        # n1 is current when scanned and joined, then stale when revalidated.
        if row.id != "n1" or row.id not in seen:
            seen.add(row.id)
            return True
        return False

    principal, planner, query = setup_related_planner(eligible)
    result = planner.search(principal, query)
    assert result.evidence == [] and result.partial
    assert "STALE_DERIVED_OUTPUT_EXCLUDED" in result.warnings
    seen.clear()
    with pytest.raises(LayerError, match="coverage"):
        planner.search(principal, query.model_copy(update={"require_complete": True}))
