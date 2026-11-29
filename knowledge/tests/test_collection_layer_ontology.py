# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from geonemo.client.layers import OntologyConcept, OntologyDocument, PropertyMapping
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.ontology import OntologyService
from test_collection_layer_adapters import setup_layer


def setup_ontology():
    layers, descriptor, adapter = setup_layer()
    descriptor = descriptor.model_copy(
        update={"data_schema": {"type": "object", "properties": {"value": {"type": "number"}}}}
    )
    adapter.records["r1"]["layer_version"] = descriptor.version_id
    layers.register("alice", descriptor, "fixture")

    def authorize(principal, operation):
        if operation == "publish" and getattr(principal, "user_id", principal) != "alice":
            raise LayerError("FORBIDDEN", "review requires admitted publisher")

    ontology = OntologyService(layers.registry, layers, authorize=authorize)
    doc = OntologyDocument(
        name="Measurements",
        concepts=[OntologyConcept(id="reading", name="Reading")],
        mappings=[
            PropertyMapping(
                concept_id="reading",
                property_id="magnitude",
                collection_id=descriptor.collection_id,
                layer_id=descriptor.id,
                layer_version=descriptor.version_id,
                field="value",
                unit="m",
            )
        ],
    )
    return layers, descriptor, adapter, ontology, doc


def test_review_is_required_and_semantic_versions_do_not_change_data():
    layers, descriptor, _, ontology, document = setup_ontology()
    proposal = ontology.propose("alice", document)
    with pytest.raises(LayerError):
        ontology.resolve("alice", proposal.version_id, "reading")
    with pytest.raises(LayerError, match="review"):
        ontology.publish("bob", proposal.version_id)
    ontology.publish("alice", proposal.version_id)
    assert ontology.resolve("alice", proposal.version_id, "Reading").id == "reading"
    changed = document.model_copy(update={"name": "New glossary label"})
    assert changed.version_id != document.version_id
    assert layers.descriptor("alice", descriptor.collection_id, descriptor.id) == descriptor
    assert ontology.propose("alice", document).status == "published"


def test_ambiguous_terms_and_changed_schema_fail_closed():
    layers, descriptor, _, ontology, document = setup_ontology()
    ambiguous = document.model_copy(
        update={
            "concepts": document.concepts
            + [OntologyConcept(id="other", name="Other", synonyms=["reading"])]
        }
    )
    ontology.propose("alice", ambiguous)
    ontology.publish("alice", ambiguous.version_id)
    with pytest.raises(LayerError, match="explicit"):
        ontology.resolve("alice", ambiguous.version_id, "reading")
    layers.register("alice", descriptor.model_copy(update={"schema_version": "v2"}), "fixture")
    with pytest.raises(LayerError, match="schema"):
        ontology.propose("alice", document)
