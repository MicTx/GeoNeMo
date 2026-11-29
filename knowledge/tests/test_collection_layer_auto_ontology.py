# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import httpx
import pytest
from jsonschema import Draft202012Validator

from geonemo.client.layers import PropertyMapping, content_id
from geonemo.knowledge.collection_layers.auto_ontology import UPSTREAM_COMMIT, AutoOntologyImporter
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.ontology import OntologyService
from test_collection_layer_storage import ALICE, composed


def test_pinned_glossary_contract_creates_reviewable_mapping_not_sql_or_permissions():
    _, layers, layer = composed()
    layer = layer.model_copy(
        update={"data_schema": {"type": "object", "properties": {"value": {"type": "number"}}}}
    )
    layers.register(ALICE, layer, "collection-import")
    terms = {
        "id": "term-1",
        "name": "Magnitude",
        "description": "Observed magnitude",
        "synonyms": ["Intensity"],
        "certification": "certified",
        "tables": [{"id": "private-table", "name": "/private/source", "sql": "DROP TABLE source"}],
    }
    pinned = json.loads(
        (Path(__file__).parent / "fixtures/auto-ontology/terms-contract.json").read_text()
    )
    assert pinned["upstream_commit"] == UPSTREAM_COMMIT
    schema = {"$ref": "#/components/schemas/TermDetail", "components": pinned["components"]}
    # Table details are irrelevant to import. Validate a documented TermDetail
    # with empty links, then ensure extra untrusted upstream details are ignored.
    Draft202012Validator(schema).validate(terms | {"tables": []})
    requests = []

    def handle(request):
        requests.append(str(request.url))
        return httpx.Response(200, json={"data": terms})

    ontology = OntologyService(layers.registry, layers, authorize=lambda *args: None)
    mapping = PropertyMapping(
        concept_id=content_id("auto-term", "term-1"),
        property_id="value",
        collection_id="mixed",
        layer_id="custom",
        layer_version=layer.version_id,
        field="value",
    )
    with httpx.Client(
        base_url="https://private-glossary.invalid",
        transport=httpx.MockTransport(handle),
        timeout=5,
    ) as client:
        proposed = AutoOntologyImporter(client).propose(
            ontology, ALICE, term_ids=["term-1"], mappings=[mapping], name="Imported glossary"
        )
    assert proposed.status == "proposed" and proposed.reviewed_by is None
    assert requests == ["https://private-glossary.invalid/api/terms/term-1"]
    assert "DROP" not in proposed.model_dump_json() and "/private" not in proposed.model_dump_json()
    assert ontology.publish(ALICE, proposed.version_id).status == "published"
    with pytest.raises(LayerError, match="explicit GeoNeMo"):
        from geonemo.knowledge.collection_layers.auto_ontology import document_from_terms

        document_from_terms([terms], mappings=[], name="Unbound")
