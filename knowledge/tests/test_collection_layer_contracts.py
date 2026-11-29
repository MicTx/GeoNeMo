# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from geonemo.client.layers import CollectionLayer, LayerRecord
from geonemo.knowledge.collection_layers.contracts import (
    LayerError,
    validate_layer,
    validate_record,
)


def layer(kind="unknown-user-type", **kwargs):
    return CollectionLayer(
        collection_id="existing-catalog",
        id="measurements",
        name="Measurements",
        data_kind=kind,
        schema_version="v1",
        data_schema={"type": "object"},
        authority="fixture",
        policy_ref="policy-1",
        **kwargs,
    )


def record(descriptor, **kwargs):
    return LayerRecord(
        collection_id=descriptor.collection_id,
        layer_id=descriptor.id,
        layer_version=descriptor.version_id,
        id="r1",
        source_id="upstream/r1",
        source_revision="v1",
        **kwargs,
    )


@pytest.mark.parametrize("kind", ["optical", "gis", "table", "document", "unknown-user-type"])
def test_arbitrary_nonembedded_layer_and_exact_membership(kind):
    descriptor = layer(kind, extensions={"user/v1": {"opaque": [None, 4]}})
    validate_record(descriptor, record(descriptor))
    assert descriptor.capabilities == []
    assert descriptor.extensions["user/v1"]["opaque"] == [None, 4]
    changed = descriptor.model_copy(update={"schema_version": "v2"})
    assert changed.version_id != descriptor.version_id
    with pytest.raises(LayerError, match="revision"):
        validate_record(changed, record(descriptor))


def test_local_schema_enforces_null_and_missing_and_never_fetches_refs():
    descriptor = layer().model_copy(
        update={
            "data_schema": {
                "type": "object",
                "required": ["value"],
                "properties": {"value": {"type": "number"}},
            }
        }
    )
    for properties in ({}, {"value": None}, {"value": "4"}):
        with pytest.raises(LayerError):
            validate_record(descriptor, record(descriptor, properties=properties))
    validate_record(descriptor, record(descriptor, properties={"value": 4}))
    with pytest.raises(LayerError, match="external"):
        validate_layer(
            descriptor.model_copy(update={"data_schema": {"$ref": "https://invalid/schema"}})
        )


@pytest.mark.parametrize("keyword", ["$ref", "$dynamicRef", "$recursiveRef"])
def test_all_remote_reference_forms_are_rejected_without_network(keyword):
    descriptor = layer().model_copy(update={"data_schema": {keyword: "https://invalid/schema"}})
    with pytest.raises(LayerError, match="external"):
        validate_layer(descriptor)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"$ref": {"type": "string"}}},
        {"type": "object", "patternProperties": {"^\\$ref$": {"type": "string"}}},
        {"$defs": {"$ref": {"type": "string"}}, "properties": {"a": {"$ref": "#/$defs/$ref"}}},
        {"dependentSchemas": {"$ref": {"required": ["x"]}}},
        {"enum": [{"$ref": "https://invalid/literal"}]},
        {"const": {"$dynamicRef": "https://invalid/literal"}},
        {"default": {"$ref": "https://invalid/literal"}},
        {"examples": [{"$recursiveRef": "https://invalid/literal"}]},
        {"properties": {"a": {"default": {"$ref": 4}}}},
    ],
)
def test_reference_names_and_literal_values_are_not_reference_keywords(schema):
    validate_layer(layer().model_copy(update={"data_schema": schema}))


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"$ref": {"$ref": "https://invalid/schema"}}},
        {"patternProperties": {"x": {"$ref": "https://invalid/schema"}}},
        {"$defs": {"remote": {"$dynamicRef": "https://invalid/schema"}}},
        {"definitions": {"remote": {"$ref": "https://invalid/schema"}}},
        {"dependentSchemas": {"x": {"$ref": "https://invalid/schema"}}},
        {"items": {"$ref": "https://invalid/schema"}},
        {"prefixItems": [{"$ref": "https://invalid/schema"}]},
        {"allOf": [{"not": {"$ref": "https://invalid/schema"}}]},
        {"if": {"$ref": "#/$defs/x"}, "then": {"$ref": "https://invalid/schema"}},
        {"additionalProperties": {"$recursiveRef": "https://invalid/schema"}},
        {"unevaluatedProperties": {"$ref": 4}},
    ],
)
def test_nested_remote_references_in_subschemas_are_rejected(schema):
    with pytest.raises(LayerError, match="external"):
        validate_layer(layer().model_copy(update={"data_schema": schema}))
