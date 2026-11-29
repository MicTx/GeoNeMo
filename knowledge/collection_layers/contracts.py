# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schema and membership validation independent of any embedding lifecycle."""

from jsonschema import Draft202012Validator

from geonemo.client.layers import CollectionLayer, LayerRecord


class LayerError(ValueError):
    """A safe domain error; never includes source bodies or backend locators."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# Draft 2020-12 (plus legacy) keywords whose values are subschemas. Literal-valued
# keywords (enum, const, default, examples, ...) and unknown annotations are data.
_SUBSCHEMA = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "contentSchema",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SUBSCHEMA_ARRAYS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems", "items"})
_SUBSCHEMA_MAPS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"}
)
_REFERENCES = ("$ref", "$dynamicRef", "$recursiveRef")


def _check_local_references(schema) -> None:
    # A layer schema is local data, never an instruction to fetch a remote $ref.
    pending = [schema]
    while pending:
        value = pending.pop()
        if not isinstance(value, dict):
            continue
        for keyword in _REFERENCES:
            if keyword in value and (
                not isinstance(value[keyword], str) or not value[keyword].startswith("#")
            ):
                raise LayerError("INVALID_SCHEMA", "external schema references are not allowed")
        for keyword, child in value.items():
            if keyword in _SUBSCHEMA_MAPS and isinstance(child, dict):
                # Keys are property/definition names; only the values are schemas.
                pending.extend(child.values())
            elif keyword in _SUBSCHEMA_ARRAYS and isinstance(child, list):
                pending.extend(child)
            elif keyword in _SUBSCHEMA:
                pending.append(child)


def validate_layer(layer: CollectionLayer) -> None:
    _check_local_references(layer.data_schema)
    try:
        Draft202012Validator.check_schema(layer.data_schema)
    except Exception:
        raise LayerError("INVALID_SCHEMA", "layer schema is invalid") from None


def validate_record(layer: CollectionLayer, record: LayerRecord) -> None:
    if (record.collection_id, record.layer_id, record.layer_version) != (
        layer.collection_id,
        layer.id,
        layer.version_id,
    ):
        raise LayerError("INVALID_MEMBERSHIP", "record does not identify this layer revision")
    validate_layer(layer)
    try:
        Draft202012Validator(layer.data_schema).validate(record.properties)
    except Exception:
        raise LayerError(
            "INVALID_RECORD", "record properties do not satisfy the layer schema"
        ) from None
