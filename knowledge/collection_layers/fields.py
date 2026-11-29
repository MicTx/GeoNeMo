# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reviewed JSON-field paths and local schema traversal, without executable expressions."""

import re

from .contracts import LayerError

MISSING = object()


def _index(part):
    # str.isdigit() accepts non-ASCII digits such as "²" that int() rejects.
    return int(part) if part.isascii() and part.isdigit() else None


def segments(path):
    if not path.startswith("/"):
        return [path]
    parts = path[1:].split("/")
    if any(re.search(r"~(?![01])", part) for part in parts):
        raise LayerError("INVALID_MAPPING", "field path contains invalid JSON Pointer escapes")
    return [part.replace("~1", "/").replace("~0", "~") for part in parts]


def value_at(properties, path):
    value = properties
    for part in segments(path):
        if isinstance(value, dict):
            value = value.get(part, MISSING)
        elif isinstance(value, list) and (index := _index(part)) is not None and index < len(value):
            value = value[index]
        else:
            return MISSING
    return value


def schema_at(schema, path):
    root = schema

    def resolved(value):
        for _ in range(16):
            if not isinstance(value, dict) or "$ref" not in value:
                return value
            reference = value["$ref"]
            if not isinstance(reference, str) or not reference.startswith("#/"):
                raise LayerError("INVALID_MAPPING", "field requires a resolvable local schema")
            value = root
            for part in segments(reference[1:]):
                if not isinstance(value, dict) or part not in value:
                    raise LayerError("INVALID_MAPPING", "local schema reference is missing")
                value = value[part]
        raise LayerError("INVALID_MAPPING", "local schema reference depth exceeds bounds")

    for part in segments(path):
        schema = resolved(schema)
        if not isinstance(schema, dict):
            return None
        if part in schema.get("properties", {}):
            schema = schema["properties"][part]
        elif (index := _index(part)) is not None and schema.get("type") == "array":
            prefix = schema.get("prefixItems", [])
            schema = prefix[index] if index < len(prefix) else schema.get("items")
        else:
            return None
    return resolved(schema)
