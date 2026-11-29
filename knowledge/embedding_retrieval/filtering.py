# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed public filters, compiled without accepting backend expressions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from .contracts import RetrievalError

METADATA_FIELDS = (
    "project_id",
    "title",
    "document_type",
    "kind",
    "visibility",
    "sensor",
    "platform",
    "modality",
    "product",
    "collection",
    "acquired_start",
    "acquired_end",
    "cloud_cover",
)


def scalar_type(value):
    if value is None:
        return "null"
    if type(value) is bool:
        return "bool"
    if type(value) is int:
        if abs(value) > 2**53:
            raise ValueError("filter integers must be exactly representable")
        return "int"
    if type(value) is float and math.isfinite(value):
        return "float"
    if isinstance(value, str) and len(value.encode()) <= 2048:
        return "str"
    raise ValueError("filter requires a bounded finite scalar")


@dataclass(frozen=True)
class Filter:
    field: str
    op: str
    value: object

    def __post_init__(self):
        if self.field not in {"authority", "source_id", "media_type"} and not (
            self.field.startswith("metadata.") and self.field[9:] and "." not in self.field[9:]
        ):
            raise ValueError("unsupported filter field")
        if self.op not in {"eq", "ne", "in", "gt", "gte", "lt", "lte", "exists"}:
            raise ValueError("unsupported filter operator")
        if self.op == "exists" and type(self.value) is not bool:
            raise ValueError("exists requires a boolean")
        if self.op == "in" and (not isinstance(self.value, (list, tuple)) or len(self.value) > 100):
            raise ValueError("membership filter requires at most 100 values")

    def matches(self, source):
        fields = {
            "authority": source.authority,
            "source_id": source.source_id,
            "media_type": source.media_type,
        }
        fields.update({"metadata." + k: v for k, v in json.loads(source.metadata_json).items()})
        if self.op == "exists":
            return (self.field in fields) == self.value
        if self.field not in fields:
            return False
        actual = fields[self.field]
        if self.op in {"eq", "ne"}:
            equal = type(actual) is type(self.value) and actual == self.value
            return equal if self.op == "eq" else not equal
        if self.op == "in":
            return any(type(actual) is type(v) and actual == v for v in self.value)
        numeric = type(actual) in {int, float} and type(self.value) in {int, float}
        if not numeric and not (isinstance(actual, str) and isinstance(self.value, str)):
            return False
        return {
            "gt": lambda: actual > self.value,
            "gte": lambda: actual >= self.value,
            "lt": lambda: actual < self.value,
            "lte": lambda: actual <= self.value,
        }[self.op]()

    def expression(self, metadata_fields=METADATA_FIELDS):
        top = {"authority", "source_id", "media_type"}
        if self.field in top:
            path, tag, present = self.field, None, f'{self.field} != ""'
        else:
            key = self.field[9:]
            if key not in metadata_fields:
                raise RetrievalError("DISABLED_CAPABILITY", "metadata filter is not indexed")
            quoted = json.dumps(key)
            path, tag = f"metadata[{quoted}]", f"metadata_types[{quoted}]"
            present = f"array_contains(metadata_keys, {quoted})"
        if self.op == "exists":
            return present if self.value else f"not ({present})"
        values = self.value if self.op == "in" else [self.value]
        expressions = []
        for value in values:
            kind = scalar_type(value)
            if self.field in top and kind != "str":
                raise ValueError("source filter requires strings")
            guard = f"{tag} == {json.dumps(kind)}" if tag else None
            if self.op in {"gt", "gte", "lt", "lte"}:
                if kind not in {"str", "int", "float"}:
                    raise ValueError("range filter requires numbers or strings")
                if tag and kind in {"int", "float"}:
                    guard = f'{tag} in ["int", "float"]'
            operator = {
                "eq": "==",
                "ne": "!=",
                "in": "==",
                "gt": ">",
                "gte": ">=",
                "lt": "<",
                "lte": "<=",
            }[self.op]
            comparison = None if value is None else f"{path} {operator} {json.dumps(value)}"
            if self.op == "ne":
                equal = guard
                if value is not None:
                    comparison = f"{path} == {json.dumps(value)}"
                    equal = f"({guard} and {comparison})" if guard else comparison
                expressions.append(f"({present} and not ({equal}))")
            else:
                expressions.append(
                    f"({guard} and {comparison})" if guard and comparison else (guard or comparison)
                )
        return "(" + " or ".join(expressions) + ")" if expressions else "active == false"


def predicate(filters, metadata_fields=METADATA_FIELDS):
    if len(filters) > 32:
        raise ValueError("too many filter clauses")
    result = " and ".join(f"({item.expression(metadata_fields)})" for item in filters)
    if len(result.encode()) > 32768:
        raise ValueError("filter expression exceeds byte budget")
    return result


def projected_metadata(source, metadata_fields=METADATA_FIELDS):
    raw = json.loads(source.metadata_json)
    values, types = {}, {}
    for key in metadata_fields:
        if key in raw:
            try:
                kind = scalar_type(raw[key])
            except ValueError:
                continue
            types[key] = kind
            if raw[key] is not None:
                values[key] = raw[key]
    return {"metadata": values, "metadata_types": types, "metadata_keys": list(types)}
