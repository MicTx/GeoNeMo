# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared validation helpers for portable wire models."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import entry_points
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_PATH_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
MAX_PUBLIC_TEXT_LENGTH = 1_000_000
MAX_METADATA_BYTES = 1_000_000
MAX_METADATA_DEPTH = 12
MAX_METADATA_ITEMS = 4_096
MAX_VECTOR_DIMENSION = 65_536
MAX_BATCH_ENCODED_BYTES = 6 * 1024 * 1024
MAX_BATCH_VECTOR_COMPONENTS = 262_144


class WireModel(BaseModel):
    """Strict immutable model used on a versioned wire boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


def utc_datetime(value: datetime | None, *, field_name: str) -> datetime | None:
    """Return ``value`` converted to UTC, or ``None``.

    Raises:
        ValueError: If ``value`` has no timezone.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone")
    return value.astimezone(UTC)


def path_identifier(value: str, *, field_name: str) -> str:
    """Return ``value`` if it is a safe path identifier (ASCII letters, digits, ``.``, ``_``, ``-``;
    at
    most 256 characters).

    Raises:
        ValueError: If ``value`` is not a safe identifier.
    """
    if not isinstance(value, str) or not _PATH_ID.fullmatch(value):
        raise ValueError(f"{field_name} must be a safe identifier")
    return value


def bounded_json(
    value: Any, *, field_name: str = "metadata", max_items: int = MAX_METADATA_ITEMS
) -> Any:
    """Reject hostile or accidentally unbounded JSON before it reaches a backend."""

    remaining = max_items

    def visit(item: Any, depth: int) -> None:
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise ValueError(f"{field_name} contains too many values")
        if depth > MAX_METADATA_DEPTH:
            raise ValueError(f"{field_name} is nested too deeply")
        if isinstance(item, str):
            if "\0" in item:
                raise ValueError(f"{field_name} strings must not contain NUL characters")
            if len(item.encode("utf-8")) > MAX_PUBLIC_TEXT_LENGTH:
                raise ValueError(f"{field_name} contains an oversized string")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"{field_name} numbers must be finite")
        elif isinstance(item, dict):
            for key, nested in item.items():
                if not isinstance(key, str):
                    raise ValueError(f"{field_name} keys must be strings")
                visit(key, depth + 1)
                visit(nested, depth + 1)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested, depth + 1)

    visit(value, 0)
    import json

    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be JSON-compatible") from exc
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError(f"{field_name} exceeds the encoded size limit")
    return value


@cache
def _large_extensions() -> tuple[tuple[str, frozenset[str], Any], ...]:
    """Extension groups with their own validated budget, from the installed areas.

    Each ``geonemo.client.gkb_extensions`` entry point names a ``(label, namespaces,
    validate)`` tuple; the maritime area registers the Ship v4 extensions.
    """
    groups = []
    for point in entry_points(group="geonemo.client.gkb_extensions"):
        label, namespaces, validate = point.load()
        groups.append((label, frozenset(namespaces), validate))
    return tuple(groups)


def bounded_gkb_json(value: Any, *, field_name: str = "metadata") -> Any:
    """Reserve a separate 65,536-value budget only for registered, validated extensions."""
    if not isinstance(value, dict):
        return bounded_json(value, field_name=field_name)
    extensions = value.get("extensions") or {}
    if not isinstance(extensions, dict):
        raise ValueError("extensions must be a mapping")
    group = next(
        (group for group in _large_extensions() if any(k in group[1] for k in extensions)),
        None,
    )
    if group is None:
        return bounded_json(value, field_name=field_name)
    label, namespaces, validate = group
    large = {k: v for k, v in extensions.items() if k in namespaces}
    # Bound before expensive semantic validation, retaining whole-envelope byte/depth limits.
    bounded_json(value, field_name=field_name, max_items=65_536 + MAX_METADATA_ITEMS)
    ordinary = {
        **value,
        "extensions": {k: v for k, v in extensions.items() if k not in namespaces},
    }
    bounded_json(ordinary, field_name=field_name)
    bounded_json(large, field_name=label, max_items=65_536)
    validate(large)
    return value


def bounded_encoded_json(
    value: Any,
    *,
    field_name: str,
    max_bytes: int = MAX_BATCH_ENCODED_BYTES,
) -> Any:
    """Bound an aggregate JSON envelope after its members are individually validated."""

    import json

    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be JSON-compatible") from exc
    if len(encoded) > max_bytes:
        raise ValueError(f"{field_name} exceeds the encoded size limit")
    return value


def json_payload(model: BaseModel) -> dict[str, Any]:
    """Serialize a request model to JSON-compatible primitives."""

    return model.model_dump(mode="json", exclude_none=True, by_alias=True)


# One record in a catalog collection. (No docstring: it would become the schema's
# description in the OpenAPI document.)
class CollectionRecordRef(WireModel):
    """Reference to one record in a collection."""

    collection: str
    record_id: str = Field(min_length=1, max_length=4096)

    @field_validator("collection")
    @classmethod
    def _safe_collection(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")

    @field_validator("record_id")
    @classmethod
    def _safe_record_id(cls, value: str) -> str:
        if not value.strip() or "\0" in value or len(value.encode("utf-8")) > 4096:
            raise ValueError("record_id must contain 1-4096 safe UTF-8 bytes")
        return value


# Page bounds shared by the status and telemetry query APIs.
MAX_PAGE_SIZE = 500
MAX_QUERY_OFFSET = 1_000_000

__all__ = [
    "MAX_PAGE_SIZE",
    "MAX_QUERY_OFFSET",
    "CollectionRecordRef",
    "MAX_BATCH_ENCODED_BYTES",
    "MAX_BATCH_VECTOR_COMPONENTS",
    "MAX_METADATA_BYTES",
    "MAX_METADATA_DEPTH",
    "MAX_METADATA_ITEMS",
    "MAX_PUBLIC_TEXT_LENGTH",
    "MAX_VECTOR_DIMENSION",
    "WireModel",
    "bounded_json",
    "bounded_encoded_json",
    "json_payload",
    "path_identifier",
    "utc_datetime",
]
