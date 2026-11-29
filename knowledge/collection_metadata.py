# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derived collection metadata used by fast browsing and payload indexes."""

from __future__ import annotations

import base64
import re
from typing import Any

SEARCH_TEXT_FIELD = "_collection_search_text"
SEARCH_NGRAM_FIELD = "_collection_search_ngrams"
PRESENT_FIELDS_FIELD = "_collection_present_fields"
STRING_TERMS_FIELD = "_collection_string_terms"
SORT_FILENAME_FIELD = "_collection_sort_filename"
EMBEDDING_MODEL_FIELD = "_embedding_model"
EMBEDDING_DIMENSION_FIELD = "_embedding_dimension"
EMBEDDING_ASSET_FIELD = "_embedding_asset_id"
EMBEDDING_RENDER_RECIPE_FIELD = "_embedding_render_recipe"
MEDIA_ASSETS_FIELD = "_media_assets"
INTERNAL_COLLECTION_FIELDS = {
    SEARCH_TEXT_FIELD,
    SEARCH_NGRAM_FIELD,
    PRESENT_FIELDS_FIELD,
    STRING_TERMS_FIELD,
    SORT_FILENAME_FIELD,
    EMBEDDING_MODEL_FIELD,
    EMBEDDING_DIMENSION_FIELD,
    EMBEDDING_ASSET_FIELD,
    EMBEDDING_RENDER_RECIPE_FIELD,
    MEDIA_ASSETS_FIELD,
}


def encode_string_term(field_name: str, value: str) -> str:
    """Encode one exact field/value term without storage-hostile delimiters.

    PostgreSQL ``jsonb`` cannot represent U+0000.  Encoding each UTF-8
    component independently is collision-safe for private catalog index values.
    """

    def component(raw: str) -> str:
        return base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii").rstrip("=")

    return f"{component(field_name)}.{component(value.casefold())}"


def flatten_scalar_metadata(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten scalar payload values to dotted keys for schema inference."""
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if key in INTERNAL_COLLECTION_FIELDS:
                continue
            out.update(flatten_scalar_metadata(child, name))
    elif isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value):
            out[prefix] = value
        else:
            for index, child in enumerate(value):
                out.update(flatten_scalar_metadata(child, f"{prefix}.{index}"))
    elif prefix:
        out[prefix] = value
    return out


def normalized_collection_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    """Return private fields used for bounded search and stable sorting."""
    flattened = flatten_scalar_metadata(payload)
    tokens: list[str] = []
    for key, value in flattened.items():
        tokens.append(key.casefold())
        values = value if isinstance(value, list) else [value]
        tokens.extend(str(item).casefold() for item in values if item is not None)
    path = str(payload.get("path") or "")
    filename = str(payload.get("filename") or "")
    tokens.extend((path.casefold(), filename.casefold()))
    search_text = "\n".join(token for token in tokens if token)
    return {
        SEARCH_TEXT_FIELD: search_text,
        SEARCH_NGRAM_FIELD: sorted(
            {search_text[index : index + 3] for index in range(max(0, len(search_text) - 2))}
        ),
        PRESENT_FIELDS_FIELD: sorted(key for key, value in flattened.items() if value is not None),
        STRING_TERMS_FIELD: sorted(
            {
                encode_string_term(key, item)
                for key, value in flattened.items()
                for item in (value if isinstance(value, list) else [value])
                if isinstance(item, str)
            }
        ),
        SORT_FILENAME_FIELD: filename.casefold(),
    }


def validate_public_collection(collection: str) -> None:
    """Keep private physical embedding stores behind their owner-scoped facade."""
    if re.fullmatch(r"geonemo_emb_[0-9a-f]{64}", collection):
        raise ValueError("internal embedding collections cannot be accessed directly")
