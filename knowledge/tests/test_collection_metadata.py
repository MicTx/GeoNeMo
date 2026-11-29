# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from geonemo.knowledge.collection_metadata import (
    SEARCH_TEXT_FIELD,
    STRING_TERMS_FIELD,
    encode_string_term,
    normalized_collection_metadata,
)


def test_string_term_encoding_is_deterministic_collision_safe_and_jsonb_safe() -> None:
    encoded = encode_string_term("platform", "Platform-A")

    assert encoded == encode_string_term("platform", "PLATFORM-A")
    assert encoded != encode_string_term("plat", "formPlatform-A")
    assert "\0" not in encoded
    assert "\0" not in encode_string_term("field\0name", "value\0with-null")


def test_derived_collection_metadata_contains_no_nul_delimiters() -> None:
    metadata = normalized_collection_metadata(
        {
            "collection": "ci-imagery",
            "platform": "CI",
            "nested": {"owner": "GeoNeMo"},
        }
    )

    assert "\0" not in metadata[SEARCH_TEXT_FIELD]
    assert all("\0" not in term for term in metadata[STRING_TERMS_FIELD])
    assert encode_string_term("platform", "CI") in metadata[STRING_TERMS_FIELD]
