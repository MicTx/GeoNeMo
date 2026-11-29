# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slash-safe, reversible record identifiers for URL path contracts."""

from __future__ import annotations

import base64
import binascii
import re

_PREFIX = "b64."
_ENCODED = re.compile(r"^[A-Za-z0-9_-]+$")
_MAX_RECORD_ID_BYTES = 4096


def encode_record_path_id(record_id: str) -> str:
    """Encode an arbitrary record ID as one canonical URL-safe path segment."""
    raw = record_id.encode("utf-8")
    if not raw or len(raw) > _MAX_RECORD_ID_BYTES:
        raise ValueError("record ID must contain 1-4096 UTF-8 bytes")
    token = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{_PREFIX}{token}"


def decode_record_path_id(value: str) -> str:
    """Decode a canonical token while accepting legacy slash-free IDs unchanged."""
    if not value.startswith(_PREFIX):
        return value
    token = value[len(_PREFIX) :]
    if not token or not _ENCODED.fullmatch(token):
        raise ValueError("record ID token is malformed")
    try:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        record_id = raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise ValueError("record ID token is malformed") from exc
    if encode_record_path_id(record_id) != value:
        raise ValueError("record ID token is not canonical")
    return record_id


def record_path_candidates(value: str) -> tuple[str, ...]:
    """Return raw and encoded interpretations so legacy ``b64.*`` IDs stay addressable."""
    if not value.startswith(_PREFIX):
        return (value,)
    decoded = decode_record_path_id(value)
    return (value, decoded) if decoded != value else (value,)
