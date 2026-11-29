# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable telemetry redaction shared by the SDK fakes and service.

Core's status details are redacted here too (formerly ``core/sanitization.py``), so the
reference parts that store and serve telemetry need not import core.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any

MESSAGE_LIMIT = 2_048
ATTRIBUTES_LIMIT = 16 * 1_024
ATTRIBUTE_VALUE_LIMIT = 2_048
STACK_TRACE_LIMIT = 64 * 1_024

_SENSITIVE_KEY = re.compile(
    r"(?:access[_-]?key|api[_-]?key|authorization|cookie|credential|"
    r"password|private[_-]?key|prompt|secret|token)",
    re.IGNORECASE,
)
_RESPONSE_KEY = re.compile(r"(?:^|_)response(?:_|$)")
_SAFE_RESPONSE_METADATA_KEY = re.compile(
    r"(?:^|_)response_(?:body_size|content_length|duration_ms|elapsed_ms|"
    r"format|headers_count|size|status|status_code|time_ms)$"
)
_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?i)\b(access[_-]?key|api[_-]?key|authorization|cookie|credential|"
    r"password|private[_-]?key|secret|token)"
    r"(\s*[:=]\s*)([^\s,;]+)"
)
_URL_CREDENTIAL = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/@\s]+@")
_SAFE_TOKEN_METRICS = {
    "completion_tokens",
    "input_tokens",
    "output_tokens",
    "prompt_tokens",
    "total_tokens",
}
_SAFE_ATTRIBUTE_KEYS = {"http_response_status_code"}


def truncate_utf8(value: object, limit: int) -> str:
    """Convert ``value`` to text and cut it to at most ``limit`` UTF-8 bytes without splitting a
    character.
    """
    text = str(value)
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    return encoded[: max(0, limit)].decode("utf-8", errors="ignore")


def _redact(text: str) -> str:
    text = _SENSITIVE_ASSIGNMENT.sub(r"\1\2<redacted>", text)
    return _URL_CREDENTIAL.sub(r"\1<redacted>@", text)


def sanitize_text(value: object, *, limit: int = MESSAGE_LIMIT) -> str:
    """Collapse whitespace, redact secrets and credentials, and truncate to ``limit`` bytes."""
    return truncate_utf8(_redact(" ".join(str(value).split())), max(0, limit))


def sanitize_multiline_text(value: object, *, limit: int = STACK_TRACE_LIMIT) -> str:
    """Like ``sanitize_text`` but keeps line breaks, for stack traces."""
    lines = (" ".join(line.split()) for line in str(value).splitlines())
    return truncate_utf8("\n".join(_redact(line) for line in lines), max(0, limit))


def _is_sensitive_key(key: object) -> bool:
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(key))
    normalized = re.sub(r"[^a-z0-9]+", "_", separated.lower()).strip("_")
    if normalized in _SAFE_ATTRIBUTE_KEYS:
        return False
    if any(
        normalized == metric or normalized.endswith(f"_{metric}") for metric in _SAFE_TOKEN_METRICS
    ):
        return False
    if _SAFE_RESPONSE_METADATA_KEY.search(normalized):
        return False
    if _RESPONSE_KEY.search(normalized):
        return True
    return _SENSITIVE_KEY.search(str(key)) is not None


def _safe_value(value: Any, *, depth: int = 0) -> Any:
    if depth >= 3:
        return "<omitted>"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return sanitize_text(value, limit=ATTRIBUTE_VALUE_LIMIT)
    if isinstance(value, Mapping):
        return {
            str(key)[:128]: _safe_value(item, depth=depth + 1)
            for key, item in list(value.items())[:50]
            if not _is_sensitive_key(key)
        }
    if isinstance(value, (list, tuple)):
        return [_safe_value(item, depth=depth + 1) for item in value[:50]]
    return sanitize_text(value, limit=ATTRIBUTE_VALUE_LIMIT)


def sanitize_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Redact sensitive keys and values in span attributes and keep the result within the size
    budget
    (16 KiB when JSON-encoded).

    Args:
        attributes: Attribute mapping, or ``None``.

    Returns:
        A new, JSON-safe dict.
    """
    safe = _safe_value(attributes or {})
    assert isinstance(safe, dict)
    encoded = json.dumps(safe, sort_keys=True, separators=(",", ":")).encode()
    if len(encoded) <= ATTRIBUTES_LIMIT:
        return safe

    bounded: dict[str, Any] = {}
    for key in sorted(safe):
        candidate = {**bounded, key: safe[key]}
        encoded = json.dumps(candidate, sort_keys=True, separators=(",", ":")).encode()
        if len(encoded) > ATTRIBUTES_LIMIT - 64:
            break
        bounded = candidate
    bounded["_truncated"] = True
    return bounded


OMITTED_STATUS_DETAIL = "diagnostic detail omitted"
_EXCEPTION_TYPE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*\.)*([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Timeout))$"
)
_HTTP_STATUS = re.compile(r"^HTTP ([1-5][0-9]{2})$", re.IGNORECASE)
_COUNTED_DETAILS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^([0-9]{1,10}) dead-letter projection item\(s\)$", re.I),
        "{count} dead-letter projection item(s)",
    ),
    (
        re.compile(r"^([0-9]{1,10}) pending item\(s\) with current worker activity$", re.I),
        "{count} pending item(s) with current worker activity",
    ),
    (
        re.compile(r"^([0-9]{1,10}) pending item\(s\) without current worker activity$", re.I),
        "{count} pending item(s) without current worker activity",
    ),
    (
        re.compile(r"^([0-9]{1,10}) catalog orphan\(s\) require maintenance$", re.I),
        "{count} catalog orphan(s) require maintenance",
    ),
    (
        re.compile(r"^([0-9]{1,10}) unbacked event\(s\); freshness unavailable$", re.I),
        "{count} unbacked event(s); freshness unavailable",
    ),
    (
        re.compile(r"^([0-9]{1,10}) unbacked event\(s\) beyond RPO$", re.I),
        "{count} unbacked event(s) beyond RPO",
    ),
    (
        re.compile(r"^([0-9]{1,10}) unbacked event\(s\) within RPO$", re.I),
        "{count} unbacked event(s) within RPO",
    ),
)
_SAFE_STATUS_DETAILS = {
    value.lower(): value
    for value in (
        "aggregate probe deadline exceeded",
        "backup is current",
        "database query succeeded",
        "disabled by configuration",
        "invalid probe state",
        "no outstanding catalog maintenance",
        "no pending work; idle process liveness unobserved",
        "poll cycle running",
        "Postgres driver unavailable",
        "previous probe still running",
        "probe timeout exceeded",
        "projection status unavailable",
        "unsupported probe kind",
    )
}


def sanitize_status_detail(value: object) -> str:
    """Allow only controlled probe diagnostics; never persist target responses."""

    text = " ".join(str(value).split())
    lowered = text.lower()
    if lowered in _SAFE_STATUS_DETAILS:
        return _SAFE_STATUS_DETAILS[lowered]
    status = _HTTP_STATUS.fullmatch(text)
    if status:
        return f"HTTP {status.group(1)}"
    exception_type = _EXCEPTION_TYPE.fullmatch(text)
    if exception_type:
        return exception_type.group(1)
    for pattern, template in _COUNTED_DETAILS:
        match = pattern.fullmatch(text)
        if match:
            return template.format(count=min(int(match.group(1)), 1_000_000_000))
    return OMITTED_STATUS_DETAIL
