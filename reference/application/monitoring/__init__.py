# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured telemetry models with lazily loaded persistence helpers."""

from __future__ import annotations

from typing import Any

# The contracts' record and sanitization names, re-exported here for the old package name
# (``geonemo_services.telemetry``, decision P3), load on first use: the part's client areas
# live inside this package, and importing a client area must not import the client package
# while it may still be loading.
_RECORD_NAMES = {
    "MAX_PAGE_LIMIT",
    "MAX_QUERY_OFFSET",
    "MAX_QUERY_RANGE_DAYS",
    "ErrorRecord",
    "OperationalEvent",
    "Severity",
    "capture_telemetry_context",
    "copy_context_callable",
    "current_telemetry_context",
    "normalize_time_range",
    "telemetry_context",
}
_SANITIZATION_NAMES = {"sanitize_attributes", "sanitize_status_detail", "sanitize_text"}


def __getattr__(name: str) -> Any:
    if name in _RECORD_NAMES:
        from geonemo.client import operational_records

        return getattr(operational_records, name)
    if name in _SANITIZATION_NAMES:
        from geonemo.client import telemetry_sanitization

        return getattr(telemetry_sanitization, name)
    if name in {"Page", "ServiceWindowSnapshot", "SummarySnapshot"}:
        from geonemo.core import health

        return getattr(health, name)
    if name in {"InMemoryTelemetryStore", "PostgresTelemetryStore", "TelemetryStore"}:
        from . import store

        return getattr(store, name)
    if name in {"ErrorReporter", "TelemetryEmitter"}:
        from . import reporting

        return getattr(reporting, name)
    raise AttributeError(name)


__all__ = [
    "ErrorRecord",
    "ErrorReporter",
    "InMemoryTelemetryStore",
    "MAX_PAGE_LIMIT",
    "MAX_QUERY_OFFSET",
    "MAX_QUERY_RANGE_DAYS",
    "OperationalEvent",
    "Page",
    "PostgresTelemetryStore",
    "Severity",
    "ServiceWindowSnapshot",
    "SummarySnapshot",
    "TelemetryEmitter",
    "TelemetryStore",
    "capture_telemetry_context",
    "copy_context_callable",
    "current_telemetry_context",
    "normalize_time_range",
    "sanitize_attributes",
    "sanitize_status_detail",
    "sanitize_text",
    "telemetry_context",
]
