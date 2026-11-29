# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small compatibility surface for best-effort internal error reporting.

API-originated structured records are handled by :mod:`geonemo_services.telemetry`.
This reporter keeps canonical GKB operations independent of telemetry failures:
it emits a structured log and optionally forwards to a configured store.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import Any, Protocol


class Severity(StrEnum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class ErrorStore(Protocol):
    def capture_internal_error(self, record: dict[str, Any]) -> None: ...


class ErrorReporter:
    """Best-effort reporter; reporting failures never mask service behavior."""

    def __init__(self, store: ErrorStore | None = None) -> None:
        self.store = store
        self.logger = logging.getLogger("geonemo_services")

    def capture(
        self,
        error: BaseException,
        *,
        component: str,
        operation: str,
        severity: Severity = Severity.ERROR,
        **context: Any,
    ) -> None:
        record = {
            "component": component,
            "operation": operation,
            "severity": str(severity),
            "error_type": type(error).__name__,
            "message": str(error),
            "context": context,
        }
        log = self.logger.warning if severity == Severity.WARNING else self.logger.error
        log("service operation failed", extra={"geonemo": record})
        if self.store is not None:
            try:
                self.store.capture_internal_error(record)
            except Exception:  # noqa: BLE001 - error reporting is explicitly best effort
                self.logger.debug("structured error forwarding failed", exc_info=True)
