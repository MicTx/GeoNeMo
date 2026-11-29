# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Best-effort local emitters backed by the centralized telemetry contract."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from geonemo.client.operational_records import (
    ErrorRecord,
    OperationalEvent,
    Severity,
    current_telemetry_context,
    utc_now,
)

from .store import TelemetryStore

_EVENT_LOG = logging.getLogger("geonemo_services.telemetry")
_ERROR_LOG = logging.getLogger("geonemo_services.errors")
_ERROR_RECORD_ATTR = "_geonemo_error_record"
_ERROR_ID_NOTE = "GeoNeMo diagnostic error ID: "
_RETRY_COUNT_ATTR = "_geonemo_retry_count"
_RETRY_COUNT_NOTE = "GeoNeMo provider retry count: "


def _exception_chain(exc: BaseException):
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__suppress_context__:
            current = None
        else:
            current = current.__context__


def _attached_record(exc: BaseException) -> ErrorRecord | None:
    for current in _exception_chain(exc):
        record = getattr(current, _ERROR_RECORD_ATTR, None)
        if isinstance(record, ErrorRecord):
            return record
    return None


def _attached_error_id(exc: BaseException) -> str | None:
    for current in _exception_chain(exc):
        for note in getattr(current, "__notes__", ()):
            if note.startswith(_ERROR_ID_NOTE):
                return note.removeprefix(_ERROR_ID_NOTE).strip() or None
    return None


def _attached_retry_count(exc: BaseException) -> int | None:
    found: list[int] = []
    for current in _exception_chain(exc):
        value = getattr(current, _RETRY_COUNT_ATTR, None)
        if isinstance(value, int) and value > 0:
            found.append(value)
        for note in getattr(current, "__notes__", ()):
            if not note.startswith(_RETRY_COUNT_NOTE):
                continue
            try:
                value = int(note.removeprefix(_RETRY_COUNT_NOTE).strip())
            except ValueError:
                continue
            if value > 0:
                found.append(value)
    return max(found, default=None)


def _attach_record(exc: BaseException, record: ErrorRecord) -> None:
    for current in _exception_chain(exc):
        try:
            setattr(current, _ERROR_RECORD_ATTR, record)
        except Exception:  # noqa: BLE001 - extension exceptions may reject attributes
            pass
    note = f"{_ERROR_ID_NOTE}{record.id}"
    try:
        if note not in getattr(exc, "__notes__", ()):
            exc.add_note(note)
    except Exception:  # noqa: BLE001 - diagnostic attachment is best effort
        pass


class TelemetryEmitter:
    """Emit a bounded event without allowing observability to break application work."""

    def __init__(self, store: TelemetryStore | None) -> None:
        self.store = store

    def emit(self, **values: Any) -> OperationalEvent:
        try:
            event = OperationalEvent.create(**values)
        except Exception as exc:  # noqa: BLE001 - malformed telemetry is data
            event = OperationalEvent(
                id="",
                timestamp=utc_now(),
                event_type="telemetry_failure",
                severity="warning",
                service_id="geonemo-services",
                component="telemetry",
                operation="event.normalize",
                outcome="degraded",
                message="Could not normalize an operational event",
                attributes={"exception_type": type(exc).__name__},
            )
        try:
            level = {
                "info": logging.INFO,
                "warning": logging.WARNING,
                "error": logging.ERROR,
                "critical": logging.CRITICAL,
            }.get(event.severity, logging.INFO)
            _EVENT_LOG.log(
                level,
                "%s %s %s [%s]",
                event.service_id,
                event.operation,
                event.outcome,
                event.id,
                extra={"operational_event": event.to_dict()},
            )
        except Exception:  # noqa: BLE001 - telemetry is never fatal
            pass
        try:
            if self.store is not None:
                self.store.append_event(event)
        except Exception:  # noqa: BLE001 - persistence is independently best effort
            pass
        return event


class ErrorReporter:
    """Capture correlated exceptions once across nested re-reporting boundaries."""

    def __init__(
        self,
        store: TelemetryStore | None,
        event_emitter: TelemetryEmitter | None = None,
    ) -> None:
        self.store = store
        self.event_emitter = event_emitter

    def capture(
        self,
        exc: BaseException,
        *,
        component: str,
        operation: str,
        severity: Severity = Severity.ERROR,
        request_id: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        service_id: str | None = None,
        job_id: str | None = None,
    ) -> ErrorRecord:
        context = current_telemetry_context()
        existing = _attached_record(exc)
        existing_id = existing.id if existing is not None else _attached_error_id(exc)
        if existing is None and existing_id and self.store is not None:
            try:
                existing = self.store.get_error(existing_id)
            except Exception:  # noqa: BLE001 - diagnostics remain best effort
                existing = None

        if existing is None:
            record = ErrorRecord.from_exception(
                exc,
                component=component,
                operation=operation,
                severity=severity,
                request_id=request_id,
                run_id=run_id,
                session_id=session_id,
                service_id=service_id,
                job_id=job_id,
            )
            if existing_id:
                record = replace(record, id=existing_id)
        else:
            selected_severity = (
                severity.value
                if severity is Severity.CRITICAL or existing.severity == Severity.WARNING.value
                else existing.severity
            )
            record = replace(
                existing,
                severity=selected_severity,
                project_id=context.get("project_id") or existing.project_id,
                request_id=request_id or context.get("request_id") or existing.request_id,
                run_id=run_id or context.get("run_id") or existing.run_id,
                session_id=session_id or context.get("session_id") or existing.session_id,
                service_id=service_id or context.get("service_id") or existing.service_id,
                job_id=job_id or context.get("job_id") or existing.job_id,
            )
        _attach_record(exc, record)
        try:
            level = {
                Severity.WARNING: logging.WARNING,
                Severity.ERROR: logging.ERROR,
                Severity.CRITICAL: logging.CRITICAL,
            }[severity]
            _ERROR_LOG.log(
                level,
                "%s %s failed [%s]: %s",
                component,
                operation,
                record.id,
                record.message,
                extra={"error_record": record.to_dict()},
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.store is not None:
                self.store.append_error(record)
        except Exception:  # noqa: BLE001 - reporting is never fatal
            pass
        if existing is None and self.event_emitter is not None:
            retry_count = _attached_retry_count(exc)
            try:
                self.event_emitter.emit(
                    event_type=(
                        "retry_exhausted"
                        if retry_count is not None and retry_count > 1
                        else "warning"
                        if record.severity == Severity.WARNING.value
                        else "failure"
                    ),
                    severity=record.severity,
                    service_id=record.service_id or "geonemo-services",
                    component=record.component,
                    operation=record.operation,
                    outcome=("degraded" if record.severity == Severity.WARNING.value else "failed"),
                    message=(
                        f"{record.exception_type} captured in {record.component}.{record.operation}"
                    ),
                    request_id=record.request_id,
                    run_id=record.run_id,
                    session_id=record.session_id,
                    job_id=record.job_id,
                    error_id=record.id,
                    trace_id=record.trace_id,
                    span_id=record.span_id,
                    retry_count=retry_count,
                )
            except Exception:  # noqa: BLE001
                pass
        return record

    @staticmethod
    def public_message(record: ErrorRecord) -> str:
        return f"{record.exception_type}: {record.message} (error ID: {record.id})"


__all__ = ["ErrorReporter", "TelemetryEmitter"]
