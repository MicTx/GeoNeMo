# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory fake of the monitoring telemetry area (reference application)."""

from __future__ import annotations

from geonemo.client.fakes import _in_time_range
from geonemo.client.telemetry_sanitization import (
    sanitize_attributes,
    sanitize_multiline_text,
    sanitize_text,
)
from geonemo.client.transport import validate_project_id

from .telemetry import (
    ErrorPage,
    ErrorQuery,
    ErrorRecord,
    EventPage,
    EventQuery,
    OperationalEvent,
    TelemetryBatchReceipt,
    TelemetryItemReceipt,
)


class FakeTelemetryClient:
    """In-memory telemetry fake preserving IDs and bounded query behavior."""

    def __init__(self, *, project_id: str = "default") -> None:
        self.project_id = validate_project_id(project_id)
        self._errors: dict[str, ErrorRecord] = {}
        self._events: dict[str, OperationalEvent] = {}

    def ingest_errors(
        self,
        records: list[ErrorRecord] | tuple[ErrorRecord, ...],
    ) -> TelemetryBatchReceipt:
        scoped = tuple(self._sanitize_error(record) for record in records)
        return self._ingest(scoped, self._errors)

    def ingest_error(self, record: ErrorRecord) -> TelemetryItemReceipt:
        return self.ingest_errors([record]).items[0]

    def ingest_events(
        self,
        events: list[OperationalEvent] | tuple[OperationalEvent, ...],
    ) -> TelemetryBatchReceipt:
        scoped = tuple(
            event.model_copy(
                update={
                    "project_id": self.project_id,
                    "message": sanitize_text(event.message),
                    "attributes": sanitize_attributes(event.attributes),
                }
            )
            for event in events
        )
        return self._ingest(scoped, self._events)

    def ingest_event(self, event: OperationalEvent) -> TelemetryItemReceipt:
        return self.ingest_events([event]).items[0]

    def query_errors(self, query: ErrorQuery | None = None) -> ErrorPage:
        selected = query or ErrorQuery()
        records = [
            record
            for record in self._errors.values()
            if _in_time_range(record.timestamp, selected.from_time, selected.to_time)
            and all(
                expected is None or getattr(record, field) == expected
                for field, expected in (
                    ("project_id", selected.project_id),
                    ("severity", selected.severity),
                    ("component", selected.component),
                    ("trace_id", selected.trace_id),
                    ("span_id", selected.span_id),
                    ("request_id", selected.request_id),
                    ("run_id", selected.run_id),
                    ("session_id", selected.session_id),
                    ("service_id", selected.service_id),
                    ("job_id", selected.job_id),
                    ("id", selected.error_id),
                )
            )
        ]
        records.sort(key=lambda item: (item.timestamp, item.id), reverse=True)
        return ErrorPage(
            items=tuple(records[selected.offset : selected.offset + selected.limit]),
            limit=selected.limit,
            offset=selected.offset,
            total=len(records),
        )

    def get_error(self, error_id: str) -> ErrorRecord | None:
        return self._errors.get(error_id)

    def query_events(self, query: EventQuery | None = None) -> EventPage:
        selected = query or EventQuery()
        events = [
            event
            for event in self._events.values()
            if _in_time_range(event.timestamp, selected.from_time, selected.to_time)
            and all(
                expected is None or getattr(event, field) == expected
                for field, expected in (
                    ("project_id", selected.project_id),
                    ("service_id", selected.service_id),
                    ("event_type", selected.event_type),
                    ("outcome", selected.outcome),
                    ("trace_id", selected.trace_id),
                    ("span_id", selected.span_id),
                    ("request_id", selected.request_id),
                    ("run_id", selected.run_id),
                    ("session_id", selected.session_id),
                    ("job_id", selected.job_id),
                    ("error_id", selected.error_id),
                )
            )
        ]
        events.sort(key=lambda item: (item.timestamp, item.id), reverse=True)
        return EventPage(
            items=tuple(events[selected.offset : selected.offset + selected.limit]),
            limit=selected.limit,
            offset=selected.offset,
            total=len(events),
        )

    def get_event(self, event_id: str) -> OperationalEvent | None:
        return self._events.get(event_id)

    def close(self) -> None:
        return None

    def _sanitize_error(self, record: ErrorRecord) -> ErrorRecord:
        causal_chain = tuple(
            {
                "type": sanitize_text(item.get("type", "Exception"), limit=256),
                "message": sanitize_text(item.get("message", "")),
                "module": sanitize_text(item.get("module", ""), limit=256),
            }
            for item in record.causal_chain[:16]
        )
        return record.model_copy(
            update={
                "project_id": self.project_id,
                "message": sanitize_text(record.message),
                "causal_chain": causal_chain,
                "stack_trace": sanitize_multiline_text(record.stack_trace),
            }
        )

    @staticmethod
    def _ingest(records, store) -> TelemetryBatchReceipt:
        if not records:
            raise ValueError("telemetry batches must contain at least one item")
        if len(records) > 500:
            raise ValueError("telemetry batches may contain at most 500 items")
        receipts: list[TelemetryItemReceipt] = []
        for record in records:
            existing = store.get(record.id)
            persisted = existing is None
            store.setdefault(record.id, record)
            receipts.append(TelemetryItemReceipt(id=record.id, persisted=persisted))
        return TelemetryBatchReceipt(
            accepted=len(records),
            persisted=sum(item.persisted for item in receipts),
            items=tuple(receipts),
        )


__all__ = ["FakeTelemetryClient"]
