# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured error and operational-event ingestion/query contracts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Self
from urllib.parse import quote
from uuid import uuid4

from pydantic import Field, field_validator, model_validator

from geonemo.client._base import ServiceAreaClient
from geonemo.client._models import (
    MAX_PAGE_SIZE,
    MAX_PUBLIC_TEXT_LENGTH,
    MAX_QUERY_OFFSET,
    WireModel,
    bounded_encoded_json,
    bounded_json,
    json_payload,
    path_identifier,
    utc_datetime,
)
from geonemo.client.transport import validate_project_id

MAX_QUERY_RANGE_DAYS = 90


class ErrorRecord(WireModel):
    id: str
    timestamp: datetime
    severity: Literal["warning", "error", "critical"]
    component: str = Field(max_length=128)
    operation: str = Field(max_length=256)
    exception_type: str = Field(max_length=256)
    message: str = Field(max_length=16_384)
    causal_chain: tuple[dict[str, str], ...] = Field(default=(), max_length=16)
    stack_trace: str = Field(default="", max_length=MAX_PUBLIC_TEXT_LENGTH)
    project_id: str = Field(
        default="default",
        max_length=128,
        description="Organizational metadata only; not an authorization or tenant boundary.",
    )
    request_id: str | None = Field(default=None, max_length=2_048)
    run_id: str | None = Field(default=None, max_length=2_048)
    session_id: str | None = Field(default=None, max_length=2_048)
    service_id: str | None = Field(default=None, max_length=128)
    job_id: str | None = Field(default=None, max_length=2_048)
    trace_id: str | None = Field(default=None, max_length=128)
    span_id: str | None = Field(default=None, max_length=128)

    @field_validator("project_id")
    @classmethod
    def _safe_project_id(cls, value: str) -> str:
        return validate_project_id(value)

    @field_validator("id")
    @classmethod
    def _safe_id(cls, value: str) -> str:
        return path_identifier(value, field_name="error id")

    @field_validator("timestamp")
    @classmethod
    def _utc_timestamp(cls, value: datetime) -> datetime:
        normalized = utc_datetime(value, field_name="timestamp")
        assert normalized is not None
        return normalized

    @model_validator(mode="after")
    def _bounded_payload(self) -> ErrorRecord:
        bounded_json(self.model_dump(mode="json"), field_name="error record")
        return self

    @classmethod
    def create(
        cls,
        *,
        severity: Literal["warning", "error", "critical"],
        component: str,
        operation: str,
        exception_type: str,
        message: str,
        timestamp: datetime | None = None,
        **correlation: Any,
    ) -> ErrorRecord:
        return cls(
            id=f"err_{uuid4().hex}",
            timestamp=timestamp or datetime.now(UTC),
            severity=severity,
            component=component,
            operation=operation,
            exception_type=exception_type,
            message=message,
            **correlation,
        )


class OperationalEvent(WireModel):
    id: str
    timestamp: datetime
    event_type: str = Field(max_length=128)
    severity: str = Field(default="info", max_length=32)
    service_id: str = Field(max_length=128)
    component: str = Field(max_length=128)
    operation: str = Field(max_length=256)
    outcome: str = Field(max_length=64)
    message: str = Field(max_length=16_384)
    project_id: str = Field(
        default="default",
        max_length=128,
        description="Organizational metadata only; not an authorization or tenant boundary.",
    )
    request_id: str | None = Field(default=None, max_length=2_048)
    run_id: str | None = Field(default=None, max_length=2_048)
    session_id: str | None = Field(default=None, max_length=2_048)
    job_id: str | None = Field(default=None, max_length=2_048)
    error_id: str | None = Field(default=None, max_length=128)
    trace_id: str | None = Field(default=None, max_length=128)
    span_id: str | None = Field(default=None, max_length=128)
    duration_ms: float | None = Field(default=None, ge=0)
    retry_count: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    attributes: dict[str, Any] = Field(default_factory=dict, max_length=256)

    @field_validator("project_id")
    @classmethod
    def _safe_project_id(cls, value: str) -> str:
        return validate_project_id(value)

    @field_validator("id")
    @classmethod
    def _safe_id(cls, value: str) -> str:
        return path_identifier(value, field_name="event id")

    @field_validator("timestamp")
    @classmethod
    def _utc_timestamp(cls, value: datetime) -> datetime:
        normalized = utc_datetime(value, field_name="timestamp")
        assert normalized is not None
        return normalized

    @model_validator(mode="after")
    def _bounded_payload(self) -> OperationalEvent:
        bounded_json(self.model_dump(mode="json"), field_name="operational event")
        return self

    @classmethod
    def create(
        cls,
        *,
        event_type: str,
        service_id: str,
        component: str,
        operation: str,
        outcome: str,
        message: str,
        severity: str = "info",
        timestamp: datetime | None = None,
        **values: Any,
    ) -> OperationalEvent:
        return cls(
            id=f"evt_{uuid4().hex}",
            timestamp=timestamp or datetime.now(UTC),
            event_type=event_type,
            service_id=service_id,
            component=component,
            operation=operation,
            outcome=outcome,
            message=message,
            severity=severity,
            **values,
        )


class TelemetryItemReceipt(WireModel):
    id: str
    persisted: bool


class TelemetryBatchReceipt(WireModel):
    accepted: int = Field(ge=0)
    persisted: int = Field(ge=0)
    items: tuple[TelemetryItemReceipt, ...] = ()

    @model_validator(mode="after")
    def _consistent_counts(self) -> TelemetryBatchReceipt:
        if self.persisted > self.accepted:
            raise ValueError("persisted must not exceed accepted")
        if len(self.items) != self.accepted:
            raise ValueError("receipt items must match accepted count")
        if sum(item.persisted for item in self.items) != self.persisted:
            raise ValueError("receipt persisted count must match item receipts")
        return self


class ErrorBatch(WireModel):
    items: tuple[ErrorRecord, ...] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _bounded_batch(self) -> ErrorBatch:
        bounded_encoded_json(
            self.model_dump(mode="json"),
            field_name="error telemetry batch",
        )
        return self


class EventBatch(WireModel):
    items: tuple[OperationalEvent, ...] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _bounded_batch(self) -> EventBatch:
        bounded_encoded_json(
            self.model_dump(mode="json"),
            field_name="operational event batch",
        )
        return self


class TelemetryQuery(WireModel):
    from_time: datetime | None = None
    to_time: datetime | None = None
    limit: int = Field(default=100, ge=1, le=MAX_PAGE_SIZE)
    offset: int = Field(default=0, ge=0, le=MAX_QUERY_OFFSET)

    @field_validator("from_time", "to_time")
    @classmethod
    def _utc_bounds(cls, value: datetime | None, info) -> datetime | None:
        return utc_datetime(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _valid_window(self) -> Self:
        if self.from_time and self.to_time:
            if self.to_time < self.from_time:
                raise ValueError("from_time must not be later than to_time")
            if self.to_time - self.from_time > timedelta(days=MAX_QUERY_RANGE_DAYS):
                raise ValueError(f"time range must not exceed {MAX_QUERY_RANGE_DAYS} days")
        return self


class ErrorQuery(TelemetryQuery):
    project_id: str | None = Field(default=None, max_length=128)
    severity: Literal["warning", "error", "critical"] | None = None
    component: str | None = Field(default=None, max_length=128)
    trace_id: str | None = Field(default=None, max_length=128)
    span_id: str | None = Field(default=None, max_length=128)
    request_id: str | None = Field(default=None, max_length=2_048)
    run_id: str | None = Field(default=None, max_length=2_048)
    session_id: str | None = Field(default=None, max_length=2_048)
    service_id: str | None = Field(default=None, max_length=128)
    job_id: str | None = Field(default=None, max_length=2_048)
    error_id: str | None = Field(default=None, max_length=128)

    @field_validator("project_id")
    @classmethod
    def _safe_project_id(cls, value: str | None) -> str | None:
        return validate_project_id(value) if value is not None else None


class EventQuery(TelemetryQuery):
    project_id: str | None = Field(default=None, max_length=128)
    service_id: str | None = Field(default=None, max_length=128)
    event_type: str | None = Field(default=None, max_length=128)
    outcome: str | None = Field(default=None, max_length=64)
    trace_id: str | None = Field(default=None, max_length=128)
    span_id: str | None = Field(default=None, max_length=128)
    request_id: str | None = Field(default=None, max_length=2_048)
    run_id: str | None = Field(default=None, max_length=2_048)
    session_id: str | None = Field(default=None, max_length=2_048)
    job_id: str | None = Field(default=None, max_length=2_048)
    error_id: str | None = Field(default=None, max_length=128)

    @field_validator("project_id")
    @classmethod
    def _safe_project_id(cls, value: str | None) -> str | None:
        return validate_project_id(value) if value is not None else None


class ErrorPage(WireModel):
    items: tuple[ErrorRecord, ...] = ()
    limit: int = Field(ge=1, le=MAX_PAGE_SIZE)
    offset: int = Field(ge=0)
    total: int = Field(ge=0)


class EventPage(WireModel):
    items: tuple[OperationalEvent, ...] = ()
    limit: int = Field(ge=1, le=MAX_PAGE_SIZE)
    offset: int = Field(ge=0)
    total: int = Field(ge=0)


class TelemetryClient(ServiceAreaClient):
    """Ingest and query bounded structured diagnostics and events."""

    def ingest_errors(
        self,
        records: list[ErrorRecord] | tuple[ErrorRecord, ...],
    ) -> TelemetryBatchReceipt:
        batch = ErrorBatch(items=tuple(records))
        result = self._transport.request_json(
            "POST",
            "/v1/telemetry/errors/batch",
            TelemetryBatchReceipt,
            operation="error telemetry ingestion",
            json=json_payload(batch),
        )
        assert isinstance(result, TelemetryBatchReceipt)
        return result

    def ingest_error(self, record: ErrorRecord) -> TelemetryItemReceipt:
        return self.ingest_errors([record]).items[0]

    def ingest_events(
        self,
        events: list[OperationalEvent] | tuple[OperationalEvent, ...],
    ) -> TelemetryBatchReceipt:
        batch = EventBatch(items=tuple(events))
        result = self._transport.request_json(
            "POST",
            "/v1/telemetry/events/batch",
            TelemetryBatchReceipt,
            operation="operational event ingestion",
            json=json_payload(batch),
        )
        assert isinstance(result, TelemetryBatchReceipt)
        return result

    def ingest_event(self, event: OperationalEvent) -> TelemetryItemReceipt:
        return self.ingest_events([event]).items[0]

    def query_errors(self, query: ErrorQuery | None = None) -> ErrorPage:
        selected = query or ErrorQuery()
        result = self._transport.request_json(
            "GET",
            "/v1/telemetry/errors",
            ErrorPage,
            operation="error telemetry query",
            params=_query_params(selected),
        )
        assert isinstance(result, ErrorPage)
        return result

    def get_error(self, error_id: str) -> ErrorRecord | None:
        validated = path_identifier(error_id, field_name="error id")
        result = self._transport.request_json(
            "GET",
            f"/v1/telemetry/errors/{quote(validated, safe='')}",
            ErrorRecord,
            operation="error telemetry read",
            allow_not_found=True,
        )
        assert result is None or isinstance(result, ErrorRecord)
        return result

    def query_events(self, query: EventQuery | None = None) -> EventPage:
        selected = query or EventQuery()
        result = self._transport.request_json(
            "GET",
            "/v1/telemetry/events",
            EventPage,
            operation="operational event query",
            params=_query_params(selected),
        )
        assert isinstance(result, EventPage)
        return result

    def get_event(self, event_id: str) -> OperationalEvent | None:
        validated = path_identifier(event_id, field_name="event id")
        result = self._transport.request_json(
            "GET",
            f"/v1/telemetry/events/{quote(validated, safe='')}",
            OperationalEvent,
            operation="operational event read",
            allow_not_found=True,
        )
        assert result is None or isinstance(result, OperationalEvent)
        return result


def _query_params(query: TelemetryQuery) -> dict[str, str | int]:
    values = query.model_dump(exclude_none=True)
    result: dict[str, str | int] = {}
    for key, value in values.items():
        wire_key = {"from_time": "from", "to_time": "to"}.get(key, key)
        result[wire_key] = value.isoformat() if isinstance(value, datetime) else value
    return result


__all__ = [
    "ErrorBatch",
    "ErrorPage",
    "ErrorQuery",
    "ErrorRecord",
    "EventBatch",
    "EventPage",
    "EventQuery",
    "MAX_PAGE_SIZE",
    "MAX_QUERY_OFFSET",
    "MAX_QUERY_RANGE_DAYS",
    "OperationalEvent",
    "TelemetryBatchReceipt",
    "TelemetryClient",
    "TelemetryItemReceipt",
    "TelemetryQuery",
]
