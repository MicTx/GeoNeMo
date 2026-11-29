# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned bounded telemetry ingestion and query routes."""

from __future__ import annotations

import base64
import binascii
import logging
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from geonemo.client._models import bounded_encoded_json, bounded_json
from geonemo.client.operational_records import MAX_QUERY_OFFSET, ErrorRecord, OperationalEvent
from geonemo.core.api.deps import RuntimeDep
from geonemo.reference.application.monitoring.client.telemetry import (
    ErrorPage,
    EventPage,
    TelemetryBatchReceipt,
)
from geonemo.reference.application.monitoring.client.telemetry import (
    ErrorRecord as PublicErrorRecord,
)
from geonemo.reference.application.monitoring.client.telemetry import (
    OperationalEvent as PublicOperationalEvent,
)
from geonemo.reference.application.monitoring.store import TelemetryStore

_LOG = logging.getLogger("geonemo_services.telemetry.api")
_SAFE_ID = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
_PROJECT_ID = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
StoreResolver = Callable[[Any], TelemetryStore | None]
_QUEUE_METRIC_ALIAS = "agent-event-queues-legacy-"


def _public_event(event: OperationalEvent) -> dict[str, Any]:
    payload = event.to_dict()
    if event.id.startswith("agent-event-queues:"):
        # First-release queue observations used timestamp IDs containing colons.
        # Keep the stored records intact and expose a reversible, safe locator.
        encoded = base64.urlsafe_b64encode(event.id.encode()).decode().rstrip("=")
        payload["id"] = _QUEUE_METRIC_ALIAS + encoded
    return payload


def _legacy_queue_id(public_id: str) -> str | None:
    if not public_id.startswith(_QUEUE_METRIC_ALIAS):
        return None
    encoded = public_id.removeprefix(_QUEUE_METRIC_ALIAS)
    try:
        raw = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
        identifier = raw.decode()
    except (ValueError, UnicodeError, binascii.Error):
        return None
    if identifier.startswith("agent-event-queues:") and (
        base64.urlsafe_b64encode(raw).decode().rstrip("=") == encoded
    ):
        return identifier
    return None


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _ErrorInput(_ApiModel):
    id: str = Field(pattern=_SAFE_ID)
    timestamp: datetime
    severity: Literal["warning", "error", "critical"]
    component: str = Field(max_length=128)
    operation: str = Field(max_length=256)
    exception_type: str = Field(max_length=256)
    message: str = Field(max_length=16_384)
    causal_chain: tuple[dict[str, str], ...] = Field(default=(), max_length=16)
    stack_trace: str = Field(default="", max_length=1_000_000)
    project_id: str | None = Field(
        default=None,
        max_length=128,
        description=(
            "Ignored on ingestion; the validated X-GeoNemo-Project-ID request metadata wins."
        ),
    )
    request_id: str | None = Field(default=None, max_length=2_048)
    run_id: str | None = Field(default=None, max_length=2_048)
    session_id: str | None = Field(default=None, max_length=2_048)
    service_id: str | None = Field(default=None, max_length=128)
    job_id: str | None = Field(default=None, max_length=2_048)
    trace_id: str | None = Field(default=None, max_length=128)
    span_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def _bounded(self) -> _ErrorInput:
        bounded_json(self.model_dump(mode="json"), field_name="error record")
        return self


class _ErrorBatch(_ApiModel):
    items: tuple[_ErrorInput, ...] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _bounded(self) -> _ErrorBatch:
        bounded_encoded_json(
            self.model_dump(mode="json"),
            field_name="error telemetry batch",
        )
        return self


class _EventInput(_ApiModel):
    id: str = Field(pattern=_SAFE_ID)
    timestamp: datetime
    event_type: str = Field(max_length=128)
    severity: str = Field(default="info", max_length=32)
    service_id: str = Field(max_length=128)
    component: str = Field(max_length=128)
    operation: str = Field(max_length=256)
    outcome: str = Field(max_length=64)
    message: str = Field(max_length=16_384)
    project_id: str | None = Field(
        default=None,
        max_length=128,
        description=(
            "Ignored on ingestion; the validated X-GeoNemo-Project-ID request metadata wins."
        ),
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

    @model_validator(mode="after")
    def _bounded(self) -> _EventInput:
        bounded_json(self.model_dump(mode="json"), field_name="operational event")
        return self


class _EventBatch(_ApiModel):
    items: tuple[_EventInput, ...] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _bounded(self) -> _EventBatch:
        bounded_encoded_json(
            self.model_dump(mode="json"),
            field_name="operational event batch",
        )
        return self


def _store(runtime: Any, resolver: StoreResolver | None) -> TelemetryStore | None:
    try:
        return resolver(runtime) if resolver is not None else runtime.telemetry_store
    except Exception:  # noqa: BLE001 - ingestion remains best effort
        return None


def _required_store(runtime: Any, resolver: StoreResolver | None) -> TelemetryStore:
    store = _store(runtime, resolver)
    if store is None:
        raise HTTPException(status_code=503, detail="telemetry store is unavailable")
    return store


def _report(runtime: Any, exc: BaseException, operation: str) -> None:
    reporter = getattr(runtime, "error_reporter", None)
    if reporter is not None:
        reporter.capture(exc, component="telemetry-api", operation=operation)


def _receipt(records: list[Any], append: Callable[[Any], bool] | None) -> dict[str, Any]:
    items: list[dict[str, object]] = []
    persisted = 0
    for record in records:
        stored = False
        if append is not None:
            try:
                stored = append(record)
                persisted += int(stored)
            except Exception:  # noqa: BLE001 - telemetry ingestion is explicitly best effort
                _LOG.warning("telemetry record persistence failed [%s]", record.id)
        items.append({"id": record.id, "persisted": stored})
    return {"accepted": len(records), "persisted": persisted, "items": items}


def create_telemetry_router(
    store_resolver: StoreResolver | None = None,
) -> APIRouter:
    """Create routes resolved from ``RuntimeDep`` or an injected store resolver."""

    api = APIRouter(prefix="/v1/telemetry", tags=["telemetry"])

    @api.post(
        "/errors/batch",
        status_code=202,
        operation_id="ingestTelemetryErrors",
        response_model=TelemetryBatchReceipt,
        summary="Ingest telemetry errors",
    )
    def ingest_errors(
        request: _ErrorBatch,
        http_request: Request,
        runtime: RuntimeDep,
    ) -> dict[str, Any]:
        """Accepts a batch of 1 to 500 error records and returns 202 with a receipt. Each record is
        tagged with the caller's project. Returns 422 for an invalid or oversized batch.
        """
        try:
            records = [
                ErrorRecord.from_mapping(
                    {
                        **item.model_dump(),
                        "project_id": http_request.state.project_id,
                    }
                )
                for item in request.items
            ]
        except (TypeError, ValueError) as exc:
            _report(runtime, exc, "ingest-errors-validation")
            raise HTTPException(status_code=422, detail="invalid error telemetry batch") from exc
        store = _store(runtime, store_resolver)
        return _receipt(records, store.append_error if store is not None else None)

    @api.get(
        "/errors",
        operation_id="queryTelemetryErrors",
        response_model=ErrorPage,
        summary="List telemetry errors",
    )
    def query_errors(
        runtime: RuntimeDep,
        severity: Literal["warning", "error", "critical"] | None = None,
        component: str | None = Query(default=None, max_length=128),
        project_id: str | None = Query(
            default=None,
            max_length=128,
            pattern=_PROJECT_ID,
            description="Exact organizational metadata match; not an authorization boundary.",
        ),
        trace_id: str | None = Query(default=None, max_length=128),
        span_id: str | None = Query(default=None, max_length=128),
        request_id: str | None = Query(default=None, max_length=2_048),
        run_id: str | None = Query(default=None, max_length=2_048),
        session_id: str | None = Query(default=None, max_length=2_048),
        service_id: str | None = Query(default=None, max_length=128),
        job_id: str | None = Query(default=None, max_length=2_048),
        error_id: str | None = Query(default=None, max_length=128),
        from_time: datetime | None = Query(default=None, alias="from"),
        to_time: datetime | None = Query(default=None, alias="to"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=MAX_QUERY_OFFSET),
    ) -> dict[str, Any]:
        """Lists error records filtered by severity, component, service, project, trace, span,
        request, run, session, job, error ID and time range, paged by `limit` (at most 500) and
        `offset`. `project_id` is a metadata match, not an authorization boundary.
        """
        try:
            page = _required_store(runtime, store_resolver).list_errors(
                severity=severity,
                component=component,
                project_id=project_id,
                trace_id=trace_id,
                span_id=span_id,
                request_id=request_id,
                run_id=run_id,
                session_id=session_id,
                service_id=service_id,
                job_id=job_id,
                error_id=error_id,
                from_time=from_time,
                to_time=to_time,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            _report(runtime, exc, "query-errors-validation")
            raise HTTPException(status_code=422, detail="invalid telemetry query") from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - do not expose backend details
            _report(runtime, exc, "query-errors")
            raise HTTPException(status_code=503, detail="telemetry store is unavailable") from exc
        return {
            "items": [item.to_dict(detail=False) for item in page.items],
            "limit": page.limit,
            "offset": page.offset,
            "total": page.total,
        }

    @api.get(
        "/errors/{error_id}",
        operation_id="getTelemetryError",
        response_model=PublicErrorRecord,
        summary="Get telemetry error",
    )
    def get_error(
        error_id: Annotated[str, Path(pattern=_SAFE_ID, max_length=128)],
        runtime: RuntimeDep,
    ) -> dict[str, Any]:
        """Returns one error record by ID. Returns 404 when it does not exist."""
        try:
            record = _required_store(runtime, store_resolver).get_error(error_id)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            _report(runtime, exc, "get-error")
            raise HTTPException(status_code=503, detail="telemetry store is unavailable") from exc
        if record is None:
            raise HTTPException(status_code=404, detail="error record not found")
        return record.to_dict()

    @api.post(
        "/events/batch",
        status_code=202,
        operation_id="ingestTelemetryEvents",
        response_model=TelemetryBatchReceipt,
        summary="Ingest telemetry events",
    )
    def ingest_events(
        request: _EventBatch,
        http_request: Request,
        runtime: RuntimeDep,
    ) -> dict[str, Any]:
        """Accepts a batch of 1 to 500 operational events and returns 202 with a receipt. Each event
        is tagged with the caller's project. Returns 422 for an invalid or oversized batch.
        """
        try:
            events = [
                OperationalEvent.from_mapping(
                    {
                        **item.model_dump(),
                        "project_id": http_request.state.project_id,
                    }
                )
                for item in request.items
            ]
        except (TypeError, ValueError) as exc:
            _report(runtime, exc, "ingest-events-validation")
            raise HTTPException(status_code=422, detail="invalid operational event batch") from exc
        store = _store(runtime, store_resolver)
        return _receipt(events, store.append_event if store is not None else None)

    @api.get(
        "/events",
        operation_id="queryTelemetryEvents",
        response_model=EventPage,
        summary="List telemetry events",
    )
    def query_events(
        runtime: RuntimeDep,
        service_id: str | None = Query(default=None, max_length=128),
        event_type: str | None = Query(default=None, max_length=128),
        outcome: str | None = Query(default=None, max_length=64),
        project_id: str | None = Query(
            default=None,
            max_length=128,
            pattern=_PROJECT_ID,
            description="Exact organizational metadata match; not an authorization boundary.",
        ),
        trace_id: str | None = Query(default=None, max_length=128),
        span_id: str | None = Query(default=None, max_length=128),
        request_id: str | None = Query(default=None, max_length=2_048),
        run_id: str | None = Query(default=None, max_length=2_048),
        session_id: str | None = Query(default=None, max_length=2_048),
        job_id: str | None = Query(default=None, max_length=2_048),
        error_id: str | None = Query(default=None, max_length=128),
        from_time: datetime | None = Query(default=None, alias="from"),
        to_time: datetime | None = Query(default=None, alias="to"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=MAX_QUERY_OFFSET),
    ) -> dict[str, Any]:
        """Lists operational events filtered by service, event type, outcome, project, trace, span,
        request, run, session, job, error ID and time range, paged by `limit` (at most 500) and
        `offset`. `project_id` is a metadata match, not an authorization boundary.
        """
        try:
            page = _required_store(runtime, store_resolver).list_events(
                service_id=service_id,
                event_type=event_type,
                outcome=outcome,
                project_id=project_id,
                trace_id=trace_id,
                span_id=span_id,
                request_id=request_id,
                run_id=run_id,
                session_id=session_id,
                job_id=job_id,
                error_id=error_id,
                from_time=from_time,
                to_time=to_time,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            _report(runtime, exc, "query-events-validation")
            raise HTTPException(status_code=422, detail="invalid telemetry query") from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            _report(runtime, exc, "query-events")
            raise HTTPException(status_code=503, detail="telemetry store is unavailable") from exc
        return {
            "items": [_public_event(item) for item in page.items],
            "limit": page.limit,
            "offset": page.offset,
            "total": page.total,
        }

    @api.get(
        "/events/{event_id}",
        operation_id="getTelemetryEvent",
        response_model=PublicOperationalEvent,
        summary="Get telemetry event",
    )
    def get_event(
        event_id: Annotated[str, Path(pattern=_SAFE_ID, max_length=128)],
        runtime: RuntimeDep,
    ) -> dict[str, Any]:
        """Returns one operational event by ID. Returns 404 when it does not exist."""
        try:
            event = _required_store(runtime, store_resolver).get_event(event_id)
            if event is None and (legacy_id := _legacy_queue_id(event_id)):
                event = _required_store(runtime, store_resolver).get_event(legacy_id)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            _report(runtime, exc, "get-event")
            raise HTTPException(status_code=503, detail="telemetry store is unavailable") from exc
        if event is None:
            raise HTTPException(status_code=404, detail="operational event not found")
        return _public_event(event)

    return api


router = create_telemetry_router()

__all__ = ["create_telemetry_router", "router"]
