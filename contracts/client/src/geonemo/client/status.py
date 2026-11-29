# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Liveness, readiness, service history, and incident client contracts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from urllib.parse import quote

from pydantic import Field, field_validator, model_validator

from ._base import ServiceAreaClient
from ._models import MAX_PAGE_SIZE, MAX_QUERY_OFFSET, WireModel, path_identifier, utc_datetime


class ProbeState(StrEnum):
    """Health state of a probe or service: ``ready``, ``degraded``, ``failed``, ``unknown`` or
    ``disabled``.
    """

    READY = "ready"
    DEGRADED = "degraded"
    FAILED = "failed"
    UNKNOWN = "unknown"
    DISABLED = "disabled"


class HealthCheck(WireModel):
    """Result of one named health check, with detail and latency."""

    name: str
    state: ProbeState
    detail: str = ""
    latency_ms: float | None = Field(default=None, ge=0)


class HealthResponse(WireModel):
    """Liveness or readiness result, with the individual checks behind it."""

    status: ProbeState
    service_id: str = "geonemo-services"
    observed_at: datetime
    live: bool | None = None
    ready: bool | None = None
    checks: tuple[HealthCheck, ...] = ()

    @field_validator("observed_at")
    @classmethod
    def _utc_observed_at(cls, value: datetime) -> datetime:
        normalized = utc_datetime(value, field_name="observed_at")
        assert normalized is not None
        return normalized


class ServiceStatus(WireModel):
    """Current status of one service, with its 24 hour (by default) coverage, availability and state
    proportions.
    """

    service_id: str
    display_name: str
    state: ProbeState
    required: bool = True
    enabled: bool = True
    observed_at: datetime | None = None
    latency_ms: float | None = Field(default=None, ge=0)
    detail: str = ""
    coverage: float | None = Field(default=None, ge=0, le=1)
    availability: float | None = Field(default=None, ge=0, le=1)
    proportions: dict[str, float] = Field(default_factory=dict)
    logs_service_id: str | None = None

    @field_validator("service_id")
    @classmethod
    def _safe_id(cls, value: str) -> str:
        return path_identifier(value, field_name="service id")

    @field_validator("observed_at")
    @classmethod
    def _utc_observed_at(cls, value: datetime | None) -> datetime | None:
        return utc_datetime(value, field_name="observed_at")


class StatusSummary(WireModel):
    """Overall status and every service's status over a window, as returned by ``GET /v1/status``.

    ``monitor_stale`` is true when the monitor has not completed a recent cycle.
    """

    status: ProbeState
    generated_at: datetime
    window: str = "24h"
    services: tuple[ServiceStatus, ...] = ()
    monitor_stale: bool = False
    last_cycle_at: datetime | None = None

    @field_validator("generated_at", "last_cycle_at")
    @classmethod
    def _utc_times(cls, value: datetime | None, info) -> datetime | None:
        return utc_datetime(value, field_name=info.field_name)


class StatusObservation(WireModel):
    """One recorded probe result for a service."""

    service_id: str
    state: ProbeState
    observed_at: datetime
    latency_ms: float = Field(ge=0)
    detail: str = ""

    @field_validator("observed_at")
    @classmethod
    def _utc_observed_at(cls, value: datetime) -> datetime:
        normalized = utc_datetime(value, field_name="observed_at")
        assert normalized is not None
        return normalized


class StatusTimelineSegment(WireModel):
    """A period during which a service stayed in one state."""

    start: datetime
    end: datetime
    state: ProbeState

    @field_validator("start", "end")
    @classmethod
    def _utc_times(cls, value: datetime, info) -> datetime:
        normalized = utc_datetime(value, field_name=info.field_name)
        assert normalized is not None
        return normalized


class StatusHistoryQuery(WireModel):
    """Time range and paging for status history; ``from_time`` must not be after ``to_time``."""

    from_time: datetime | None = None
    to_time: datetime | None = None
    limit: int = Field(default=100, ge=1, le=MAX_PAGE_SIZE)
    offset: int = Field(default=0, ge=0, le=MAX_QUERY_OFFSET)

    @field_validator("from_time", "to_time")
    @classmethod
    def _utc_bounds(cls, value: datetime | None, info) -> datetime | None:
        return utc_datetime(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _valid_range(self) -> StatusHistoryQuery:
        if self.from_time and self.to_time and self.to_time < self.from_time:
            raise ValueError("from_time must not be later than to_time")
        return self


class ServiceHistory(WireModel):
    """A page of probe observations for one service."""

    service_id: str
    items: tuple[StatusObservation, ...] = ()
    limit: int = Field(ge=1, le=MAX_PAGE_SIZE)
    offset: int = Field(ge=0)
    total: int = Field(ge=0)


class ServiceHistoryDetail(ServiceHistory):
    """Service history with the window's coverage, availability, state proportions and timeline."""

    window_start: datetime
    window_end: datetime
    coverage: float = Field(ge=0, le=1)
    availability: float | None = Field(default=None, ge=0, le=1)
    proportions: dict[str, float] = Field(default_factory=dict)
    timeline: tuple[StatusTimelineSegment, ...] = ()

    @field_validator("window_start", "window_end")
    @classmethod
    def _utc_window(cls, value: datetime, info) -> datetime:
        normalized = utc_datetime(value, field_name=info.field_name)
        assert normalized is not None
        return normalized


class Incident(WireModel):
    """An outage of one service, from opening to recovery."""

    incident_id: str
    service_id: str
    opened_at: datetime
    detected_at: datetime
    recovered_at: datetime | None = None
    current_state: ProbeState
    worst_state: ProbeState
    status: str

    @field_validator("opened_at", "detected_at", "recovered_at")
    @classmethod
    def _utc_times(cls, value: datetime | None, info) -> datetime | None:
        return utc_datetime(value, field_name=info.field_name)


class IncidentQuery(StatusHistoryQuery):
    """Status history query that can also filter incidents by service and status."""

    service_id: str | None = None
    status: str | None = None


class IncidentPage(WireModel):
    """A page of incidents."""

    items: tuple[Incident, ...] = ()
    limit: int = Field(ge=1, le=MAX_PAGE_SIZE)
    offset: int = Field(ge=0)
    total: int = Field(ge=0)


class StatusClient(ServiceAreaClient):
    """Read the service plane's public operational health history."""

    def liveness(self) -> HealthResponse:
        """Check that the service process is alive (``GET /v1/health/live``).

        Returns:
            The ``HealthResponse``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "GET",
            "/v1/health/live",
            HealthResponse,
            operation="service liveness",
        )
        assert isinstance(result, HealthResponse)
        return result

    def readiness(self) -> HealthResponse:
        """Check that the service is ready (``GET /v1/health/ready``).

        An HTTP 503 response is returned as a ``HealthResponse`` rather than raised.

        Returns:
            The ``HealthResponse``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "GET",
            "/v1/health/ready",
            HealthResponse,
            operation="service readiness",
            accepted_statuses=(503,),
        )
        assert isinstance(result, HealthResponse)
        return result

    def summary(self, *, window: str = "24h") -> StatusSummary:
        """Summarize the status of all services (``GET /v1/status``).

        Args:
            window: Time window to summarize, such as ``24h``.

        Returns:
            The ``StatusSummary``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "GET",
            "/v1/status",
            StatusSummary,
            operation="service status summary",
            params={"window": window},
        )
        assert isinstance(result, StatusSummary)
        return result

    def history(
        self,
        service_id: str,
        query: StatusHistoryQuery | None = None,
    ) -> ServiceHistory:
        """List probe observations for one service (``GET
        /v1/status/services/{service_id}/history``).

        Args:
            service_id: Service identifier.
            query: Time range and paging; defaults to the first 100 observations.

        Returns:
            A ``ServiceHistory`` page.

        Raises:
            ValueError: If ``service_id`` is not a safe identifier.
            ServicesNotFoundError: If the service is unknown.
            ServicesClientError: On other transport or HTTP failures.
        """
        validated = path_identifier(service_id, field_name="service id")
        selected = query or StatusHistoryQuery()
        result = self._transport.request_json(
            "GET",
            f"/v1/status/services/{quote(validated, safe='')}/history",
            ServiceHistory,
            operation="service status history",
            params=_query_params(selected),
        )
        assert isinstance(result, ServiceHistory)
        return result

    def history_detail(
        self,
        service_id: str,
        query: StatusHistoryQuery | None = None,
    ) -> ServiceHistoryDetail:
        """Get a service's history with coverage and timeline (``GET
        /v1/status/services/{service_id}/history-detail``).

        Args:
            service_id: Service identifier.
            query: Time range and paging; defaults to the first 100 observations.

        Returns:
            A ``ServiceHistoryDetail``.

        Raises:
            ValueError: If ``service_id`` is not a safe identifier.
            ServicesNotFoundError: If the service is unknown.
            ServicesClientError: On other transport or HTTP failures.
        """
        validated = path_identifier(service_id, field_name="service id")
        selected = query or StatusHistoryQuery()
        result = self._transport.request_json(
            "GET",
            f"/v1/status/services/{quote(validated, safe='')}/history-detail",
            ServiceHistoryDetail,
            operation="detailed service status history",
            params=_query_params(selected),
        )
        assert isinstance(result, ServiceHistoryDetail)
        return result

    def incidents(self, query: IncidentQuery | None = None) -> IncidentPage:
        """List service incidents (``GET /v1/status/incidents``).

        Args:
            query: Time range, paging and optional service or status filter.

        Returns:
            An ``IncidentPage``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        selected = query or IncidentQuery()
        result = self._transport.request_json(
            "GET",
            "/v1/status/incidents",
            IncidentPage,
            operation="service incident query",
            params=_query_params(selected),
        )
        assert isinstance(result, IncidentPage)
        return result


def _query_params(query: StatusHistoryQuery) -> dict[str, str | int]:
    values = query.model_dump(exclude_none=True)
    result: dict[str, str | int] = {}
    for key, value in values.items():
        wire_key = {"from_time": "from", "to_time": "to"}.get(key, key)
        result[wire_key] = value.isoformat() if isinstance(value, datetime) else value
    return result


__all__ = [
    "HealthCheck",
    "HealthResponse",
    "Incident",
    "IncidentPage",
    "IncidentQuery",
    "ProbeState",
    "ServiceHistory",
    "ServiceHistoryDetail",
    "ServiceStatus",
    "StatusClient",
    "StatusHistoryQuery",
    "StatusObservation",
    "StatusTimelineSegment",
    "StatusSummary",
]
