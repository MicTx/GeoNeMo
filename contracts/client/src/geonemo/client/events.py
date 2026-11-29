# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit's read-only event feeds: catalog record changes and GKB publications.

A consumer keeps its own position in each feed and reads the events after it. Catalog
positions are a collection's revisions; GKB positions are a project's sequence. A feed
keeps seven days of events. When the events after a position are no longer kept, a read
raises :class:`EventCursorExpiredError`, which carries the feed's newest position so the
consumer can continue from there and catch up another way.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from urllib.parse import quote

from pydantic import Field, ValidationError

from ._base import ServiceAreaClient
from ._models import WireModel, path_identifier
from .agent_runs import AgentTraceRelation
from .errors import ServicesClientError, ServicesProtocolError
from .transport import validate_project_id

MAX_EVENT_PAGE = 500
MAX_EVENT_POSITION = 9_223_372_036_854_775_807


class EventOrigin(WireModel):
    """Who published a GKB change: the agent instance, run and wake, when an agent did."""

    trace_relations: list[AgentTraceRelation] = Field(default_factory=list)
    instance_id: str | None = None
    run_id: str | None = None
    wake_id: str | None = None
    ancestry: list[str] = Field(default_factory=list)


class CatalogEvent(WireModel):
    """One change to a catalog record, as the catalog's outbox stores it."""

    id: str
    type: Literal["catalog.record.changed.v1"]
    occurred_at: datetime
    collection: str
    revision: int = Field(ge=1)
    record_id: str | None = None
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None


class GkbEvent(WireModel):
    """One canonical GKB publication, with its project sequence and publication origin."""

    id: str
    type: Literal["gkb.project.changed.v1"]
    occurred_at: datetime
    sequence: int = Field(ge=1)
    project_id: str
    artifact_id: str
    content_hash: str
    origin: EventOrigin | None = None


class CatalogEventPage(WireModel):
    """Events after the requested revision, oldest first.

    ``latest`` is the collection's newest revision and ``earliest`` the oldest one the
    feed still keeps (null when it keeps none).
    """

    items: list[CatalogEvent]
    latest: int = Field(ge=0)
    earliest: int | None = Field(default=None, ge=1)


class GkbEventPage(WireModel):
    """Events after the requested sequence, oldest first; bounds as in the catalog page."""

    items: list[GkbEvent]
    latest: int = Field(ge=0)
    earliest: int | None = Field(default=None, ge=1)


class EventCursorExpired(WireModel):
    """Why a feed read was refused with HTTP 410."""

    code: Literal["CURSOR_EXPIRED"]
    message: str
    latest: int = Field(ge=0)
    earliest: int | None = Field(default=None, ge=1)


class EventCursorExpiredResponse(WireModel):
    """Error body of an HTTP 410 feed response."""

    detail: EventCursorExpired


class EventCursorExpiredError(ServicesClientError):
    """The feed no longer keeps every event after the position; continue from ``latest``."""

    def __init__(self, message: str, *, latest: int, earliest: int | None, operation: str) -> None:
        super().__init__(message, status_code=410, operation=operation)
        self.latest = latest
        self.earliest = earliest


class EventsClient(ServiceAreaClient):
    """Read the toolkit's event feeds (read scope; a service credential is enough)."""

    def catalog(self, collection: str, *, after: int = 0, limit: int = 100) -> CatalogEventPage:
        """Read catalog change events for a collection (``GET /v1/events/catalog/{collection}``).

        Args:
            collection: Collection identifier.
            after: Revision to read after; ``0`` starts at the beginning.
            limit: Maximum events to return, up to 500.

        Returns:
            A ``CatalogEventPage``, oldest first.

        Raises:
            EventCursorExpiredError: If the feed no longer keeps every event after ``after``.
            ServicesClientError: On other transport or HTTP failures.
        """
        collection = path_identifier(collection, field_name="collection")
        return self._read(
            "/v1/events/catalog/" + quote(collection, safe=""),
            CatalogEventPage,
            after=after,
            limit=limit,
            operation="catalog event feed",
        )

    def gkb(self, project_id: str, *, after: int = 0, limit: int = 100) -> GkbEventPage:
        """Read GKB publication events for a project (``GET /v1/events/gkb/{project_id}``).

        Args:
            project_id: Project identifier.
            after: Sequence to read after; ``0`` starts at the beginning.
            limit: Maximum events to return, up to 500.

        Returns:
            A ``GkbEventPage``, oldest first.

        Raises:
            EventCursorExpiredError: If the feed no longer keeps every event after ``after``.
            ServicesClientError: On other transport or HTTP failures.
        """
        project_id = validate_project_id(project_id)
        return self._read(
            "/v1/events/gkb/" + quote(project_id, safe=""),
            GkbEventPage,
            after=after,
            limit=limit,
            operation="GKB event feed",
        )

    def _read(self, path, model, *, after, limit, operation):
        if not 0 <= after <= MAX_EVENT_POSITION:
            raise ValueError("after must be a non-negative feed position")
        if not 1 <= limit <= MAX_EVENT_PAGE:
            raise ValueError(f"limit must be between 1 and {MAX_EVENT_PAGE}")
        response = self._transport.request(
            "GET",
            path,
            params={"after": after, "limit": limit},
            operation=operation,
            accepted_statuses=(410,),
        )
        try:
            payload = response.json()
            if response.status_code == 410:
                expired = EventCursorExpiredResponse.model_validate(payload).detail
                raise EventCursorExpiredError(
                    f"GeoNeMo Services {operation} no longer keeps the events after {after}",
                    latest=expired.latest,
                    earliest=expired.earliest,
                    operation=operation,
                )
            return model.model_validate(payload)
        except (ValidationError, ValueError):
            raise ServicesProtocolError(
                f"GeoNeMo Services {operation} returned an invalid response",
                status_code=response.status_code,
                operation=operation,
            ) from None


__all__ = [
    "MAX_EVENT_PAGE",
    "CatalogEvent",
    "CatalogEventPage",
    "EventCursorExpired",
    "EventCursorExpiredError",
    "EventCursorExpiredResponse",
    "EventOrigin",
    "EventsClient",
    "GkbEvent",
    "GkbEventPage",
]
