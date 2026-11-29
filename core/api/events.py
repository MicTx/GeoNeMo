# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit's read-only event feeds (decision P89).

A consumer reads the events after its own stored position. Reads need only the read
scope, so a read-only service credential (decision P94) is enough.
"""

from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException, Path, Query

from geonemo.client.events import (
    MAX_EVENT_PAGE,
    CatalogEvent,
    CatalogEventPage,
    EventCursorExpiredResponse,
    GkbEvent,
    GkbEventPage,
)
from geonemo.client.transport import validate_project_id

from ..events.feed import CursorExpired, FeedUnavailable, event_feeds
from .deps import RuntimeDep

router = APIRouter(prefix="/v1/events", tags=["events"])

_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
# Private embedding stores are catalog collections that only their owner's facade reads.
_INTERNAL_COLLECTION = re.compile(r"geonemo_emb_[0-9a-f]{64}")
_MAX_POSITION = 9_223_372_036_854_775_807
_EXPIRED = {
    410: {
        "model": EventCursorExpiredResponse,
        "description": "The feed no longer keeps every event after this position.",
    }
}
_GKB_FIELDS = ("id", "type", "occurred_at", "project_id", "artifact_id", "content_hash")
_CATALOG_FIELDS = (
    "id",
    "type",
    "occurred_at",
    "collection",
    "revision",
    "record_id",
    "before",
    "after",
)


def _expired(exc: CursorExpired) -> HTTPException:
    return HTTPException(
        410,
        {
            "code": "CURSOR_EXPIRED",
            "message": "the feed no longer keeps every event after this position",
            "latest": exc.latest,
            "earliest": exc.earliest,
        },
    )


def _unavailable(runtime, exc: BaseException, operation: str) -> HTTPException:
    if isinstance(exc, FeedUnavailable):
        return HTTPException(503, {"code": "DISABLED_CAPABILITY", "message": str(exc)})
    runtime.error_reporter.capture(exc, component="event-feeds", operation=operation)
    return HTTPException(503, {"code": "UNAVAILABLE", "message": "the event feed is unavailable"})


@router.get(
    "/catalog/{collection}",
    summary="Read catalog events",
    operation_id="readCatalogEvents",
    response_model=CatalogEventPage,
    responses=_EXPIRED,
)
def read_catalog_events(
    runtime: RuntimeDep,
    collection: str = Path(min_length=1, max_length=128, pattern=_NAME_PATTERN),
    after: int = Query(0, ge=0, le=_MAX_POSITION, description="Last revision already read."),
    limit: int = Query(100, ge=1, le=MAX_EVENT_PAGE),
) -> CatalogEventPage:
    """A collection's record changes after ``after``, oldest revision first."""
    if _INTERNAL_COLLECTION.fullmatch(collection):
        raise HTTPException(422, "internal embedding collections cannot be accessed directly")
    try:
        page = event_feeds(runtime).catalog(collection, after=after, limit=limit)
    except CursorExpired as exc:
        raise _expired(exc) from None
    except Exception as exc:  # noqa: BLE001 - capability boundary
        raise _unavailable(runtime, exc, "read-catalog-events") from None
    return CatalogEventPage(
        items=[
            CatalogEvent.model_validate({k: item.get(k) for k in _CATALOG_FIELDS})
            for item in page.items
        ],
        latest=page.latest,
        earliest=page.earliest,
    )


@router.get(
    "/gkb/{project}",
    summary="Read GKB events",
    operation_id="readGkbEvents",
    response_model=GkbEventPage,
    responses=_EXPIRED,
)
def read_gkb_events(
    runtime: RuntimeDep,
    project: str = Path(min_length=1, max_length=128, pattern=_NAME_PATTERN),
    after: int = Query(0, ge=0, le=_MAX_POSITION, description="Last sequence already read."),
    limit: int = Query(100, ge=1, le=MAX_EVENT_PAGE),
) -> GkbEventPage:
    """A project's GKB publications after ``after``, oldest sequence first."""
    try:
        validate_project_id(project)
    except ValueError as exc:
        raise HTTPException(422, "project must be a safe project identifier") from exc
    try:
        page = event_feeds(runtime).gkb(project, after=after, limit=limit)
    except CursorExpired as exc:
        raise _expired(exc) from None
    except Exception as exc:  # noqa: BLE001 - capability boundary
        raise _unavailable(runtime, exc, "read-gkb-events") from None
    return GkbEventPage(
        items=[
            GkbEvent.model_validate(
                {
                    **{k: item.get(k) for k in _GKB_FIELDS},
                    "sequence": item["sequence"],
                    "origin": item.get("origin"),
                }
            )
            for item in page.items
        ],
        latest=page.latest,
        earliest=page.earliest,
    )
