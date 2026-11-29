# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only, cursor-based event feeds (decision P89).

The toolkit keeps two feeds: catalog record changes, by collection and revision, and GKB
publications, by project and sequence. A consumer stores its own position and reads the
events after it; nothing claims, leases or acknowledges an event. Each feed keeps seven
days of events and drops older ones by age. A consumer whose position is older than what
the feed keeps gets ``CursorExpired`` and must catch up another way.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

RETENTION = timedelta(days=7)
PRUNE_INTERVAL_SECONDS = 3600.0
MAX_PAGE = 500


class CursorExpired(Exception):
    """The feed no longer keeps every event after the requested position."""

    def __init__(self, latest: int, earliest: int | None) -> None:
        super().__init__("the feed no longer keeps the events after this position")
        self.latest = latest
        self.earliest = earliest


class FeedUnavailable(Exception):
    """This process does not serve the requested feed."""


@dataclass(frozen=True)
class FeedPage:
    """Events after a position, oldest first, with the feed's newest and oldest positions."""

    items: list[dict[str, Any]] = field(default_factory=list)
    latest: int = 0
    earliest: int | None = None


def expired(after: int, *, latest: int, pruned_through: int) -> bool:
    """Whether events after ``after`` were dropped, or ``after`` is past the feed's end.

    ``pruned_through`` is the newest position the feed dropped. A position ahead of the
    feed (after a restore, for example) cannot be continued either.
    """
    return after > latest or after < pruned_through


def prune_event_feeds(runtime: Any, *, now=None) -> dict[str, int]:
    """Drop events older than the retention from both feeds, a bounded amount per call."""
    from .catalog import CatalogEventSource
    from .gkb import GkbEventSource

    result: dict[str, int] = {}
    catalog = getattr(runtime, "spatial_catalog", None)
    if catalog is not None:
        try:
            result["catalog"] = CatalogEventSource(catalog).prune(now=now)
        except Exception as exc:  # noqa: BLE001 - the other feed still prunes
            _report(runtime, exc, "prune-catalog-events")
    repository = getattr(runtime, "repository", None)
    if repository is not None and getattr(runtime.settings, "gkb_enabled", False):
        try:
            result["gkb"] = GkbEventSource(repository).prune(now=now)
        except Exception as exc:  # noqa: BLE001
            _report(runtime, exc, "prune-gkb-events")
    return result


def _report(runtime: Any, exc: BaseException, operation: str) -> None:
    reporter = getattr(runtime, "error_reporter", None)
    if reporter is not None:
        reporter.capture(exc, component="event-feeds", operation=operation)


class EventFeeds:
    """The feeds one process serves, pruning at most once per interval on reads."""

    def __init__(self, runtime: Any, *, clock=time.monotonic) -> None:
        self.runtime = runtime
        self._clock = clock
        self._next_prune = 0.0
        self._lock = threading.Lock()

    def catalog(self, collection: str, *, after: int, limit: int) -> FeedPage:
        from .catalog import CatalogEventSource

        catalog = getattr(self.runtime, "spatial_catalog", None)
        if catalog is None:
            raise FeedUnavailable("the catalog is not available")
        page = CatalogEventSource(catalog).read(collection, after=after, limit=limit)
        self.prune_if_due()
        return page

    def gkb(self, project_id: str, *, after: int, limit: int) -> FeedPage:
        from .gkb import GkbEventSource

        repository = getattr(self.runtime, "repository", None)
        if repository is None or not getattr(self.runtime.settings, "gkb_enabled", False):
            raise FeedUnavailable("the GKB is not enabled")
        page = GkbEventSource(repository).read(project_id, after=after, limit=limit)
        self.prune_if_due()
        return page

    def prune_if_due(self) -> dict[str, int] | None:
        with self._lock:
            if self._clock() < self._next_prune:
                return None
            self._next_prune = self._clock() + PRUNE_INTERVAL_SECONDS
        return prune_event_feeds(self.runtime)


def event_feeds(runtime: Any) -> EventFeeds:
    """The runtime's feeds, created on first use."""
    feeds = getattr(runtime, "event_feeds", None)
    if feeds is None:
        feeds = EventFeeds(runtime)
        runtime.event_feeds = feeds
    return feeds


__all__ = [
    "MAX_PAGE",
    "PRUNE_INTERVAL_SECONDS",
    "RETENTION",
    "CursorExpired",
    "EventFeeds",
    "FeedPage",
    "FeedUnavailable",
    "event_feeds",
    "expired",
    "prune_event_feeds",
]
