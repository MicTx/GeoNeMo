# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persisted process heartbeats used by the declarative health monitor.

Each background process records its heartbeat in core's status store (``status_store.py``,
#92). A part may keep its own record beside it (``PartRegistry.add_heartbeat_events``): the
monitoring part records each heartbeat as an operational event, which the deployment tooling
reads through the telemetry API, and which is all that a process from a release before #92
writes. The heartbeat probe uses the newest time from either (decision P226).
"""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from geonemo.client.operational_records import parse_utc

from .health import ProbeState
from .parts import runtime_parts


@contextmanager
def cooperative_shutdown():
    """Finish the current bounded cycle before releasing a background owner."""
    stop = threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, lambda *_: stop.set())
    try:
        yield stop
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


class HeartbeatPublisher:
    """Background publisher that stays live during both work and idle waits."""

    def __init__(self, runtime: Any, service_id: str) -> None:
        self.runtime = runtime
        self.service_id = service_id
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"{service_id}-heartbeat",
            daemon=True,
        )

    def _run(self) -> None:
        record_component_heartbeat(self.runtime, self.service_id)
        interval = heartbeat_interval(self.runtime)
        while not self._stop.wait(interval):
            record_component_heartbeat(self.runtime, self.service_id)

    def start(self) -> HeartbeatPublisher:
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def start_component_heartbeat(runtime: Any, service_id: str) -> HeartbeatPublisher:
    """Start a bounded, daemonized heartbeat publisher for one process."""

    return HeartbeatPublisher(runtime, service_id).start()


def heartbeat_interval(runtime: Any) -> float:
    """Choose an interval that expires well inside the configured stale window."""

    settings = runtime.settings
    return max(
        1.0,
        min(
            float(settings.status_poll_interval_seconds),
            float(settings.status_stale_after_seconds) / 3,
        ),
    )


def _report(runtime: Any, exc: BaseException, service_id: str) -> None:
    reporter = getattr(runtime, "error_reporter", None)
    if reporter is not None:
        reporter.capture(exc, component=service_id, operation="heartbeat")


def _heartbeat_events(runtime: Any) -> list[tuple[Any, Any]]:
    try:
        return list(runtime_parts(runtime).heartbeat_events)
    except Exception:  # noqa: BLE001 - a broken parts list must not stop a heartbeat
        return []


def record_component_heartbeat(
    runtime: Any,
    service_id: str,
    *,
    observed_at: datetime | None = None,
) -> bool:
    """Best-effort heartbeat persistence without making service work depend on it.

    True when core's status store, or a part's own record, has the heartbeat.
    """

    timestamp = observed_at or datetime.now(UTC)
    recorded = False
    store = getattr(runtime, "status_store", None)
    if store is not None:
        try:
            store.record_heartbeat(service_id, observed_at=timestamp)
            recorded = True
        except Exception as exc:  # noqa: BLE001 - health reporting is best effort
            _report(runtime, exc, service_id)
    for record, _latest in _heartbeat_events(runtime):
        try:
            recorded = record(runtime, service_id, timestamp) or recorded
        except Exception as exc:  # noqa: BLE001 - health reporting is best effort
            _report(runtime, exc, service_id)
    return recorded


def latest_component_heartbeat(runtime: Any, service_id: str) -> datetime | None:
    """The newest heartbeat of ``service_id`` in core's status store or a part's record.

    Raises when no source could be read, so that the probe reports the failure; one
    unreadable source does not hide a heartbeat that another has.
    """

    readers = []
    store = getattr(runtime, "status_store", None)
    if store is not None:
        readers.append(lambda: store.latest_heartbeat(service_id))
    readers.extend(
        lambda latest=latest: latest(runtime, service_id)
        for _record, latest in _heartbeat_events(runtime)
    )
    times: list[datetime] = []
    failure: Exception | None = None
    read = 0
    for reader in readers:
        try:
            value = reader()
        except Exception as exc:  # noqa: BLE001 - reported below unless another source answers
            failure = failure or exc
            continue
        read += 1
        if value is not None:
            times.append(parse_utc(value))
    if failure is not None and not times:
        if read == 0:
            raise failure
        _report(runtime, failure, service_id)
    return max(times) if times else None


def probe_component_heartbeat(
    latest: datetime | None,
    *,
    stale_after_seconds: float,
    now: datetime | None = None,
) -> tuple[ProbeState, str]:
    """Judge the newest persisted heartbeat of one independently running process."""

    if latest is None:
        return ProbeState.UNKNOWN, "no process heartbeat observed"
    current = (now or datetime.now(UTC)).astimezone(UTC)
    age_seconds = (current - parse_utc(latest)).total_seconds()
    if age_seconds < -1:
        return ProbeState.UNKNOWN, "process heartbeat timestamp is in the future"
    if age_seconds > max(1.0, float(stale_after_seconds)):
        return ProbeState.FAILED, "process heartbeat is stale"
    return ProbeState.READY, "process heartbeat is current"


def probe_process(
    runtime: Any,
    service_id: str,
    detail_probe: Callable[[], tuple[ProbeState, str]] | None = None,
) -> tuple[ProbeState, str]:
    """Probe a process by its heartbeat, then by ``detail_probe`` while it is current."""
    if getattr(runtime, "status_store", None) is None and not _heartbeat_events(runtime):
        return ProbeState.UNKNOWN, "heartbeat store unavailable"
    state, detail = probe_component_heartbeat(
        latest_component_heartbeat(runtime, service_id),
        stale_after_seconds=runtime.settings.status_stale_after_seconds,
    )
    if state is not ProbeState.READY or detail_probe is None:
        return state, detail
    return detail_probe()


def heartbeat_sleep(runtime: Any, service_id: str, seconds: float) -> None:
    """Sleep for a long idle interval while continuing to prove process liveness."""

    remaining = max(0.0, float(seconds))
    interval = heartbeat_interval(runtime)
    while remaining > 0:
        delay = min(remaining, interval)
        time.sleep(delay)
        remaining -= delay
        record_component_heartbeat(runtime, service_id)
