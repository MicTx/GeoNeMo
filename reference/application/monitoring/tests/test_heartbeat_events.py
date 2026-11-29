# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process heartbeats as operational events beside core's status store (decision P226).

Core's own heartbeat tests are in core/tests/test_heartbeats.py.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from geonemo.core import parts
from geonemo.core.health import ProbeState
from geonemo.core.heartbeats import (
    heartbeat_sleep,
    probe_process,
    record_component_heartbeat,
    start_component_heartbeat,
)
from geonemo.core.status_store import InMemoryStatusStore
from geonemo.reference.application.monitoring.store import InMemoryTelemetryStore

NOW = datetime(2026, 8, 17, tzinfo=UTC)
MONITORING = "geonemo.reference.application.monitoring.part"


def _runtime(events, status=None):
    return SimpleNamespace(
        status_store=status,
        telemetry_store=events,
        error_reporter=None,
        parts=parts.load_parts((MONITORING,)),
        settings=SimpleNamespace(
            status_poll_interval_seconds=30,
            status_stale_after_seconds=90,
        ),
    )


def _heartbeats(store, service_id):
    return store.list_events(service_id=service_id, event_type="service-heartbeat", limit=10)


def test_each_heartbeat_is_also_an_operational_event(monkeypatch) -> None:
    monkeypatch.setattr(
        "geonemo.reference.application.monitoring.heartbeat_events.socket.gethostname",
        lambda: "container-fixture",
    )
    events = InMemoryTelemetryStore(clock=lambda: NOW)
    status = InMemoryStatusStore(clock=lambda: NOW)

    assert record_component_heartbeat(_runtime(events, status), "gkb-maintenance", observed_at=NOW)

    assert status.latest_heartbeat("gkb-maintenance") == NOW
    event = _heartbeats(events, "gkb-maintenance").items[0]
    # What the deploy script and the live rollout read through /v1/telemetry/events.
    assert event.outcome == "ready"
    assert event.operation == "heartbeat"
    assert event.attributes["process_instance"] == "container-fixture"


def test_idle_sleep_and_the_background_publisher_keep_writing_events(monkeypatch) -> None:
    events = InMemoryTelemetryStore(clock=lambda: NOW)
    runtime = _runtime(events, InMemoryStatusStore(clock=lambda: NOW))
    monkeypatch.setattr("geonemo.core.heartbeats.time.sleep", lambda seconds: None)

    heartbeat_sleep(runtime, "gkb-maintenance", 95)
    start_component_heartbeat(runtime, "gkb-projection-worker").close()

    assert _heartbeats(events, "gkb-maintenance").total == 4
    assert _heartbeats(events, "gkb-projection-worker").total == 1


def test_the_probe_reads_the_event_of_a_process_from_before_the_core_store() -> None:
    # A process of an earlier release writes only the event. During a live rollout the
    # candidate API must still see it as running.
    events = InMemoryTelemetryStore(clock=lambda: datetime.now(UTC))
    status = InMemoryStatusStore()
    runtime = _runtime(events, status)
    assert probe_process(runtime, "agent-controller") == (
        ProbeState.UNKNOWN,
        "no process heartbeat observed",
    )

    earlier = _runtime(events)
    earlier.parts = parts.load_parts((MONITORING,))
    assert record_component_heartbeat(earlier, "agent-controller")
    assert status.latest_heartbeat("agent-controller") is None

    assert probe_process(runtime, "agent-controller") == (
        ProbeState.READY,
        "process heartbeat is current",
    )


def test_the_probe_uses_the_newer_of_the_store_and_the_event() -> None:
    now = datetime.now(UTC)
    events = InMemoryTelemetryStore(clock=lambda: now)
    status = InMemoryStatusStore()
    runtime = _runtime(events, status)
    record_component_heartbeat(_runtime(events), "retrieval-worker", observed_at=now)
    status.record_heartbeat("retrieval-worker", observed_at=now - timedelta(hours=1))
    assert probe_process(runtime, "retrieval-worker")[0] is ProbeState.READY

    record_component_heartbeat(
        _runtime(events), "gkb-maintenance", observed_at=now - timedelta(hours=1)
    )
    status.record_heartbeat("gkb-maintenance", observed_at=now)
    assert probe_process(runtime, "gkb-maintenance")[0] is ProbeState.READY


def test_without_a_telemetry_store_the_part_records_and_reads_nothing() -> None:
    status = InMemoryStatusStore()
    runtime = _runtime(None, status)

    assert record_component_heartbeat(runtime, "health-monitor")
    assert probe_process(runtime, "health-monitor")[0] is ProbeState.READY
    assert not record_component_heartbeat(_runtime(None), "health-monitor")
