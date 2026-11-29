# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core process heartbeats over core's status store (#92).

The monitoring part's heartbeat events are tested in
reference/application/monitoring/tests/test_heartbeat_events.py.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from geonemo.core import parts
from geonemo.core.api.health import runtime_service_probes
from geonemo.core.health import ProbeState
from geonemo.core.heartbeats import (
    heartbeat_sleep,
    latest_component_heartbeat,
    probe_component_heartbeat,
    probe_process,
    record_component_heartbeat,
    start_component_heartbeat,
)
from geonemo.core.status_store import InMemoryStatusStore

NOW = datetime(2026, 8, 17, tzinfo=UTC)


def _runtime(store, *, registry=None, reporter=None):
    return SimpleNamespace(
        status_store=store,
        error_reporter=reporter,
        parts=registry or parts.PartRegistry(),
        settings=SimpleNamespace(
            status_poll_interval_seconds=30,
            status_stale_after_seconds=90,
        ),
    )


class _Reporter:
    def __init__(self) -> None:
        self.operations: list[tuple[str, str]] = []

    def capture(self, exc: BaseException, *, component: str, operation: str) -> None:
        del exc
        self.operations.append((component, operation))


def test_process_heartbeat_distinguishes_live_stale_and_never_seen() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    runtime = _runtime(store)

    assert record_component_heartbeat(runtime, "gkb-projection-worker", observed_at=NOW)
    latest = latest_component_heartbeat(runtime, "gkb-projection-worker")
    current = probe_component_heartbeat(
        latest, stale_after_seconds=90, now=NOW + timedelta(seconds=89)
    )
    stale = probe_component_heartbeat(
        latest, stale_after_seconds=90, now=NOW + timedelta(seconds=91)
    )
    future = probe_component_heartbeat(
        latest, stale_after_seconds=90, now=NOW - timedelta(seconds=5)
    )
    missing = probe_component_heartbeat(
        latest_component_heartbeat(runtime, "gkb-maintenance"), stale_after_seconds=90, now=NOW
    )

    assert current == (ProbeState.READY, "process heartbeat is current")
    assert stale == (ProbeState.FAILED, "process heartbeat is stale")
    assert future == (ProbeState.UNKNOWN, "process heartbeat timestamp is in the future")
    assert missing == (ProbeState.UNKNOWN, "no process heartbeat observed")


def test_a_heartbeat_keeps_one_row_per_process_and_never_moves_back() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    store.record_heartbeat("gkb-maintenance", observed_at=NOW)
    store.record_heartbeat("gkb-maintenance", observed_at=NOW - timedelta(minutes=5))
    store.record_heartbeat("health-monitor", observed_at=NOW + timedelta(seconds=1))

    assert store.latest_heartbeat("gkb-maintenance") == NOW
    assert store.latest_heartbeat("health-monitor") == NOW + timedelta(seconds=1)
    assert store.latest_heartbeat("retrieval-worker") is None
    # A heartbeat is not a monitor cycle.
    assert store.last_cycle_at() is None


def test_idle_sleep_continues_persisting_liveness(monkeypatch) -> None:
    ticks = iter(NOW + timedelta(seconds=30 * index) for index in range(1, 10))
    store = InMemoryStatusStore()
    runtime = _runtime(store)
    delays: list[float] = []
    monkeypatch.setattr(
        "geonemo.core.heartbeats.time.sleep",
        lambda seconds: delays.append(seconds),
    )
    recorded: list[datetime] = []
    record = store.record_heartbeat

    def spy(service_id, *, observed_at=None):
        recorded.append(observed_at)
        record(service_id, observed_at=next(ticks))

    store.record_heartbeat = spy

    heartbeat_sleep(runtime, "gkb-maintenance", 95)

    assert delays == [30, 30, 30, 5]
    assert len(recorded) == 4
    assert store.latest_heartbeat("gkb-maintenance") == NOW + timedelta(seconds=120)


def test_background_publisher_records_heartbeat_while_process_is_idle() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    publisher = start_component_heartbeat(_runtime(store), "gkb-projection-worker")

    publisher.close()

    assert store.latest_heartbeat("gkb-projection-worker") is not None


def test_retrieval_worker_liveness_is_required_only_when_configured():
    from geonemo.core.config import Settings

    runtime = SimpleNamespace(
        settings=Settings(_env_file=None),
        status_store=InMemoryStatusStore(),
        parts=parts.PartRegistry(),
        artifact_catalog=None,
        spatial_catalog=None,
        repository=None,
    )
    probe = next(
        value for value in runtime_service_probes(runtime) if value.service_id == "retrieval-worker"
    )
    assert not probe.enabled
    runtime.settings = runtime.settings.model_copy(update={"retrieval_worker_required": True})
    probe = next(
        value for value in runtime_service_probes(runtime) if value.service_id == "retrieval-worker"
    )
    assert probe.required and probe.enabled
    assert probe.probe()[0] is ProbeState.UNKNOWN
    record_component_heartbeat(runtime, "retrieval-worker")
    assert probe.probe()[0] is ProbeState.READY


def test_a_heartbeat_that_cannot_be_stored_is_reported_and_does_not_raise() -> None:
    class Broken:
        def record_heartbeat(self, service_id, *, observed_at=None):
            raise ConnectionError("database is down")

        def latest_heartbeat(self, service_id):
            raise ConnectionError("database is down")

    reporter = _Reporter()
    runtime = _runtime(Broken(), reporter=reporter)

    assert not record_component_heartbeat(runtime, "health-monitor")
    assert reporter.operations == [("health-monitor", "heartbeat")]
    # The probe lets the failure through, so readiness reports the process as failed.
    try:
        probe_process(runtime, "health-monitor")
    except ConnectionError:
        pass
    else:
        raise AssertionError("an unreadable heartbeat store must not read as no heartbeat")


def test_a_runtime_without_a_status_store_has_no_heartbeats() -> None:
    runtime = _runtime(None)

    assert not record_component_heartbeat(runtime, "health-monitor")
    assert probe_process(runtime, "health-monitor") == (
        ProbeState.UNKNOWN,
        "heartbeat store unavailable",
    )


def test_a_parts_heartbeat_record_is_written_and_read_beside_the_store() -> None:
    kept: dict[str, datetime] = {}
    registry = parts.PartRegistry()
    registry.add_heartbeat_events(
        lambda runtime, service_id, observed_at: bool(kept.setdefault(service_id, observed_at)),
        lambda runtime, service_id: kept.get(service_id),
    )
    store = InMemoryStatusStore()
    runtime = _runtime(store, registry=registry)

    assert record_component_heartbeat(runtime, "gkb-maintenance", observed_at=NOW)
    assert kept == {"gkb-maintenance": NOW}
    # A process that wrote only the part's record is still seen.
    kept["retrieval-worker"] = NOW + timedelta(seconds=10)
    assert latest_component_heartbeat(runtime, "retrieval-worker") == NOW + timedelta(seconds=10)
    # The newer of the two wins.
    store.record_heartbeat("gkb-maintenance", observed_at=NOW + timedelta(seconds=30))
    assert latest_component_heartbeat(runtime, "gkb-maintenance") == NOW + timedelta(seconds=30)


def test_shutdown_restores_signals():
    import signal

    from geonemo.core.heartbeats import cooperative_shutdown

    before = signal.getsignal(signal.SIGTERM)
    with cooperative_shutdown() as stop:
        assert not stop.is_set()
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert stop.is_set()
    assert signal.getsignal(signal.SIGTERM) == before


def test_monitor_probes_api_over_private_http_endpoint(monkeypatch) -> None:
    called: list[str] = []

    def probe_http(url: str, *, timeout_seconds: float = 3.0):
        del timeout_seconds
        called.append(url)
        return ProbeState.READY, "HTTP 200"

    monkeypatch.setattr("geonemo.core.api.health.probe_http_endpoint", probe_http)
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            gkb_projection_enabled=False,
            services_api_endpoint="http://services-api:8000",
            phoenix_endpoint="http://phoenix:6006",
            status_stale_after_seconds=180,
        ),
        status_store=SimpleNamespace(ping=lambda: True),
        artifact_catalog=None,
        spatial_catalog=SimpleNamespace(ping=lambda: True),
        vector_store=SimpleNamespace(ping=lambda: True),
        repository=None,
    )

    api_probe = runtime_service_probes(runtime)[0]
    state, detail = api_probe.probe()

    assert (state, detail) == (ProbeState.READY, "HTTP 200")
    assert called == ["http://services-api:8000/v1/health/live"]
