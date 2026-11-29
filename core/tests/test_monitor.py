# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core's monitor cycle over core's status store (#92)."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from geonemo.client.status import HealthResponse
from geonemo.core.health import ProbeState, ServiceProbe
from geonemo.core.monitor import run_monitor_cycle
from geonemo.core.status_store import InMemoryStatusStore

NOW = datetime(2026, 9, 12, tzinfo=UTC)


class Reporter:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def capture(self, exc: BaseException, *, component: str, operation: str) -> None:
        del exc
        self.events.append((component, operation))


def _runtime(store: InMemoryStatusStore, reporter: Reporter):
    return SimpleNamespace(
        status_store=store,
        error_reporter=reporter,
        settings=SimpleNamespace(services_api_endpoint="http://services-api:8000"),
    )


def _probes() -> tuple[ServiceProbe, ...]:
    return (
        ServiceProbe(
            service_id="geonemo-services-api",
            display_name="GeoNeMo Services API",
            required=True,
            probe=lambda: (ProbeState.READY, "unused"),
        ),
        ServiceProbe(
            service_id="gkb-postgres",
            display_name="GKB Postgres",
            required=True,
            enabled=False,
            probe=lambda: (ProbeState.DISABLED, "unused"),
        ),
        ServiceProbe(
            service_id="gkb-writer-set",
            display_name="GKB Writer Set",
            required=True,
            enabled=False,
            probe=lambda: (ProbeState.DISABLED, "unused"),
        ),
        ServiceProbe(
            service_id="health-monitor",
            display_name="Health Monitor",
            required=True,
            probe=lambda: (ProbeState.READY, "unused"),
        ),
    )


def _readiness() -> HealthResponse:
    return HealthResponse.model_validate(
        {
            "status": "ready",
            "service_id": "geonemo-services",
            "observed_at": NOW.isoformat(),
            "ready": True,
            "checks": [
                {
                    "name": "geonemo-services-api",
                    "state": "ready",
                    "detail": "HTTP 200",
                    "latency_ms": 1.0,
                },
                {
                    "name": "gkb-postgres",
                    "state": "ready",
                    "detail": "database query succeeded",
                    "latency_ms": 2.0,
                },
                {
                    "name": "gkb-writer-set",
                    "state": "ready",
                    "detail": "diagnostic detail omitted",
                    "latency_ms": 3.0,
                },
                {
                    "name": "health-monitor",
                    "state": "ready",
                    "detail": "diagnostic detail omitted",
                    "latency_ms": 4.0,
                },
            ],
        }
    )


def test_monitor_persists_authoritative_gkb_state_when_local_gkb_is_disabled(
    monkeypatch,
) -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    reporter = Reporter()
    monkeypatch.setattr("geonemo.core.monitor.runtime_service_probes", lambda _: _probes())

    payload = run_monitor_cycle(
        _runtime(store, reporter),
        readiness_fetcher=lambda endpoint: _readiness(),
    )

    assert payload["status"] == "ready"
    assert store.latest_observation("gkb-postgres").state is ProbeState.READY
    assert store.latest_observation("gkb-writer-set").state is ProbeState.READY
    assert reporter.events == []


def test_monitor_records_unknown_not_disabled_when_api_readiness_is_unavailable(
    monkeypatch,
) -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    reporter = Reporter()
    monkeypatch.setattr("geonemo.core.monitor.runtime_service_probes", lambda _: _probes())

    payload = run_monitor_cycle(
        _runtime(store, reporter),
        readiness_fetcher=lambda endpoint: (_ for _ in ()).throw(TimeoutError(endpoint)),
    )

    assert payload["status"] == "failed"
    assert store.latest_observation("geonemo-services-api").state is ProbeState.FAILED
    assert store.latest_observation("gkb-postgres").state is ProbeState.UNKNOWN
    assert store.latest_observation("gkb-writer-set").state is ProbeState.UNKNOWN
    assert store.latest_observation("health-monitor").state is ProbeState.READY
    assert reporter.events == [("health-monitor", "authoritative-readiness")]
