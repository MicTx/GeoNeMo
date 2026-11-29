# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core status history and readiness over core's status store (#92)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from geonemo.client.status import (
    HealthResponse,
    IncidentPage,
    ServiceHistory,
    ServiceHistoryDetail,
    StatusSummary,
)
from geonemo.core.api.health import (
    create_health_router,
    create_status_router,
)
from geonemo.core.health import (
    ProbeState,
    ServiceObservation,
    ServiceProbe,
)
from geonemo.core.status_store import InMemoryStatusStore

NOW = datetime(2026, 8, 15, tzinfo=UTC)


def _endpoint(router, path: str, method: str):
    return next(
        route for route in router.routes if route.path == path and method.upper() in route.methods
    )


def _observation(identifier: str, state: ProbeState, at: datetime) -> ServiceObservation:
    return ServiceObservation(
        id=identifier,
        service_id="gkb-projection-worker",
        container_id="gkb-worker",
        display_name="GKB Projection Worker",
        required=True,
        state=state,
        observed_at=at.isoformat(),
        latency_ms=2,
        detail="database query succeeded",
    )


def test_readiness_uses_injected_probes_without_advancing_monitor_cycle() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    probes = (
        ServiceProbe(
            service_id="postgres",
            display_name="Postgres",
            required=True,
            probe=lambda: (ProbeState.READY, "database query succeeded"),
        ),
        ServiceProbe(
            service_id="nemo-platform",
            display_name="NeMo Platform",
            required=True,
            probe=lambda: (_ for _ in ()).throw(RuntimeError("private endpoint")),
        ),
    )
    runtime = SimpleNamespace(status_store=store)
    router = create_health_router(probe_provider=lambda _: probes)

    response = _endpoint(router, "/v1/health/ready", "GET").endpoint(runtime)

    assert response.status_code == 503
    parsed = HealthResponse.model_validate(json.loads(response.body))
    assert parsed.ready is False
    assert [check.name for check in parsed.checks] == ["postgres", "nemo-platform"]
    assert parsed.checks[1].detail == "RuntimeError"
    assert store.list_service_ids() == []
    assert store.last_cycle_at() is None


def test_status_summary_history_and_incidents_match_portable_client_models() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW, stale_after_seconds=60)
    failed = [
        _observation(
            f"obs_{index}",
            ProbeState.FAILED,
            NOW - timedelta(seconds=2 - index),
        )
        for index in range(3)
    ]
    store.record_observations(failed, cycle_at=NOW)
    runtime = SimpleNamespace(status_store=store)
    router = create_status_router(clock=lambda: NOW)

    summary_response = _endpoint(router, "/v1/status", "GET").endpoint(runtime, "24h")
    history_response = _endpoint(
        router,
        "/v1/status/services/{service_id}/history-detail",
        "GET",
    ).endpoint(
        "gkb-projection-worker",
        runtime,
        from_time=None,
        to_time=None,
        limit=100,
        offset=0,
    )
    basic_history_response = _endpoint(
        router,
        "/v1/status/services/{service_id}/history",
        "GET",
    ).endpoint(
        "gkb-projection-worker",
        runtime,
        from_time=None,
        to_time=None,
        limit=100,
        offset=0,
    )
    incidents_response = _endpoint(router, "/v1/status/incidents", "GET").endpoint(
        runtime,
        service_id=None,
        from_time=None,
        to_time=None,
        status=None,
        limit=100,
        offset=0,
    )

    summary = StatusSummary.model_validate(summary_response)
    assert summary.status.value == ProbeState.FAILED.value
    assert summary.monitor_stale is False
    assert summary.services[0].service_id == "gkb-projection-worker"

    history = ServiceHistoryDetail.model_validate(history_response)
    assert history.total == 3
    assert len(history.items) == 3
    assert history.window_end == NOW
    assert history.window_start == NOW - timedelta(hours=24)
    assert history.coverage < 0.001
    assert history.availability == 0
    assert history.timeline[0].state.value == ProbeState.UNKNOWN.value
    assert history.timeline[-1].state.value == ProbeState.FAILED.value

    basic_history = ServiceHistory.model_validate(basic_history_response)
    assert basic_history.total == 3
    assert set(basic_history_response) == set(ServiceHistory.model_fields)

    incidents = IncidentPage.model_validate(incidents_response)
    assert incidents.total == 1
    assert incidents.items[0].status == "open"


def test_status_marks_fresh_samples_unknown_when_monitor_cycle_is_stale() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    store.record_observations(
        [_observation("obs_1", ProbeState.READY, NOW)],
        cycle_at=NOW - timedelta(minutes=10),
    )
    runtime = SimpleNamespace(status_store=store)
    router = create_status_router(clock=lambda: NOW)

    response = _endpoint(router, "/v1/status", "GET").endpoint(runtime, "24h")
    parsed = StatusSummary.model_validate(response)

    assert parsed.monitor_stale is True
    assert parsed.status.value == ProbeState.UNKNOWN.value
    assert parsed.services[0].state.value == ProbeState.UNKNOWN.value


@pytest.mark.parametrize("window", ["24h", "7d", "30d"])
@pytest.mark.parametrize(
    "retired_state", [ProbeState.FAILED, ProbeState.DISABLED, ProbeState.READY]
)
def test_status_excludes_retired_litellm_but_preserves_history_and_incidents(
    window: str, retired_state: ProbeState
) -> None:
    store = InMemoryStatusStore(clock=lambda: NOW)
    retired = [
        ServiceObservation(
            id=f"litellm_{index}",
            service_id="litellm",
            container_id="litellm",
            display_name="LiteLLM",
            required=True,
            state=retired_state,
            observed_at=(NOW - timedelta(seconds=2 - index)).isoformat(),
            latency_ms=2,
            detail="retained gateway observation",
        )
        for index in range(3)
    ]
    store.record_observations(
        [*retired, _observation("active", ProbeState.READY, NOW)], cycle_at=NOW
    )
    runtime = SimpleNamespace(status_store=store)
    router = create_status_router(clock=lambda: NOW)

    response = _endpoint(router, "/v1/status", "GET").endpoint(runtime, window)
    summary = StatusSummary.model_validate(response)

    assert [service.service_id for service in summary.services] == ["gkb-projection-worker"]
    assert summary.status.value == ProbeState.READY.value
    assert summary.monitor_stale is False

    history_response = _endpoint(
        router, "/v1/status/services/{service_id}/history-detail", "GET"
    ).endpoint("litellm", runtime, from_time=None, to_time=None, limit=100, offset=0)
    history = ServiceHistoryDetail.model_validate(history_response)
    assert history.total == 3
    assert {item.state.value for item in history.items} == {retired_state.value}
    assert store.latest_observation("litellm") == retired[-1]

    if retired_state is ProbeState.FAILED:
        incidents_response = _endpoint(router, "/v1/status/incidents", "GET").endpoint(
            runtime,
            service_id="litellm",
            from_time=None,
            to_time=None,
            status=None,
            limit=100,
            offset=0,
        )
        incidents = IncidentPage.model_validate(incidents_response)
        assert incidents.total == 1
        assert incidents.items[0].service_id == "litellm"


def test_status_history_expires_an_observation_at_the_authoritative_stale_boundary() -> None:
    store = InMemoryStatusStore(clock=lambda: NOW, stale_after_seconds=60)
    observed_at = NOW - timedelta(hours=2)
    store.record_observations(
        [_observation("obs_ready", ProbeState.READY, observed_at)],
        cycle_at=NOW,
    )
    runtime = SimpleNamespace(status_store=store)
    router = create_status_router(clock=lambda: NOW)

    response = _endpoint(
        router,
        "/v1/status/services/{service_id}/history-detail",
        "GET",
    ).endpoint(
        "gkb-projection-worker",
        runtime,
        from_time=observed_at,
        to_time=NOW,
        limit=100,
        offset=0,
    )
    history = ServiceHistoryDetail.model_validate(response)

    assert history.timeline[0].state.value == ProbeState.READY.value
    assert history.timeline[0].end == observed_at + timedelta(seconds=60)
    assert history.timeline[1].state.value == ProbeState.UNKNOWN.value
    assert history.timeline[1].end == NOW
    assert history.coverage == round(60 / (2 * 60 * 60), 6)
