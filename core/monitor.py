# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Polling health monitor used by the standalone worker process."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx

from geonemo.client.status import HealthResponse

from .api.health import runtime_service_probes
from .health import (
    ProbeState,
    ServiceObservation,
    ServiceProbe,
    ServiceProbeResult,
    readiness_payload,
)
from .heartbeats import record_component_heartbeat
from .runtime import ServiceRuntime

ReadinessFetcher = Callable[[str], HealthResponse]


def _fetch_readiness(endpoint: str) -> HealthResponse:
    url = f"{endpoint.rstrip('/')}/v1/health/ready"
    with httpx.Client(timeout=4.0, follow_redirects=False) as client:
        response = client.get(url)
    if response.status_code not in {200, 503}:
        response.raise_for_status()
    return HealthResponse.model_validate(response.json())


def _authoritative_results(
    probes: Sequence[ServiceProbe],
    readiness: HealthResponse,
) -> list[ServiceProbeResult]:
    checks = {check.name: check for check in readiness.checks}
    if len(checks) != len(readiness.checks):
        raise ValueError("authoritative readiness returned duplicate service checks")
    observed_at = readiness.observed_at.isoformat()
    results: list[ServiceProbeResult] = []
    for probe in probes:
        check = checks.get(probe.service_id)
        if check is None:
            results.append(
                ServiceProbeResult(
                    service_id=probe.service_id,
                    display_name=probe.display_name,
                    required=probe.required,
                    state=ProbeState.UNKNOWN,
                    observed_at=observed_at,
                    latency_ms=0.0,
                    detail="authoritative readiness omitted service",
                )
            )
            continue
        results.append(
            ServiceProbeResult(
                service_id=probe.service_id,
                display_name=probe.display_name,
                required=probe.required,
                state=ProbeState(check.state.value),
                observed_at=observed_at,
                latency_ms=check.latency_ms or 0.0,
                detail=check.detail,
            )
        )
    return results


def _unavailable_results(probes: Sequence[ServiceProbe]) -> list[ServiceProbeResult]:
    observed_at = datetime.now(UTC).isoformat()
    results: list[ServiceProbeResult] = []
    for probe in probes:
        state = ProbeState.UNKNOWN
        detail = "authoritative readiness unavailable"
        if probe.service_id == "geonemo-services-api":
            state = ProbeState.FAILED
        elif probe.service_id == "health-monitor":
            state = ProbeState.READY
            detail = "monitor cycle is running"
        results.append(
            ServiceProbeResult(
                service_id=probe.service_id,
                display_name=probe.display_name,
                required=probe.required,
                state=state,
                observed_at=observed_at,
                latency_ms=0.0,
                detail=detail,
            )
        )
    return results


def run_monitor_cycle(
    runtime: ServiceRuntime,
    *,
    readiness_fetcher: ReadinessFetcher = _fetch_readiness,
) -> dict[str, Any]:
    record_component_heartbeat(runtime, "health-monitor")
    probes = tuple(runtime_service_probes(runtime))
    try:
        readiness = readiness_fetcher(runtime.settings.services_api_endpoint)
        results = _authoritative_results(probes, readiness)
    except Exception as exc:  # noqa: BLE001 - uncertainty is persisted as bounded state
        results = _unavailable_results(probes)
        runtime.error_reporter.capture(
            exc,
            component="health-monitor",
            operation="authoritative-readiness",
        )
    observed_at = datetime.now(UTC)
    persisted = False
    if runtime.status_store is not None:
        try:
            runtime.status_store.record_observations(
                [ServiceObservation.from_probe_result(result) for result in results],
                cycle_at=observed_at,
            )
            persisted = True
        except Exception as exc:  # noqa: BLE001 - observations remain visible on stdout
            runtime.error_reporter.capture(
                exc,
                component="health-monitor",
                operation="record-observations",
            )
    payload = readiness_payload(results)
    payload["persisted"] = persisted
    return payload
