# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime

import httpx

from geonemo.client import IncidentQuery, StatusClient, StatusHistoryQuery

NOW = datetime(2026, 8, 15, 12, tzinfo=UTC)


def test_status_client_uses_health_summary_history_and_incident_routes():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path == "/v1/health/live":
            return httpx.Response(
                200,
                json={
                    "status": "ready",
                    "service_id": "geonemo-services",
                    "observed_at": NOW.isoformat(),
                    "live": True,
                    "checks": [],
                },
                request=request,
            )
        if path == "/v1/health/ready":
            return httpx.Response(
                503,
                json={
                    "status": "degraded",
                    "service_id": "geonemo-services",
                    "observed_at": NOW.isoformat(),
                    "ready": False,
                    "checks": [
                        {
                            "name": "gkb-projection",
                            "state": "degraded",
                            "detail": "projection pending",
                        }
                    ],
                },
                request=request,
            )
        if path == "/v1/status":
            return httpx.Response(
                200,
                json={
                    "status": "degraded",
                    "generated_at": NOW.isoformat(),
                    "window": request.url.params["window"],
                    "services": [
                        {
                            "service_id": "gkb-projection",
                            "display_name": "GKB projection",
                            "state": "degraded",
                        }
                    ],
                },
                request=request,
            )
        if path.endswith("/history-detail"):
            return httpx.Response(
                200,
                json={
                    "service_id": "gkb-projection",
                    "window_start": NOW.isoformat(),
                    "window_end": NOW.isoformat(),
                    "coverage": 1.0,
                    "availability": 0.0,
                    "proportions": {"degraded": 1.0},
                    "timeline": [],
                    "items": [
                        {
                            "service_id": "gkb-projection",
                            "state": "degraded",
                            "observed_at": NOW.isoformat(),
                            "latency_ms": 10,
                        }
                    ],
                    "limit": 5,
                    "offset": 0,
                    "total": 1,
                },
                request=request,
            )
        if path == "/v1/status/incidents":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "incident_id": "inc-gkb-1",
                            "service_id": "gkb-projection",
                            "opened_at": NOW.isoformat(),
                            "detected_at": NOW.isoformat(),
                            "current_state": "degraded",
                            "worst_state": "failed",
                            "status": "open",
                        }
                    ],
                    "limit": 10,
                    "offset": 0,
                    "total": 1,
                },
                request=request,
            )
        raise AssertionError(path)

    client = StatusClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.liveness().live is True
    assert client.readiness().ready is False
    assert client.summary(window="7d").window == "7d"
    assert (
        client.history_detail(
            "gkb-projection",
            StatusHistoryQuery(limit=5),
        )
        .items[0]
        .state
        == "degraded"
    )
    assert (
        client.incidents(IncidentQuery(service_id="gkb-projection", status="open", limit=10))
        .items[0]
        .incident_id
        == "inc-gkb-1"
    )

    assert [request.url.path for request in seen] == [
        "/v1/health/live",
        "/v1/health/ready",
        "/v1/status",
        "/v1/status/services/gkb-projection/history-detail",
        "/v1/status/incidents",
    ]
    assert dict(seen[-1].url.params) == {
        "limit": "10",
        "offset": "0",
        "service_id": "gkb-projection",
        "status": "open",
    }
