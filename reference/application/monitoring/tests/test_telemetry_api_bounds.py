# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public telemetry requests are bounded.

Moved from core/tests/test_api_contract.py
(test_public_requests_are_bounded_and_backend_errors_are_sanitized), whose service fixture
it uses: the telemetry routes are monitoring's.
"""

from __future__ import annotations

from test_api_contract import service_clients as service_clients


def test_public_telemetry_requests_are_bounded(service_clients) -> None:
    http_client, _, _ = service_clients
    assert (
        http_client.post(
            "/v1/telemetry/events/batch",
            json={
                "items": [
                    {
                        "id": "evt_oversized",
                        "timestamp": "2026-08-15T00:00:00Z",
                        "event_type": "contract",
                        "service_id": "test",
                        "component": "test",
                        "operation": "test",
                        "outcome": "rejected",
                        "message": "x" * 16_385,
                    }
                ]
            },
        ).status_code
        == 422
    )
