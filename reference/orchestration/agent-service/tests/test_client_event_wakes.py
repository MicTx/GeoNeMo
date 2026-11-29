# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from pydantic import ValidationError

from geonemo.client import GeoNeMoClient
from geonemo.reference.orchestration.agent_service.client.event_wakes import WakePolicy
from geonemo.reference.orchestration.agent_service.client.inference import AgentsClient


def test_wake_client_preserves_auth_and_idempotency_and_parses_history():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200,
            json={"items": [], "total": 0, "limit": 50, "offset": 0}
            if request.method == "GET"
            else {"id": "instance"},
        )

    with GeoNeMoClient(
        "https://services.test",
        project_id="scope",
        token="offline-owner",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as client:
        agents = AgentsClient(transport=client.transport)
        agents.wake_policy("instance", WakePolicy(catalog_changes=True))
        agents.wake("instance", idempotency_key="stable-owner-key")
        assert agents.wake_history("instance").total == 0
        assert agents.wake_deliveries("instance").items == []
    assert seen[0].method == "PUT" and json.loads(seen[0].content)["debounce_seconds"] == 60
    assert seen[1].headers["Idempotency-Key"] == "stable-owner-key"
    assert all(r.headers["Authorization"] == "Bearer offline-owner" for r in seen)
    with pytest.raises(ValidationError):
        WakePolicy.model_validate({"catalog_changes": True, "collections": ["outside"]})
