# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import asynccontextmanager

import pytest

from geonemo.mcp.auth import authenticated_mcp_transport


@pytest.mark.parametrize("render_budget,expected_read", [("600", 630), ("900", 930), ("60", 300)])
def test_authenticated_transport_retains_report_budget_and_closes_client(
    monkeypatch, render_budget, expected_read
):
    monkeypatch.setenv("GEONEMO_MCP_RENDER_TIMEOUT_SECONDS", render_budget)
    observed = {}

    @asynccontextmanager
    async def fixture_stream(endpoint, *, http_client):
        observed["endpoint"] = endpoint
        observed["client"] = http_client
        assert http_client.headers["Authorization"] == "Bearer offline-test-token"
        assert http_client.timeout.connect == 30
        assert http_client.timeout.write == 30
        assert http_client.timeout.pool == 30
        assert http_client.timeout.read == expected_read
        assert not http_client.follow_redirects
        yield ("offline-read", "offline-write", "offline-session")

    monkeypatch.setattr("mcp.client.streamable_http.streamable_http_client", fixture_stream)
    transport = authenticated_mcp_transport("https://mcp.test/mcp", "offline-test-token")

    async def scenario():
        async with transport as streams:
            assert streams[0] == "offline-read"
            assert not observed["client"].is_closed
        assert observed["client"].is_closed

    asyncio.run(scenario())
