# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service part tells discovery what it provides (decision P43).

The console shows its agent pages and the inference connections page only when these
capabilities are available.
"""

from types import SimpleNamespace

import pytest

from geonemo.core.api.discovery import _capabilities
from geonemo.core.parts import load_parts

PART = "geonemo.reference.orchestration.agent_service.part"


def _runtime(**attached):
    settings = SimpleNamespace(
        gkb_enabled=False,
        media_gateway_enabled=False,
        public_console_endpoint="/console",
        public_mcp_endpoint="/mcp",
    )
    return SimpleNamespace(
        settings=settings,
        parts=load_parts((PART,)),
        artifact_catalog=None,
        spatial_catalog=None,
        status_store=None,
        telemetry_store=None,
        **attached,
    )


def _by_name(runtime):
    return {capability.name: capability for capability in _capabilities(runtime)}


@pytest.mark.parametrize(
    ("attached", "agents", "connections"),
    [
        ({}, False, False),
        ({"agent_store": object()}, True, False),
        ({"inference": object()}, False, True),
        ({"agent_store": object(), "inference": object()}, True, True),
    ],
)
def test_agent_service_capabilities_follow_what_the_part_attached(attached, agents, connections):
    capabilities = _by_name(_runtime(**attached))
    assert capabilities["agent_service"].available is agents
    assert capabilities["inference_connections"].available is connections
    assert "/v1/agent-definitions" in capabilities["agent_service"].routes
    assert capabilities["inference_connections"].routes == (
        "/v1/inference-gateways",
        "/v1/inference-connections",
    )


def test_agent_service_capabilities_sit_after_the_toolkits_and_before_mcp():
    names = list(_by_name(_runtime()))
    assert names[-3:] == ["agent_service", "inference_connections", "mcp"]
