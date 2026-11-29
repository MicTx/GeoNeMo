# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Knowledge names the tools for its routes and uses users' connections through the port.

Decisions P212 and P215 (#95): the toolkit's route table is knowledge's registration, and
a user's connection is resolved by the orchestration that owns it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from geonemo.client.orchestration import (
    ConnectionResolution,
    OrchestrationUnavailableError,
)
from geonemo.core.access.security import SCOPES, Principal
from geonemo.core.parts import CheckedTools
from geonemo.knowledge.inference_gateways import (
    Gateway,
    InferenceGateways,
    OrchestrationConnections,
)
from geonemo.knowledge.workload_routes import workload_tools


def request(method, path, params=None):
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"x-geonemo-project-id", b"coast")],
            "path_params": params or {},
        }
    )


WORKLOAD = Principal(
    "alice",
    frozenset(SCOPES),
    "deployment",
    {"project_id": "coast", "collections": ["north"], "tools": ["retrieval_contracts"]},
)


@pytest.mark.parametrize(
    ("method", "path", "tools"),
    [
        (
            "GET",
            "/v1/catalog/collections",
            {"catalog_list_collections", "catalog_search", "catalog_summary"},
        ),
        ("POST", "/v1/catalog/north/scan", {"catalog_scan"}),
        ("GET", "/v1/media/asset", {"media_inspect"}),
        ("POST", "/v1/ontology/search", {"ontology_search"}),
    ],
)
def test_knowledge_names_the_tools_for_its_routes(method, path, tools):
    assert workload_tools(request(method, path), SimpleNamespace(), WORKLOAD, {}) == tools


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/vessel-detection/sentinel-2/runs"),
        ("POST", "/v1/gkb/artifacts/finding/ship-visualization"),
        ("DELETE", "/v1/media/asset"),
        ("GET", "/v1/agents"),
    ],
)
def test_other_routes_are_left_to_their_parts(method, path):
    # A pack's route, or one that needs a tool nobody names, is not knowledge's to decide.
    assert workload_tools(request(method, path), SimpleNamespace(), WORKLOAD, {}) is None


def test_retrieval_checks_its_tool_before_its_sources():
    named = workload_tools(
        request("GET", "/v1/retrieval/contracts"), SimpleNamespace(), WORKLOAD, {}
    )
    assert named == {"retrieval_contracts"} and isinstance(named, CheckedTools)
    with pytest.raises(HTTPException, match="outside workload authority"):
        workload_tools(
            request("POST", "/v1/retrieval/corpora"),
            SimpleNamespace(retrieval_service=None),
            WORKLOAD,
            {},
        )


class Port:
    def __init__(self):
        self.requests = []
        self.failure = None

    def resolve_connection(self, connection_id, request):
        self.requests.append((connection_id, request))
        if self.failure is not None:
            raise self.failure
        if request.owner_id != "alice":
            raise HTTPException(404, "connection not found")
        return ConnectionResolution(
            connection={
                "id": connection_id,
                "owner_id": "alice",
                "name": "Mine",
                "gateway_id": "private-1",
                "revision": 2,
            },
            gateway={"id": "private-1", "name": "Private", "base_url": "https://p.test/v1"},
            binding={
                "owner_id": "alice",
                "connection_id": connection_id,
                "connection_revision": 2,
                "gateway_id": "private-1",
                "gateway_revision": "r",
            },
            credential="secret" if request.credential else None,
        )


def test_connections_are_resolved_through_the_orchestration():
    port = Port()
    registered = Gateway(id="build", name="Build", base_url="https://build.test/v1")
    gateways = InferenceGateways(SimpleNamespace(store=None), [registered])
    gateways.connections = OrchestrationConnections(gateways, lambda: port)
    alice = Principal("alice", frozenset(SCOPES))
    row = gateways.connection(alice, "c1")
    assert row["name"] == "Mine" and not port.requests[-1][1].active
    # The private gateway its resolution returned, for the same owner only.
    assert gateways.gateway("private-1", alice).name == "Private"
    with pytest.raises(HTTPException):
        gateways.gateway("private-1", Principal("bob", frozenset(SCOPES)))
    assert gateways.gateway("build") is registered
    snapshot = gateways.snapshot_connection(alice, "c1")
    assert snapshot["connection_revision"] == 2
    resolved, gateway = gateways.resolve_connection(alice, "c1", binding=snapshot)
    assert gateway.id == "private-1" and port.requests[-1][1].binding == snapshot
    # The secret is read only when asked, against the binding just resolved.
    assert all(not request.credential for _, request in port.requests)
    assert gateways.credential(resolved) == "secret"
    assert port.requests[-1][1].credential and port.requests[-1][1].binding == snapshot
    port.failure = OrchestrationUnavailableError("down")
    with pytest.raises(HTTPException) as unavailable:
        gateways.connection(alice, "c1")
    assert unavailable.value.status_code == 503
