# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One API process per service, and the toolkit API forwarding the others (phase 7, #94)."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from geonemo.core.api.app import create_app
from geonemo.core.api.routing import service_for
from geonemo.core.config import Settings
from geonemo.core.parts import part_names

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("get", "put", "post", "delete", "patch")


def _operations(document):
    return {(p, m) for p, item in document["paths"].items() for m in item if m in METHODS}


@pytest.fixture(scope="module")
def role_apps():
    return {
        role: create_app(role=role) for role in ("all", "toolkit", "agent-service", "monitoring")
    }


def _every_default_part():
    # The parts this checkout's parts list names (deploy/development/parts.yaml).
    for name in part_names()[0]:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            return False
    return True


def test_the_roles_partition_the_served_api(role_apps):
    served = _operations(json.loads((ROOT / "contracts/openapi/v1.json").read_text()))
    documents = {role: _operations(app.openapi()) for role, app in role_apps.items()}
    if _every_default_part():
        assert documents["all"] == served
    else:
        # Without some optional parts the server serves part of the contract (section 2.7).
        assert documents["all"] <= served
    served = documents["all"]
    health = {(p, m) for p, m in served if p.startswith("/v1/health/")}
    parts = [documents[role] - health for role in ("toolkit", "agent-service", "monitoring")]
    assert set().union(*parts) | health == served
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


def test_the_routing_table_matches_each_roles_routes(role_apps):
    for role in ("toolkit", "agent-service", "monitoring"):
        for path, _method in _operations(role_apps[role].openapi()):
            if not path.startswith("/v1/health/"):
                assert service_for(path) == role, path
    assert service_for("/v1/runs/run-1/activity") == "monitoring"
    assert service_for("/v1/runs/run-1/events") == "agent-service"
    assert service_for("/v1/agent-monitoring") == "monitoring"
    assert service_for("/v1/agents/a/releases") == "agent-service"
    assert service_for("/v1/agentsx") == "toolkit"


def test_only_the_toolkit_role_serves_auth_and_oauth(role_apps):
    def paths(app):
        # Included routers are wrapped (FastAPI 0.141), so read them from the document.
        top = {getattr(route, "path", "") for route in app.routes}
        return top | set(app.openapi()["paths"])

    for route in ("/v1/auth/me", "/token", "/authorize"):
        assert route in paths(role_apps["toolkit"])
        assert route not in paths(role_apps["agent-service"])
        assert route not in paths(role_apps["monitoring"])
    assert "/v1/health/live" in paths(role_apps["agent-service"])


def test_an_unknown_role_is_refused():
    with pytest.raises(ValueError, match="unknown API role"):
        create_app(role="gateway")


def test_endpoints_name_known_services_and_plain_urls():
    Settings(api_service_endpoints={"agent-service": "http://agent-service-api:8000/"})
    for bad in (
        {"toolkit": "http://services-api:8000"},
        {"monitoring": "http://user:secret@monitoring-api:8000"},
        {"monitoring": "ftp://monitoring-api"},
    ):
        with pytest.raises(ValueError, match="API service endpoints"):
            Settings(api_service_endpoints=bad)


def _stream(data: bytes):
    async def chunks():
        yield data

    return chunks()


def _forwarding_client(handler):
    settings = Settings(
        api_role="toolkit",
        auth_enabled=False,
        api_service_endpoints={
            "agent-service": "http://agent-service-api:8000",
            "monitoring": "http://monitoring-api:8000",
        },
    )
    runtime = SimpleNamespace(settings=settings)
    application = create_app(
        settings=settings, runtime=runtime, forward_transport=httpx.MockTransport(handler)
    )
    application.state.runtime = runtime
    return TestClient(application)


def test_other_services_paths_are_forwarded_as_they_came():
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            201,
            headers={"x-upstream": "agent", "connection": "close", "content-type": "text/plain"},
            content=_stream(b"created"),
        )

    with _forwarding_client(handler) as client:
        response = client.post(
            "/v1/deployments/d-1/stop?reason=done",
            content=b'{"a": 1}',
            headers={"authorization": "Bearer t", "cookie": "geonemo_session=s", "te": "x"},
        )
    assert response.status_code == 201 and response.content == b"created"
    assert response.headers["x-upstream"] == "agent"
    (request,) = seen
    assert str(request.url) == "http://agent-service-api:8000/v1/deployments/d-1/stop?reason=done"
    assert request.content == b'{"a": 1}'
    assert request.headers["authorization"] == "Bearer t"
    assert request.headers["cookie"] == "geonemo_session=s"
    assert "te" not in request.headers


def test_monitorings_run_activity_goes_to_monitoring_and_the_toolkit_serves_its_own():
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=_stream(b'{"items": []}'))

    with _forwarding_client(handler) as client:
        assert client.get("/v1/runs/r-1/activity").status_code == 200
        assert client.get("/v1/health/live").status_code == 200
    assert seen == ["http://monitoring-api:8000/v1/runs/r-1/activity"]


def test_an_unreachable_service_is_a_502():
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with _forwarding_client(handler) as client:
        response = client.get("/v1/agents")
    assert response.status_code == 502
    assert response.json() == {"detail": "the agent-service API is unavailable"}


def test_a_service_that_never_answers_is_a_504_after_the_header_deadline():
    import asyncio

    from geonemo.core.api.forwarding import ServiceForwarding

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        return httpx.Response(200)

    async def toolkit(scope, receive, send):  # pragma: no cover - never reached
        raise AssertionError("a forwarded path must not reach the toolkit app")

    forwarding = ServiceForwarding(
        toolkit,
        endpoints={"agent-service": "http://agent-service-api:8000"},
        transport=httpx.MockTransport(handler),
        response_headers_timeout=0.05,
    )
    # No lifespan: the stand-in toolkit app serves nothing.
    response = TestClient(forwarding).get("/v1/agents")
    assert response.status_code == 504
    assert response.json() == {"detail": "the agent-service API did not answer in time"}


def test_streamed_responses_pass_through_in_chunks():
    async def handler(request: httpx.Request) -> httpx.Response:
        async def events():
            for index in range(3):
                yield f"data: {index}\n\n".encode()

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=events())

    with _forwarding_client(handler) as client:
        with client.stream("GET", "/v1/runs/r-1/events") as response:
            body = b"".join(response.iter_raw())
    assert body == b"data: 0\n\ndata: 1\n\ndata: 2\n\n"


def test_status_probes_each_api_process_the_toolkit_forwards_to(monkeypatch):
    from geonemo.core.api import health

    probed = []
    monkeypatch.setattr(health, "probe_http_endpoint", lambda url: probed.append(url))
    endpoints = {
        "monitoring": "http://monitoring-api:8000",
        "agent-service": "http://agent-service-api:8000",
    }
    settings = SimpleNamespace(
        services_api_endpoint="http://services-api:8000",
        mcp_endpoint="http://services-mcp:8200",
        phoenix_endpoint="http://phoenix:6006",
        api_service_endpoints=endpoints,
    )
    probes = health.runtime_service_probes(SimpleNamespace(settings=settings))
    ids = [probe.service_id for probe in probes]
    assert ids[:3] == ["geonemo-services-api", "agent-service-api", "monitoring-api"]
    for probe in probes[1:3]:
        assert probe.required and probe.enabled
        probe.probe()
    assert probed == [
        "http://agent-service-api:8000/v1/health/live",
        "http://monitoring-api:8000/v1/health/live",
    ]
    settings.api_service_endpoints = {}
    assert "agent-service-api" not in {
        probe.service_id
        for probe in health.runtime_service_probes(SimpleNamespace(settings=settings))
    }
