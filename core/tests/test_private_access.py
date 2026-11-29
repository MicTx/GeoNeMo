# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline identity, registered gateway and external-client authorization contracts.

Users' own provider connections and agent workloads belong to the agent service; their
authorization tests are in reference/orchestration/agent-service/tests/
test_agent_private_access.py.
"""

from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
from fastapi import HTTPException
from starlette.testclient import TestClient

from geonemo.core.access.security import COOKIE, SCOPES, AccessService, Principal, digest
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.knowledge.inference_gateways import Gateway, InferenceGateways, OpenAICompatibleAdapter


class Secrets:
    def __init__(self):
        self.values = {}

    def put(self, name, value):
        # Reviewed PlatformSecretCreateRequest constraint from Platform 0.5.0.
        # Use the real boundary so UUID-sized launches cannot pass with invalid names.
        assert len(name) <= 63 and re.fullmatch(r"[a-z](?!.*--)[a-z0-9\-@.+_]{1,62}(?<!-)", name)
        self.values["default/" + name] = value
        return "default/" + name

    def get(self, reference):
        return self.values[reference]


@pytest.fixture
def system(monkeypatch):
    monkeypatch.setattr("geonemo.core.api.app.configure_tracing", lambda **kwargs: None)
    settings = Settings(
        _env_file=None, auth_enabled=True, mcp_delegation_key="internal-fixture-key"
    )
    store = MemoryAccessStore()
    access = AccessService(settings, store)
    secret_store = Secrets()
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "CaseSensitive/model"}]})

    adapter = OpenAICompatibleAdapter(httpx.Client(transport=httpx.MockTransport(handler)))
    registry = [
        Gateway(id=name, name=name, base_url=f"https://{name}.test/v1")
        for name in ["build", "inference", "third-gateway"]
    ]
    # The operator's registered gateways only: users' own connections are the agent service's,
    # and its tests cover them (reference/orchestration/agent-service/tests).
    inference = InferenceGateways(access, registry, {"openai-compatible": adapter})
    runtime = SimpleNamespace(settings=settings, access=access, inference_gateways=inference)
    app = create_app(settings=settings, runtime=runtime)
    app.state.runtime = runtime
    return SimpleNamespace(
        settings=settings,
        store=store,
        access=access,
        secrets=secret_store,
        inference=inference,
        requests=requests,
        runtime=runtime,
        app=app,
        alice=Principal("alice", frozenset(SCOPES)),
        bob=Principal("bob", frozenset(SCOPES)),
    )


def bearer(system, user="alice", audience="api", scopes=None):
    token, row = system.access.issue(
        user,
        scopes or SCOPES,
        system.access.api_resource if audience == "api" else system.access.mcp_resource,
    )
    return {"Authorization": "Bearer " + token}, row


def test_audiences_expiry_revocation_and_cookie_csrf(system):
    with TestClient(system.app) as client:
        headers, row = bearer(system)
        assert client.get("/v1/auth/me", headers=headers).status_code == 200
        wrong, _ = bearer(system, audience="mcp")
        assert client.get("/v1/auth/me", headers=wrong).status_code == 401
        row["expires_at"] = 0
        system.store.put("credential", row["id"], row)
        assert client.get("/v1/auth/me", headers=headers).status_code == 401
        client.cookies.set(COOKIE, system.access.session("alice"))
        body = {"name": "CLI", "audience": "api", "scopes": ["services:read"]}
        assert client.post("/v1/auth/tokens", json=body).status_code == 403
        response = client.post(
            "/v1/auth/tokens",
            json=body,
            headers={"Origin": system.settings.public_console_endpoint},
        )
        assert response.status_code == 201, response.text
        value = response.json()
        assert value["token"] not in json.dumps(list(system.store.records.values()), default=str)
        assert value["token"] not in client.get("/v1/auth/tokens").text
        external = {"Authorization": "Bearer " + value["token"]}
        assert client.get("/v1/auth/me", headers=external).status_code == 200
        assert (
            client.put(
                "/v1/embedding-default", headers=external, json={"profile_id": "x"}
            ).status_code
            == 403
        )
        client.delete(
            "/v1/auth/tokens/" + value["id"],
            headers={"Origin": system.settings.public_console_endpoint},
        )
        assert client.get("/v1/auth/me", headers=external).status_code == 401


def test_oauth_pkce_refresh_rotation_replay_and_consent(system):
    import hashlib
    from base64 import urlsafe_b64encode

    with TestClient(system.app) as client:
        redirect = "http://127.0.0.1:8765/callback"
        registered = client.post(
            "/register",
            json={
                "client_name": "Offline external client",
                "redirect_uris": [redirect],
                "token_endpoint_auth_method": "none",
                "grant_types": ["authorization_code", "refresh_token"],
            },
        )
        assert registered.status_code == 201, registered.text
        client_id = registered.json()["client_id"]
        verifier = "a" * 48
        challenge = (
            urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        )
        parameters = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect,
            "resource": system.access.api_resource,
            "scope": "services:read agents:control",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "state-value",
        }
        result = client.get("/authorize?" + urlencode(parameters), follow_redirects=False)
        assert result.status_code == 302, result.text
        request_id = parse_qs(urlsplit(result.headers["location"]).query)["request_id"][0]
        session = system.access.session("alice")
        client.cookies.set(COOKIE, session)
        csrf = system.store.get("session", digest(session))["csrf"]
        consent_page = client.get("/v1/auth/consent", params={"request_id": request_id})
        assert consent_page.status_code == 200
        assert consent_page.headers["content-security-policy"] == (
            "default-src 'none'; form-action 'self' http://127.0.0.1:8765; frame-ancestors 'none'"
        )
        approved = client.post(
            "/v1/auth/consent",
            data={"request_id": request_id, "csrf": csrf, "decision": "allow"},
            follow_redirects=False,
        )
        assert approved.status_code == 303, approved.text
        code = parse_qs(urlsplit(approved.headers["location"]).query)["code"][0]
        payload = {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "redirect_uri": redirect,
            "resource": system.access.api_resource,
            "code": code,
            "code_verifier": "wrong-verifier",
        }
        assert client.post("/token", data=payload).status_code == 400
        payload["code_verifier"] = verifier
        exchanged = client.post("/token", data=payload)
        assert exchanged.status_code == 200, exchanged.text
        tokens = exchanged.json()
        assert client.post("/token", data=payload).status_code == 400
        assert (
            client.get(
                "/v1/auth/me", headers={"Authorization": "Bearer " + tokens["access_token"]}
            ).status_code
            == 200
        )
        refresh = {
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": tokens["refresh_token"],
        }
        rotated = client.post("/token", data=refresh)
        assert rotated.status_code == 200, rotated.text
        assert rotated.json()["refresh_token"] != tokens["refresh_token"]
        assert client.post("/token", data=refresh).status_code == 400
        assert (
            client.get(
                "/v1/auth/me", headers={"Authorization": "Bearer " + rotated.json()["access_token"]}
            ).status_code
            == 401
        )


def test_model_discovery_refuses_redirects_and_does_not_leak_keys(system):
    adapter = OpenAICompatibleAdapter(
        httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    302, headers={"location": "https://other.test/models"}
                )
            )
        )
    )
    with pytest.raises(HTTPException) as error:
        adapter.models(system.inference.gateway("build"), "private-key")
    assert error.value.status_code == 502
    assert "private-key" not in str(error.value)


@pytest.mark.parametrize("subnets", [[{"Subnet": "172.20.0.0/24"}], []])
def test_management_inventory_closes_non_context_manager_docker_client(monkeypatch, subnets):
    import ipaddress
    import sys
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "inventory_guard", Path("deploy/images/nemo-platform/management_guard.py")
    )
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    requested = []
    closed = []

    def get_network(name):
        requested.append(name)
        return SimpleNamespace(attrs={"IPAM": {"Config": subnets}})

    # Docker SDK 7's client supports close(), but is not a context manager.
    client = SimpleNamespace(
        networks=SimpleNamespace(get=get_network), close=lambda: closed.append(True)
    )
    monkeypatch.setitem(sys.modules, "docker", SimpleNamespace(from_env=lambda: client))
    monkeypatch.setenv("GEONEMO_NEMO_MANAGEMENT_NETWORK", "backend-private")
    if subnets:
        assert guard.management_subnets() == (ipaddress.ip_network("172.20.0.0/24"),)
        assert guard.management_subnets() == (ipaddress.ip_network("172.20.0.0/24"),)
    else:
        with pytest.raises(RuntimeError, match="no reviewed IPAM subnet"):
            guard.management_subnets()
    assert requested == ["backend-private"]
    assert closed == [True]


@pytest.mark.parametrize(
    ("method", "path", "accepted"),
    [
        ("POST", "/apis/files/v2/workspaces/default/filesets/own/otlp/v1/logs", True),
        ("PUT", "/apis/files/v2/workspaces/default/filesets/own/-/results/result.json", True),
        ("GET", "/apis/jobs/v2/workspaces/default/jobs/job-own", True),
        ("POST", "/apis/jobs/v2/workspaces/default/jobs/job-own/results/result", True),
        ("POST", "/apis/jobs/v2/workspaces/default/jobs/job-own/cancel", False),
        ("DELETE", "/apis/files/v2/workspaces/default/filesets/own", False),
        ("GET", "/apis/files/v2/workspaces/default/filesets/other/-/key", False),
        ("GET", "/apis/files/v2/workspaces/default/filesets/own/-/../other/key", False),
        ("POST", "/apis/jobs/v2/workspaces/default/jobs/job-other/results/result", False),
        ("GET", "/apis/secrets/v2/workspaces/default/secrets/key/access", False),
    ],
)
def test_worker_data_routes_cannot_access_other_jobs_secrets_or_controls(method, path, accepted):
    spec = importlib.util.spec_from_file_location(
        "worker_route_guard", Path("deploy/images/nemo-platform/management_guard.py")
    )
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    assert guard.task_data_route(method, path, "default", "job-own", "own") is accepted


def test_worker_data_grant_requires_live_plane_owned_docker_peer(monkeypatch):
    import sys
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "worker_peer_guard", Path("deploy/images/nemo-platform/management_guard.py")
    )
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    attrs = {
        "State": {"Running": True},
        "Config": {
            "Labels": {
                "nmp.nvidia.com/managed_by": "jobs-controller",
                "nmp.nvidia.com/jobs_controller_instance_id": "plane-owner",
                "nmp.nvidia.com/job_type": "job",
                "nmp.nvidia.com/job_workspace_id": "default",
                "nmp.nvidia.com/job_id": "job-own",
            },
            "Env": ["NEMO_JOB_FILESET=own"],
        },
        "NetworkSettings": {"Networks": {"runtime": {"IPAddress": "172.21.0.3"}}},
    }
    closed = []
    client = SimpleNamespace(
        containers=SimpleNamespace(list=lambda **kwargs: [SimpleNamespace(attrs=attrs)]),
        close=lambda: closed.append(True),
    )
    monkeypatch.setitem(sys.modules, "docker", SimpleNamespace(from_env=lambda: client))
    monkeypatch.setenv("NMP_JOBS_DOCKER_OWNER_ID", "plane-owner")
    monkeypatch.setenv("NEMO_JOBS_DEFAULT_DOCKER_NETWORK", "runtime")
    path = "/apis/files/v2/workspaces/default/filesets/own/otlp/v1/logs"
    assert guard.allowed_task_data("172.21.0.3", "POST", path)
    assert not guard.allowed_task_data("172.21.0.4", "POST", path)
    assert not guard.allowed_task_data("", "POST", path)
    attrs["State"]["Running"] = False
    assert not guard.allowed_task_data("172.21.0.3", "POST", path)
    attrs["State"]["Running"] = True
    attrs["Config"]["Labels"]["nmp.nvidia.com/jobs_controller_instance_id"] = "another-plane"
    assert not guard.allowed_task_data("172.21.0.3", "POST", path)
    assert len(closed) == 4


def test_job_credentials_resolve_on_backend_before_runtime_dispatch(monkeypatch):
    import sys
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "worker_policy", Path("deploy/images/nemo-platform/job_policy.py")
    )
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    injected = []

    def inject(environment, *, secrets_url):
        injected.append(secrets_url)
        environment["OWNER_KEY"] = "private-fixture"
        return environment

    monkeypatch.setitem(
        sys.modules,
        "nmp.core.jobs.controllers.backends.subprocess_runtime",
        SimpleNamespace(inject_secret_env_vars=inject),
    )
    monkeypatch.setenv("NMP_BASE_URL", "http://backend-only:8080")
    monkeypatch.setenv("GEONEMO_NEMO_TASK_DATA_ENDPOINT", "http://runtime-data:8080")
    environment = {
        "NEMO_JOB_FILESET": "own",
        "NEMO_JOB_SECRETS": "OWNER_KEY=default/owned",
        "NMP_BASE_URL": "http://backend-only:8080",
        "NMP_FILES_URL": "http://backend-only:8080",
        "NMP_JOB_LAUNCHER_OTLP_LOGS_ENDPOINT": "http://backend-only:8080/apis/files/logs",
    }
    args = {"environment": environment}
    policy.bind_task_data_plane(args)
    assert injected == ["http://backend-only:8080"]
    assert args["environment"]["OWNER_KEY"] == "private-fixture"
    assert "NEMO_JOB_SECRETS" not in args["environment"]
    assert args["environment"]["NMP_BASE_URL"] == "http://runtime-data:8080"
    assert args["environment"]["NMP_FILES_URL"] == "http://runtime-data:8080"
    assert args["environment"]["NMP_JOB_LAUNCHER_OTLP_LOGS_ENDPOINT"] == (
        "http://runtime-data:8080/apis/files/logs"
    )
    assert "OWNER_KEY" not in environment


def test_management_guard_uses_peer_not_claimed_identity():
    import ipaddress

    spec = importlib.util.spec_from_file_location(
        "management_guard", Path("deploy/images/nemo-platform/management_guard.py")
    )
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    networks = [ipaddress.ip_network("172.20.0.0/24")]
    assert guard.allowed_peer("172.20.0.3", networks)
    assert guard.allowed_peer("127.0.0.1", networks)
    assert not guard.allowed_peer("172.21.0.3", networks)
    assert not guard.allowed_peer("untrusted", networks)


def test_mcp_delegation_requires_mcp_audience_and_internal_authorization(system):
    with TestClient(system.app) as client:
        headers, _ = bearer(system, audience="mcp")
        assert client.post("/v1/auth/mcp-delegate", headers=headers).status_code == 403
        headers["X-GeoNemo-MCP-Delegation"] = "internal-fixture-key"
        response = client.post("/v1/auth/mcp-delegate", headers=headers)
        assert response.status_code == 200, response.text
        delegated = response.json()
        assert "connections:manage" not in delegated["scopes"]
        assert (
            system.access.authenticate(delegated["token"], system.access.api_resource).user_id
            == "alice"
        )
        api_headers, _ = bearer(system)
        api_headers["X-GeoNemo-MCP-Delegation"] = "internal-fixture-key"
        assert client.post("/v1/auth/mcp-delegate", headers=api_headers).status_code == 401


def test_production_auth_cannot_be_disabled():
    with pytest.raises(ValueError, match="mandatory"):
        Settings(_env_file=None, auth_enabled=False, environment_identity="production")


@pytest.mark.parametrize("caller", ["ordinary", "operator", "offline"])
def test_mcp_delegation_limits_scopes_for_every_caller(system, caller):
    if caller == "offline":
        system.settings.auth_enabled = False
        headers = {"Authorization": "Bearer offline-fixture"}
    else:
        scopes = list(SCOPES)
        if caller == "operator":
            system.settings.gpu_operator_user_ids = ["alice"]
            scopes.append("gpu:manage")
        headers, _ = bearer(system, audience="mcp", scopes=scopes)
    headers["X-GeoNemo-MCP-Delegation"] = "internal-fixture-key"
    with TestClient(system.app) as client:
        response = client.post("/v1/auth/mcp-delegate", headers=headers)
        assert response.status_code == 200, response.text
        delegated = response.json()
        expected = {"services:read", "tools:execute", "gkb:publish"}
        assert set(delegated["scopes"]) == expected
        record = system.store.get("credential", digest(delegated["token"]))
        assert set(record["scopes"]) == expected
        assert record["parent_id"] == digest(headers["Authorization"][7:])
        if caller != "offline":
            delegated_headers = {"Authorization": "Bearer " + delegated["token"]}
            assert (
                client.patch(
                    "/v1/status/gpus/GPU-one", headers=delegated_headers, json={"enabled": False}
                ).status_code
                == 403
            )


def test_delegation_revokes_with_its_originating_token(system):
    with TestClient(system.app) as client:
        headers, parent = bearer(system, audience="mcp")
        headers["X-GeoNemo-MCP-Delegation"] = "internal-fixture-key"
        token = client.post("/v1/auth/mcp-delegate", headers=headers).json()["token"]
        assert system.access.authenticate(token, system.access.api_resource).user_id == "alice"
        system.access.revoke(parent["id"])
        with pytest.raises(HTTPException, match="401"):
            system.access.authenticate(token, system.access.api_resource)


def test_platform_asgi_guard_rejects_forged_forwarded_principals(monkeypatch):
    import ipaddress

    from starlette.applications import Starlette
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    spec = importlib.util.spec_from_file_location(
        "peer_guard", Path("deploy/images/nemo-platform/management_guard.py")
    )
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    monkeypatch.setattr(
        guard, "management_subnets", lambda: [ipaddress.ip_network("172.20.0.0/24")]
    )
    # Restore the global upstream classes when this isolated installation test ends.
    monkeypatch.setattr(Starlette, "__call__", Starlette.__call__)
    monkeypatch.setattr(ProxyHeadersMiddleware, "__call__", ProxyHeadersMiddleware.__call__)
    guard.install()
    app = ProxyHeadersMiddleware(Starlette(), trusted_hosts="*")
    with TestClient(app, client=("172.21.0.3", 1234)) as client:
        assert (
            client.get(
                "/v1/secrets",
                headers={
                    "X-Forwarded-For": "127.0.0.1",
                    "X-Forwarded-User": "administrator",
                    "Authorization": "Bearer forged",
                },
            ).status_code
            == 403
        )
    with TestClient(app, client=("172.20.0.3", 1234)) as client:
        assert client.get("/not-a-route").status_code == 404


def test_oidc_pkce_nonce_issuer_signature_and_state(monkeypatch, system):
    from authlib.integrations.httpx_client import OAuth2Client
    from authlib.jose import JsonWebKey, JsonWebToken
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

    system.settings.oidc_issuer = "https://identity.test"
    system.settings.oidc_client_id = "geonemo-test"
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = JsonWebKey.import_key(
        key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()), {"kid": "offline"}
    )
    metadata = {
        "issuer": "https://identity.test",
        "authorization_endpoint": "https://identity.test/authorize",
        "token_endpoint": "https://identity.test/token",
        "jwks_uri": "https://identity.test/jwks",
    }
    original_client = httpx.Client

    def handler(request):
        return httpx.Response(
            200,
            json={"keys": [private.as_dict(is_private=False)]}
            if request.url.path == "/jwks"
            else metadata,
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: original_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    captured = []

    def token(self, endpoint, **kwargs):
        captured.append(kwargs)
        # OIDC finish consumes the flow before exchanging the code.
        claims = {
            "iss": metadata["issuer"],
            "sub": "person",
            "aud": "geonemo-test",
            "iat": int(time.time()),
            "exp": int(time.time()) + 600,
            "nonce": nonce,
        }
        return {
            "id_token": JsonWebToken(["RS256"])
            .encode({"alg": "RS256", "kid": "offline"}, claims, private)
            .decode()
        }

    monkeypatch.setattr(OAuth2Client, "fetch_token", token)
    url, binding = system.access.oidc_start("/")
    params = parse_qs(urlsplit(url).query)
    state = params["state"][0]
    nonce = params["nonce"][0]
    assert params["code_challenge_method"] == ["S256"]
    assert "verifier" not in url
    with pytest.raises(HTTPException):
        system.access.oidc_finish(state, "code", "wrong-binding")
    session, path = system.access.oidc_finish(state, "code", binding)
    assert system.access.browser(session).user_id == digest("https://identity.test\0person")
    assert len(captured[0]["code_verifier"]) >= 43
    with pytest.raises(HTTPException):
        system.access.oidc_finish(state, "code", binding)
    url, binding = system.access.oidc_start("/")
    state = parse_qs(urlsplit(url).query)["state"][0]
    nonce = "wrong-nonce"
    with pytest.raises(Exception, match="nonce"):
        system.access.oidc_finish(state, "code", binding)


def test_http_mcp_resolves_each_caller_and_applies_audience(system, monkeypatch):
    from mcp.server import MCPServer
    from mcp.server.auth.middleware.auth_context import get_access_token
    from mcp.server.auth.settings import AuthSettings

    from geonemo.mcp.auth import ServicesTokenVerifier, services_token

    original = httpx.AsyncClient
    monkeypatch.setenv("GEONEMO_SERVICES_API_ENDPOINT", system.access.api_resource)
    monkeypatch.setenv("GEONEMO_MCP_DELEGATION_KEY", "internal-fixture-key")
    monkeypatch.setenv("GEONEMO_MCP_HTTP", "1")
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.ASGITransport(app=system.app), **kwargs),
    )
    server = MCPServer(
        "offline-auth",
        auth=AuthSettings(
            issuer_url=system.access.api_resource,
            resource_server_url=system.access.mcp_resource,
            validate_token_resource=True,
            required_scopes=["services:read"],
        ),
        token_verifier=ServicesTokenVerifier(),
    )

    @server.tool(structured_output=True)
    def caller() -> dict[str, str]:
        context = get_access_token()
        delegated = services_token(system.access.api_resource)
        return {
            "caller": system.access.authenticate(delegated, system.access.api_resource).user_id,
            "subject": context.subject,
        }

    app = server.streamable_http_app(stateless_http=True, json_response=True, host="testserver")
    with TestClient(app) as client:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "caller", "arguments": {}},
        }
        for user in ["alice", "bob", "alice"]:
            headers, _ = bearer(system, user, audience="mcp")
            headers.update(
                {
                    "Accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": "2025-11-25",
                }
            )
            response = client.post("/mcp", headers=headers, json=payload)
            assert response.status_code == 200, response.text
            assert not response.json()["result"].get("isError"), response.text
            assert response.json()["result"]["structuredContent"]["caller"] == user
        wrong, _ = bearer(system, audience="api")
        wrong.update({"Accept": "application/json, text/event-stream"})
        assert client.post("/mcp", headers=wrong, json=payload).status_code == 401
        metadata = client.get("/.well-known/oauth-protected-resource/mcp")
        assert metadata.status_code == 200
        assert metadata.json()["resource"] == system.access.mcp_resource


def test_host_local_deployment_check_is_short_lived_scoped_and_not_a_browser_identity(system):
    result = system.access.deployment_check_credentials(publication=True, lifetime=60)
    for name, resource in (
        ("api", system.access.api_resource),
        ("mcp", system.access.mcp_resource),
    ):
        principal = system.access.authenticate(result[name]["token"], resource)
        assert principal.user_id == "host-local-deployment-check"
        assert principal.scopes == {"services:read", "tools:execute", "gkb:publish"}
        with pytest.raises(HTTPException):
            principal.require("connections:manage")
        assert result[name]["expires_at"] < time.time() + 61
    with pytest.raises(ValueError):
        system.access.deployment_check_credentials(lifetime=3601)
    assert result["api"]["token"] not in json.dumps(list(system.store.records.values()))


def test_all_authenticated_gpu_operators_exclude_workloads_and_deployment_checks(system):
    system.settings.gpu_all_authenticated_operators = True
    users = [
        system.access.identity("https://issuer.example", name, name) for name in ("alice", "bob")
    ]
    credentials = []
    for user in users:
        session = system.access.session(user)
        assert "gpu:manage" in system.access.browser(session).scopes
        token, _ = system.access.issue(user, ["gpu:manage"], system.access.api_resource)
        credentials.append(token)
        assert "gpu:manage" in system.access.authenticate(token, system.access.api_resource).scopes
        with pytest.raises(HTTPException) as error:
            system.access.issue(
                user, ["gpu:manage"], system.access.api_resource, deployment_id="workload"
            )
        assert error.value.status_code == 403
    checks = system.access.deployment_check_credentials(lifetime=60)
    assert (
        "gpu:manage"
        not in system.access.authenticate(checks["api"]["token"], system.access.api_resource).scopes
    )
    for identity in ("host-local-deployment-check", "unregistered-user"):
        with pytest.raises(HTTPException) as error:
            system.access.issue(identity, ["gpu:manage"], system.access.api_resource)
        assert error.value.status_code == 403
    with pytest.raises(HTTPException) as error:
        system.access.browser(None)
    assert error.value.status_code == 401
    system.settings.gpu_all_authenticated_operators = False
    for token in credentials:
        with pytest.raises(HTTPException) as error:
            system.access.authenticate(token, system.access.api_resource)
        assert error.value.status_code == 403


def test_every_authenticated_account_can_use_gpu_switches_when_enabled(system):
    system.settings.gpu_all_authenticated_operators = True
    system.runtime.gpu_control = SimpleNamespace(
        snapshot=lambda: {"revision": 1, "applied_revision": 1, "observed_at": 1, "gpus": []},
        set_enabled=lambda *args: {"revision": 2, "applied_revision": 2},
    )
    client = TestClient(system.app)
    for name in ("alice", "bob"):
        user = system.access.identity("https://issuer.example", name, name)
        token, _ = system.access.issue(
            user, ["services:read", "gpu:manage"], system.access.api_resource
        )
        headers = {"Authorization": "Bearer " + token}
        response = client.get("/v1/status/gpus", headers=headers)
        assert response.status_code == 200 and response.json()["can_manage"]
        assert (
            client.patch(
                "/v1/status/gpus/GPU-test", headers=headers, json={"enabled": False, "revision": 1}
            ).status_code
            == 200
        )
    assert (
        client.patch("/v1/status/gpus/GPU-test", json={"enabled": False, "revision": 1}).status_code
        == 401
    )


def test_initial_registry_excludes_reviewed_retrieval_models_without_guessing_inference_hub(system):
    import yaml

    raw = yaml.safe_load(Path("deploy/configs/inference-gateways.yaml").read_text())
    gateways = {gateway.id: gateway for gateway in map(Gateway.model_validate, raw["gateways"])}
    assert gateways["nvidia-build"].model_capabilities["nvidia/nvclip"]["chat"] is False
    assert (
        gateways["nvidia-build"].model_capabilities["nvidia/nemoguard-jailbreak-detect"][
            "agent_llm"
        ]
        is False
    )
    assert not gateways["nvidia-inference"].model_capabilities


def test_an_expired_personal_token_is_listed_for_thirty_days(system):
    """The listing applies the 30-day cutoff itself, whether or not pruning ran."""
    import time

    from geonemo.core.access.security import PERSONAL_PRUNE_AFTER_SECONDS

    with TestClient(system.app) as client:
        client.cookies.set(COOKIE, system.access.session("alice"))
        created = client.post(
            "/v1/auth/tokens",
            json={"name": "CLI", "audience": "api", "scopes": ["services:read"]},
            headers={"Origin": system.settings.public_console_endpoint},
        )
        assert created.status_code == 201, created.text
        token_id = created.json()["id"]

        def listed():
            return [item["id"] for item in client.get("/v1/auth/tokens").json()["items"]]

        row = system.store.get("credential", token_id)
        row["expires_at"] = time.time() - PERSONAL_PRUNE_AFTER_SECONDS + 60
        system.store.put("credential", token_id, row)
        assert listed() == [token_id]
        row["expires_at"] = time.time() - PERSONAL_PRUNE_AFTER_SECONDS - 60
        system.store.put("credential", token_id, row)
        assert listed() == []
        assert system.store.get("credential", token_id) is not None
