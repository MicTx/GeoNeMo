# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real-container contract test; all backends are isolated offline fixtures."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import runpy
import socket
import ssl
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import uvicorn
import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from fastapi import HTTPException
from mcp import Client
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings

from deploy_parts import needs
from geonemo.core.access.security import SCOPES, Principal
from geonemo.core.access.store import MemoryAccessStore
from geonemo.knowledge.embedding_models import EmbeddingProfile
from geonemo.knowledge.embedding_service import EmbeddingService
from geonemo.knowledge.inference_gateways import Gateway, InferenceGateways
from geonemo.mcp.auth import authenticated_mcp_transport
from geonemo.mcp.scope import ToolScope
from geonemo.mcp.server import TOOL_NAMES, create_server
from mcp_fixtures import _CatalogArea, _Client
from mcp_fixtures import catalog as catalog  # Reuse the reviewed synthetic skill fixture.

ROOT = Path(__file__).resolve().parents[2]
IMAGE = yaml.safe_load((ROOT / "deploy/gateway-poc.yml").read_text())["services"][
    "local-gateway"
]["image"]
API_TOKEN = "offline-services-api-token"
NVIDIA_KEY = "offline-nvidia-key"
MCP_TOKEN = "offline-mcp-token"
RESOURCE = "http://localhost:8300/mcp"


def docker(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True, stderr=subprocess.STDOUT).strip()


def certificate(directory: Path) -> tuple[Path, Path]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "nvidia.test")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("nvidia.test")]), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = directory / "cert.pem", directory / "tls-key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    key_path.chmod(0o600)
    return cert_path, key_path


def _vessel_fixture():
    """The vessel tools' answers, from the maritime pack's types and its tests' fixtures.

    Built when the container test runs, so this module imports without the pack.
    """
    from geonemo.packs.maritime.client.vessel_detection import (
        VesselCandidate,
        VesselRunPhase,
        VesselRunStatus,
        VesselSensor,
    )
    from test_mcp_server_with_vessel_tools import _result, _run, _VesselArea, _visual_report

    class VesselFixture(_VesselArea):
        def start_sentinel2(self, source, *, idempotency_key):
            return _run(VesselSensor.SENTINEL_2).model_copy(update={"source": source})

        def get_status(self, run_id):
            run = _run(VesselSensor.SENTINEL_2)
            return run.model_copy(
                update={
                    "status": VesselRunStatus.SUCCEEDED,
                    "phase": VesselRunPhase.COMPLETE,
                    "completed_at": run.created_at,
                    "result_available": True,
                    "source": run.source.model_copy(update={"collection": "allowed"}),
                }
            )

        def get_result(self, run_id, *, limit=200, cursor=None):
            result = _result()
            return result.model_copy(
                update={
                    "sensor": VesselSensor.SENTINEL_2,
                    "source": result.source.model_copy(
                        update={
                            "collection": "allowed",
                            "product_type": "S2MSI2A",
                            "canonical_product_name": "S2_TEST.SAFE",
                        }
                    ),
                    "detections": (
                        VesselCandidate(
                            id="candidate-2" if cursor else "candidate-1",
                            geometry={"type": "Point", "coordinates": [10, 20]},
                            confidence=0.8,
                            score_type="fixture",
                        ),
                    ),
                    "total": 2,
                    "next_cursor": None if cursor else "second-page",
                }
            )

        def render_report(self, run_id):
            report = _visual_report()
            return report.model_copy(
                update={
                    "resources": (
                        report.resources[0].model_copy(
                            update={
                                "sha256": hashlib.sha256(b"png").hexdigest(),
                            }
                        ),
                    )
                }
            )

    return VesselFixture()


class CatalogFixture(_CatalogArea):
    def search_page(self, request):
        page = super().search_page(request)
        return page.model_copy(
            update={
                "items": (
                    page.items[0].model_copy(
                        update={
                            "id": "record-2" if request.cursor else "record-1",
                        }
                    ),
                ),
                "next_cursor": None if request.cursor else "second-page",
            }
        )


@contextmanager
def fixtures(host: str, catalog):
    requests = []
    tokens = []
    headers = []
    response = {"status": 200, "body": {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, dict(self.headers), body))
            authorized = self.headers.get("Authorization") in {
                "Bearer " + NVIDIA_KEY,
                "Bearer offline-other-owner-key",
            }
            payload = json.dumps(
                response["body"] if authorized else {"error": "invalid credential"}
            ).encode()
            self.send_response(response["status"] if authorized else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "17")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    class Verifier:
        async def verify_token(self, token):
            tokens.append(token)
            if token == MCP_TOKEN:
                return AccessToken(
                    token=token,
                    client_id="offline",
                    subject="fixture",
                    scopes=["services:read"],
                    resource=RESOURCE,
                    claims={"services_token": "offline-delegated-token"},
                )
            return None

    scope = ToolScope(
        services_endpoint="http://offline.invalid",
        allowed_collections={"allowed"},
        allowed_tools=TOOL_NAMES - {"vessel_detection_cancel"},
    )
    server = create_server(
        catalog=catalog,
        scope=scope,
        token_verifier=Verifier(),
        auth=AuthSettings(
            issuer_url="http://localhost:8100",
            resource_server_url=RESOURCE,
            validate_token_resource=True,
            required_scopes=["services:read"],
        ),
        client_factory=lambda: _Client(_vessel_fixture(), CatalogFixture()),
        thread_client_calls=False,
    )
    app = server.streamable_http_app(host="0.0.0.0", stateless_http=False, json_response=False)

    async def recorded_app(scope, receive, send):
        if scope["type"] == "http":
            headers.append(dict(scope["headers"]))
        await app(scope, receive, send)

    with socket.socket() as sock:
        sock.bind((host, 0))
        sock.listen()
        mcp_port = sock.getsockname()[1]
        runner = uvicorn.Server(uvicorn.Config(recorded_app, log_level="error"))
        thread = threading.Thread(target=runner.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            for _ in range(100):
                if runner.started:
                    break
                time.sleep(0.05)
            assert runner.started
            local_handler = runpy.run_path(
                str(ROOT / "knowledge/scripts/synthetic-embedding-fixture.py")
            )["Handler"]
            with (
                ThreadingHTTPServer((host, 0), Handler) as nvidia,
                ThreadingHTTPServer((host, 0), local_handler) as local,
            ):
                local_thread = threading.Thread(target=local.serve_forever)
                local_thread.start()
                try:
                    yield nvidia, local, mcp_port, requests, response, tokens, headers
                finally:
                    local.shutdown()
                    local_thread.join(timeout=5)
        finally:
            runner.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def test_gateway_deployment_contract():
    """Keep the optional deployment small; this check also runs without Docker."""
    overlay = yaml.safe_load((ROOT / "deploy/gateway-poc.yml").read_text())
    gateway = overlay["services"]["local-gateway"]
    assert IMAGE.endswith(
        "@sha256:" + "9d3e6044ddcdc0878b1787f77bd401252b95e22684203fb5e874c4c42d2ed90c"
    )
    assert gateway["ports"] == ["127.0.0.1:${GEONEMO_GATEWAY_PORT:-8300}:4000"]
    assert gateway["read_only"] and all(v["read_only"] for v in gateway["volumes"])
    assert gateway["networks"] == ["backend"]
    assert all("KEY" not in key for key in gateway["environment"])
    assert not any("secret" in volume["target"] for volume in gateway["volumes"])
    for service in overlay["services"].values():
        assert "GEONEMO_EMBEDDING_API_KEY" not in service.get("environment", {})
    config = yaml.safe_load((ROOT / "deploy/configs/gateway-poc.yaml").read_text())
    assert config["config"]["adminAddr"] == config["config"]["statsAddr"] == "off"
    assert all(
        route["policies"]["retry"] == {"attempts": 1, "codes": []} for route in config["routes"]
    )
    routes = {route["name"]: route for route in config["routes"]}
    assert routes["services-mcp"]["policies"]["timeout"]["responseIdleTimeout"] == "3600s"
    assert "apiKey" not in routes["nemotron-embeddings"]["policies"]
    assert "backendAuth" not in json.dumps(routes["nemotron-embeddings"])


@pytest.mark.skipif(
    os.environ.get("GEONEMO_GATEWAY_DOCKER_TEST") != "1",
    reason="explicit opt-in required for isolated Docker fixture integration",
)
# The gateway's embeddings use a private connection (agent service) and the Nemotron
# adapter; its MCP server answers the maritime pack's vessel tools.
@needs("reference/orchestration/agent-service", "packs/nemotron", "packs/maritime")
def test_actual_gateway_container(tmp_path, catalog):
    network = "geonemo-gateway-test-" + uuid.uuid4().hex
    container = network
    # Linux bridge networking lets fixture servers bind only to this network's
    # host address. All configured backends are fixtures; no live API is called.
    docker("network", "create", network)
    try:
        host = json.loads(docker("network", "inspect", network))[0]["IPAM"]["Config"][0]["Gateway"]
        with fixtures(host, catalog) as (
            nvidia,
            local,
            mcp_port,
            requests,
            response,
            tokens,
            headers,
        ):
            cert, tls_key = certificate(tmp_path)
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.load_cert_chain(cert, tls_key)
            nvidia.socket = tls.wrap_socket(nvidia.socket, server_side=True)
            thread = threading.Thread(target=nvidia.serve_forever)
            thread.start()
            try:
                config = yaml.safe_load((ROOT / "deploy/configs/gateway-poc.yaml").read_text())
                routes = {route["name"]: route for route in config["routes"]}
                routes["services-mcp"]["backends"][0]["host"] = f"{host}:{mcp_port}"
                routes["nemotron-embeddings"]["backends"][0]["policies"]["backendTLS"]["root"] = (
                    "/cert.pem"
                )
                routes["local-embedding-fixture"]["backends"][0]["host"] = (
                    f"{host}:{local.server_port}"
                )
                config_path = tmp_path / "gateway.yaml"
                config_path.write_text(yaml.safe_dump(config))
                env = {
                    "GEONEMO_GATEWAY_NVIDIA_HOST": f"{host}:{nvidia.server_port}",
                    "GEONEMO_GATEWAY_NVIDIA_AUTHORITY": "nvidia.test",
                }
                args = [
                    "run",
                    "--detach",
                    "--name",
                    container,
                    "--network",
                    network,
                    "--publish",
                    "127.0.0.1::4000",
                    "--read-only",
                    "--cap-drop",
                    "ALL",
                    "--security-opt",
                    "no-new-privileges:true",
                    "--user",
                    f"65532:{os.getgid()}",
                ]
                for key, value in env.items():
                    args.extend(["--env", f"{key}={value}"])
                for source, target in (
                    (config_path, "/config.yaml"),
                    (cert, "/cert.pem"),
                ):
                    args.extend(["--volume", f"{source}:{target}:ro"])
                docker(*args, IMAGE, "-f", "/config.yaml")
                assert json.loads(docker("inspect", container))[0]["State"]["Running"], docker(
                    "logs", container
                )
                port = docker("port", container, "4000/tcp").rsplit(":", 1)[1]
                endpoint = f"http://127.0.0.1:{port}"
                for _ in range(100):
                    try:
                        if httpx.get(endpoint, timeout=1).status_code == 404:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.1)
                else:
                    pytest.fail("gateway failed to start: " + docker("logs", container))
                try:
                    check_embeddings(endpoint, requests, response)
                    check_local_embeddings(endpoint)
                except Exception:
                    print(docker("logs", container))  # Fixture credentials only.
                    raise
                asyncio.run(check_mcp(endpoint, f"http://{host}:{mcp_port}", tokens, headers))
                response.update(status=200, body={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})
                with services_embedding_fixture(endpoint) as (api_endpoint, connection_id):
                    completed = subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "deploy/development/smoke-gateway.py"),
                            "--endpoint",
                            endpoint,
                            "--api-endpoint",
                            api_endpoint,
                            "--profile-id",
                            "fixture",
                            "--connection-id",
                            connection_id,
                            "--collection",
                            "allowed",
                            "--record-id",
                            "record-1",
                            "--output-dir",
                            str(tmp_path / "smoke"),
                        ],
                        env={
                            **os.environ,
                            "GEONEMO_MCP_TOKEN": MCP_TOKEN,
                            "GEONEMO_API_TOKEN": API_TOKEN,
                            "PYTHONPATH": ":".join(
                                [
                                    os.environ.get("PYTHONPATH", ""),
                                    *(
                                        str(ROOT / p)
                                        for p in ("contracts/client/src", "core/mcp/src")
                                    ),
                                ]
                            ),
                        },
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                assert completed.returncode == 0, completed.stderr
                summary = json.loads(completed.stdout)
                assert summary["candidates"] == summary["result_pages"] == 2
                assert summary["report_resources"] == 1
                assert summary["embedding"]["dimension"] == 2
                logs = docker("logs", container)
                for secret in (API_TOKEN, NVIDIA_KEY, MCP_TOKEN, "wrong-provider-key"):
                    assert secret not in logs and secret not in config_path.read_text()
                    assert secret not in completed.stdout + completed.stderr
                    assert all(
                        secret not in p.read_text(errors="replace")
                        for p in (tmp_path / "smoke").iterdir()
                    )
            finally:
                nvidia.shutdown()
                thread.join(timeout=5)
    finally:
        subprocess.run(["docker", "rm", "--force", container], capture_output=True, check=False)
        docker("network", "rm", network)


def bound_embedding_fixture(endpoint):
    from geonemo.reference.orchestration.agent_service.connections import InferenceService

    class Secrets:
        def __init__(self):
            self.values = {}

        def put(self, name, value):
            self.values[name] = value
            return name

        def get(self, reference):
            return self.values[reference]

    access = type("Access", (), {"store": MemoryAccessStore()})()
    inference = InferenceService.attach(
        InferenceGateways(
            access, [Gateway(id="fixture-gateway", name="Offline", base_url=endpoint + "/v1")]
        ),
        Secrets(),
    )
    principal = Principal("fixture-user", frozenset(SCOPES))
    connection = inference.create(principal, "fixture-gateway", "Private user key", NVIDIA_KEY)
    profile = EmbeddingProfile(
        id="fixture",
        name="Synthetic offline fixture",
        model_id="nvidia/llama-nemotron-embed-vl-1b-v2",
        model_identity="offline-fixture",
        model_revision="v1",
        preprocessing_revision="v1",
        dimension=2,
        input_types=["text", "image"],
        adapter="nemotron-vl",
        gateway_id="fixture-gateway",
    )
    service = EmbeddingService(inference, [profile])
    embedder = service.resolve(
        principal, {"profile_id": "fixture", "connection_id": connection["id"]}
    )
    return service, principal, connection, embedder


@contextmanager
def services_embedding_fixture(endpoint):
    """A bounded Services API fixture using the actual private embedding client."""
    service, principal, connection, embedder = bound_embedding_fixture(endpoint)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if (
                self.path != "/v1/catalog/embeddings"
                or self.headers.get("Authorization") != "Bearer " + API_TOKEN
            ):
                self.send_error(401)
                return
            assert body["collection"] == "allowed"
            assert body["sources"][0]["record_id"] == "record-1"
            assert body["embedding"]["connection_id"] == connection["id"]
            vectors = embedder.embed_text(["Sentinel-2 imagery over a coastal shipping lane"])
            payload = json.dumps(
                {
                    "profile_id": "fixture",
                    "embedding_space_id": embedder.space_id,
                    "dimension": len(vectors[0]),
                    "items": [
                        {
                            "embedding_id": "fixture-record-1",
                            "record_id": "record-1",
                            "source_sha256": hashlib.sha256(b"fixture").hexdigest(),
                            "indexed": True,
                            "reused": False,
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", connection["id"]
        finally:
            server.shutdown()
            thread.join(timeout=5)
            service.close()


def check_embeddings(endpoint, requests, response):
    body = (
        b'{"model":"nvidia/llama-nemotron-embed-vl-1b-v2", '
        b'"input":["data:image/png;base64,cG5n"], "input_type":"passage", '
        b'"truncate":"END", "encoding_format":"float"}'
    )
    with httpx.Client(base_url=endpoint) as client:
        for key in (None, "wrong-provider-key"):
            before = len(requests)
            result = client.post(
                "/v1/embeddings",
                content=body,
                headers={"Authorization": "Bearer " + key} if key else {},
            )
            assert result.status_code == 401
            assert len(requests) == before + 1
            assert requests[-1][1].get("authorization") == ("Bearer " + key if key else None)
        auth = {"Authorization": "Bearer " + NVIDIA_KEY, "Content-Type": "application/json"}
        result = client.post("/v1/embeddings", content=body, headers=auth)
        assert result.status_code == 200 and result.json() == response["body"]
        assert requests[-1][0] == "/v1/embeddings" and requests[-1][2] == body
        assert requests[-1][1]["authorization"] == "Bearer " + NVIDIA_KEY
        assert requests[-1][1]["host"] == "nvidia.test"
        service, principal, connection, embedder = bound_embedding_fixture(endpoint)
        try:
            assert embedder.embed_text(["fire scar"], is_query=True) == [[0.1, 0.2]]
            assert json.loads(requests[-1][2])["input_type"] == "query"
            assert embedder.embed_images(["data:image/png;base64,cG5n"]) == [[0.1, 0.2]]
            for vectors in ([0.1], [float("inf"), 0.2]):
                response["body"] = {"data": [{"index": 0, "embedding": vectors}]}
                with pytest.raises(HTTPException) as invalid:
                    embedder.embed_text(["fire scar"])
                assert invalid.value.status_code == 502
            response["body"] = {"error": "offline upstream failure"}
            for status in (401, 429, 503):
                response["status"] = status
                before = len(requests)
                result = client.post("/v1/embeddings", content=body, headers=auth)
                assert result.status_code == status and result.json() == response["body"]
                assert result.headers["Retry-After"] == "17"
                assert len(requests) == before + 1
                with pytest.raises(HTTPException) as error:
                    embedder.embed_text(["fire scar"])
                assert error.value.status_code == (status if status != 503 else 502)
                assert NVIDIA_KEY not in str(error.value)
            response.update(status=200, body={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})
            other = Principal("other-user", frozenset(SCOPES))
            other_connection = service.inference.create(
                other, "fixture-gateway", "Other private key", "offline-other-owner-key"
            )
            other_embedder = service.resolve(
                other, {"profile_id": "fixture", "connection_id": other_connection["id"]}
            )
            assert other_embedder.embed_text(["other user"]) == [[0.1, 0.2]]
            assert requests[-1][1]["authorization"] == "Bearer offline-other-owner-key"
            assert embedder.embed_text(["original user"]) == [[0.1, 0.2]]
            assert requests[-1][1]["authorization"] == "Bearer " + NVIDIA_KEY
            before = len(requests)
            service.inference.rotate(principal, connection["id"], "replacement-user-key")
            with pytest.raises(HTTPException) as rotated:
                embedder.embed_text(["rotated binding"])
            assert rotated.value.status_code == 409 and len(requests) == before
        finally:
            embedder.close()
            service.close()


def check_local_embeddings(endpoint):
    """Exercise actual gateway prefix rewriting with an explicit unauthenticated fixture."""
    from geonemo.reference.orchestration.agent_service.connections import InferenceService

    gateway = Gateway(
        id="local",
        name="Synthetic local",
        base_url=endpoint + "/local-embeddings/v1",
        authentication="none",
        models_path=None,
    )
    access = type("Access", (), {"store": MemoryAccessStore()})()
    inference = InferenceService.attach(InferenceGateways(access, [gateway]), None)
    profile = EmbeddingProfile(
        id="local",
        name="Synthetic fixture",
        model_id="geonemo/synthetic-embedding-fixture",
        model_identity="synthetic-fixture",
        model_revision="v1",
        preprocessing_revision="v1",
        dimension=8,
        input_types=["text", "image"],
        adapter="nemotron-vl",
        gateway_id="local",
    )
    service = EmbeddingService(inference, [profile])
    embedder = service.resolve(
        Principal("fixture-user", frozenset(SCOPES)), {"profile_id": "local"}
    )
    try:
        text = embedder.embed_text(["synthetic Sentinel-2 metadata"])
        image = embedder.embed_images(["data:image/png;base64,cG5n"])
        assert len(text[0]) == len(image[0]) == 8
        assert text != image
        assert text == embedder.embed_text(["synthetic Sentinel-2 metadata"])
    finally:
        service.close()


async def check_mcp(endpoint, direct, tokens, headers):
    with httpx.Client() as http:
        for path in ("/ui", "/admin", "/v1/models", "/health/ready", "/mcp-other"):
            assert http.get(endpoint + path).status_code == 404
        path = "/.well-known/oauth-protected-resource/mcp"
        proxied = http.get(endpoint + path)
        assert proxied.status_code == 200 and proxied.json() == http.get(direct + path).json()
        assert proxied.json()["resource"] == RESOURCE
        assert proxied.json()["authorization_servers"] == ["http://localhost:8100"]
        assert http.post(endpoint + "/mcp").status_code == 401
        # The current SDK uses the modern stateless protocol. Exercise legacy
        # stateful MCP explicitly so session and SSE forwarding are also covered.
        legacy_headers = {
            "Authorization": "Bearer " + MCP_TOKEN,
            "Accept": "application/json, text/event-stream",
        }
        initialized = http.post(
            endpoint + "/mcp",
            headers=legacy_headers,
            json={
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "fixture", "version": "1"},
                },
            },
        )
        assert initialized.status_code == 200
        assert initialized.headers["Content-Type"].startswith("text/event-stream")
        legacy_headers["Mcp-Session-Id"] = initialized.headers["Mcp-Session-Id"]
        legacy_headers["MCP-Protocol-Version"] = "2025-03-26"
        assert (
            http.post(
                endpoint + "/mcp",
                headers=legacy_headers,
                json={
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                },
            ).status_code
            == 202
        )
        assert (
            http.post(
                endpoint + "/mcp",
                headers=legacy_headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/list",
                },
            ).status_code
            == 200
        )
        assert http.delete(endpoint + "/mcp", headers=legacy_headers).status_code == 200

    def transport(url):
        return authenticated_mcp_transport(url + "/mcp", MCP_TOKEN)

    async with Client(transport(direct)) as original, Client(transport(endpoint)) as proxy:
        assert (await original.list_tools()).model_dump() == (await proxy.list_tools()).model_dump()
        for name, arguments in (
            ("catalog_list_collections", {}),
            ("catalog_search", {"collection": "allowed", "limit": 1}),
            ("catalog_search", {"collection": "allowed", "limit": 1, "cursor": "second-page"}),
            ("vessel_detection_get_result", {"run_id": "run-1", "limit": 1}),
            (
                "vessel_detection_get_result",
                {"run_id": "run-1", "limit": 1, "cursor": "second-page"},
            ),
        ):
            assert (await original.call_tool(name, arguments)).model_dump() == (
                await proxy.call_tool(name, arguments)
            ).model_dump()
        skill = "skill://geonemo-sentinel-2-vessel-detection/SKILL.md"
        assert (await original.read_resource(skill)).model_dump() == (
            await proxy.read_resource(skill)
        ).model_dump()
        for name, arguments in (
            ("catalog_get_record", {"collection": "denied", "record_id": "record-1"}),
            ("vessel_detection_cancel", {"run_id": "run-1"}),
        ):
            assert (await proxy.call_tool(name, arguments)).is_error
    assert tokens and set(tokens) == {MCP_TOKEN}
    assert any(b"mcp-session-id" in row for row in headers)
    assert all(
        row.get(b"authorization") == ("Bearer " + MCP_TOKEN).encode()
        for row in headers
        if b"mcp-session-id" in row
    )
