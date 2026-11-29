# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import httpx
import pytest
from pydantic import BaseModel

from geonemo.client import (
    ClientError,
    ConflictError,
    HttpTransport,
    NotFoundError,
    ProtocolError,
    TimeoutError,
    UnavailableError,
    ValidationError,
)


class ResponseModel(BaseModel):
    value: int


def client_for(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_transport_preserves_deployment_path_and_adds_no_api_prefix():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"value": 7}, request=request)

    http_client = client_for(handler)
    transport = HttpTransport(
        "https://services.example.test/geonemo/",
        project_id="coastal-change",
        token="secret-token",
        client=http_client,
    )
    result = transport.request_json(
        "GET",
        "/v1/discovery",
        ResponseModel,
        operation="discovery",
    )

    assert result == ResponseModel(value=7)
    assert transport.base_url == "https://services.example.test/geonemo"
    assert seen[0].url.path == "/geonemo/v1/discovery"
    assert seen[0].headers["Authorization"] == "Bearer secret-token"
    assert seen[0].headers["X-GeoNemo-Project-ID"] == "coastal-change"
    assert transport.project_id == "coastal-change"
    transport.close()
    assert not http_client.is_closed


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "services.example.test",
        "ftp://services.example.test",
        "https://user:pass@services.example.test",
        "https://services.example.test?secret=value",
        "https://services.example.test#fragment",
    ],
)
def test_transport_rejects_unsafe_base_urls(base_url):
    with pytest.raises(ValueError, match="base_url"):
        HttpTransport(base_url)


@pytest.mark.parametrize("project_id", ["", " leading", "bad/project", "snowman-☃"])
def test_transport_rejects_unsafe_project_identifiers(project_id):
    with pytest.raises(ValueError, match="project_id"):
        HttpTransport("https://services.example.test", project_id=project_id)


@pytest.mark.parametrize("path", ["v1/status", "//other-host/v1/status", "/v1/x?q=1"])
def test_transport_rejects_non_route_paths(path):
    transport = HttpTransport(
        "https://services.example.test",
        client=client_for(lambda request: httpx.Response(200, request=request)),
    )
    with pytest.raises(ValueError, match="path"):
        transport.request("GET", path, operation="test")


@pytest.mark.parametrize(
    ("status", "error_type", "retryable"),
    [
        (400, ValidationError, False),
        (422, ValidationError, False),
        (404, NotFoundError, False),
        (409, ConflictError, False),
        (429, UnavailableError, True),
        (503, UnavailableError, True),
        (401, ClientError, False),
    ],
)
def test_transport_maps_statuses_without_exposing_secrets(status, error_type, retryable):
    secret = "never-include-response-body"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={"detail": secret, "authorization": request.headers.get("Authorization")},
            request=request,
        )

    transport = HttpTransport(
        "https://secret-host.example.test",
        token="never-include-token",
        client=client_for(handler),
    )
    with pytest.raises(error_type) as raised:
        transport.request(
            "POST",
            "/v1/gkb/artifacts",
            operation="artifact contribution",
            json={"markdown": "never-include-markdown"},
            headers={"Idempotency-Key": "never-include-key"},
        )

    assert raised.value.status_code == status
    assert raised.value.retryable is retryable
    rendered = str(raised.value)
    for hidden in (
        secret,
        "never-include-token",
        "never-include-markdown",
        "never-include-key",
        "secret-host.example.test",
    ):
        assert hidden not in rendered


@pytest.mark.parametrize(
    ("failure", "error_type"),
    [("timeout", TimeoutError), ("connect", UnavailableError)],
)
def test_transport_redacts_low_level_transport_errors(failure, error_type):
    def handler(request: httpx.Request) -> httpx.Response:
        if failure == "timeout":
            raise httpx.ReadTimeout("upstream leaked secret", request=request)
        raise httpx.ConnectError("upstream leaked secret", request=request)

    transport = HttpTransport(
        "https://services.example.test",
        client=client_for(handler),
    )
    with pytest.raises(error_type) as raised:
        transport.request("GET", "/v1/status", operation="status query")

    assert raised.value.retryable is True
    assert "upstream leaked secret" not in str(raised.value)


@pytest.mark.parametrize(
    "response",
    [
        lambda request: httpx.Response(200, text="not-json", request=request),
        lambda request: httpx.Response(200, json={"value": "wrong"}, request=request),
    ],
)
def test_transport_rejects_malformed_success_responses(response):
    transport = HttpTransport(
        "https://services.example.test",
        client=client_for(response),
    )
    with pytest.raises(ProtocolError, match="invalid"):
        transport.request_json(
            "GET",
            "/v1/discovery",
            ResponseModel,
            operation="discovery",
        )


def test_transport_can_return_none_for_an_explicit_optional_not_found():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "missing"}, request=request)

    transport = HttpTransport(
        "https://services.example.test",
        client=client_for(handler),
    )
    result = transport.request_json(
        "GET",
        "/v1/telemetry/errors/err_missing",
        ResponseModel,
        operation="error read",
        allow_not_found=True,
    )
    assert result is None


def test_transport_validates_timeout_and_header_values():
    with pytest.raises(ValueError, match="timeout"):
        HttpTransport("https://services.example.test", timeout=0)
    with pytest.raises(ValueError, match="token"):
        HttpTransport("https://services.example.test", token="bad\ntoken")
    with pytest.raises(ValueError, match="header"):
        HttpTransport(
            "https://services.example.test",
            headers={"X-Unsafe": "bad\rvalue"},
        )
