# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline shared credential storage, refresh and explicit-token behavior."""

import json
import stat
import time

import httpx
import pytest

from geonemo.client import GeoNeMoClient
from geonemo.client.credentials import credential_path, load_credentials, save_credentials


def test_private_store_refreshes_atomically_without_forwarding_to_other_origins(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    endpoint = "https://services.test"
    save_credentials(
        endpoint,
        {
            "access_token": "old",
            "refresh_token": "refresh",
            "client_id": "client",
            "token_endpoint": endpoint + "/token",
            "expires_at": 0,
        },
    )
    assert stat.S_IMODE(credential_path().stat().st_mode) == 0o600
    assert stat.S_IMODE(credential_path().parent.stat().st_mode) == 0o700
    captured = []
    original = httpx.Client

    def handler(request):
        captured.append(request)
        return httpx.Response(
            200, json={"access_token": "renewed", "refresh_token": "rotated", "expires_in": 3600}
        )

    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs)
    )
    assert load_credentials(endpoint)["access_token"] == "renewed"
    assert b"refresh_token=refresh" in captured[0].content
    assert load_credentials(endpoint)["refresh_token"] == "rotated"
    assert len(captured) == 1
    rows = json.loads(credential_path().read_text())
    rows[endpoint].update(token_endpoint="https://attacker.test/token", expires_at=0)
    credential_path().write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="expired"):
        load_credentials(endpoint)
    assert len(captured) == 1


def test_scripts_can_override_saved_login_and_logout_clears_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    endpoint = "https://services.test"
    save_credentials(endpoint, {"access_token": "saved", "expires_at": time.time() + 3600})
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"id": "fixture", "scopes": ["services:read"]})

    transport = httpx.Client(transport=httpx.MockTransport(handler))
    with GeoNeMoClient(endpoint, client=transport) as client:
        client.transport.request_json("GET", "/v1/auth/me", dict, operation="identity")
    assert requests[-1].headers["authorization"] == "Bearer saved"
    with GeoNeMoClient(endpoint, token="explicit", client=transport) as client:
        client.transport.request_json("GET", "/v1/auth/me", dict, operation="identity")
    assert requests[-1].headers["authorization"] == "Bearer explicit"
    save_credentials(endpoint, None)
    assert load_credentials(endpoint) == {}
    credential_path().chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        load_credentials(endpoint)


@pytest.mark.parametrize("issuer", ["https://services.test", "https://services.test/"])
def test_browser_discovery_accepts_the_services_root_issuer(issuer):
    from geonemo.client.cli import _authorization_metadata

    metadata = {
        "issuer": issuer,
        "registration_endpoint": "https://services.test/register",
        "authorization_endpoint": "https://services.test/authorize",
        "token_endpoint": "https://services.test/token",
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=metadata))
    ) as client:
        assert _authorization_metadata(client, "https://services.test") == metadata


@pytest.mark.parametrize(
    "field,value",
    [
        ("issuer", "https://attacker.test/"),
        ("issuer", "https://services.test/unrelated/"),
        ("issuer", "http://services.test/"),
        ("token_endpoint", "https://attacker.test/token"),
        ("registration_endpoint", "https://user:password@services.test/register"),
        ("authorization_endpoint", "http://services.test/authorize"),
    ],
)
def test_browser_discovery_rejects_an_unrelated_issuer_or_endpoint(field, value):
    from geonemo.client.cli import _authorization_metadata

    metadata = {
        "issuer": "https://services.test/",
        "registration_endpoint": "https://services.test/register",
        "authorization_endpoint": "https://services.test/authorize",
        "token_endpoint": "https://services.test/token",
        field: value,
    }
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=metadata))
        ) as client,
        pytest.raises(ValueError),
    ):
        _authorization_metadata(client, "https://services.test")
