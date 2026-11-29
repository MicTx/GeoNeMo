# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audience-bound HTTP MCP validation and per-request Services delegation."""

import os

import httpx

from geonemo.client.credentials import load_credentials
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken


class ServicesTokenVerifier:
    async def verify_token(self, token):
        endpoint = os.environ.get("GEONEMO_SERVICES_API_ENDPOINT", "http://127.0.0.1:8000")
        key = os.environ.get("GEONEMO_MCP_DELEGATION_KEY", "")
        if not key:
            return None
        try:
            async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
                response = await client.post(
                    endpoint.rstrip("/") + "/v1/auth/mcp-delegate",
                    headers={"Authorization": "Bearer " + token, "X-GeoNemo-MCP-Delegation": key},
                )
            if response.status_code != 200:
                return None
            row = response.json()
            return AccessToken(
                token=token,
                client_id="external-mcp",
                subject=row["subject"],
                scopes=row["scopes"],
                resource=row["resource"],
                expires_at=row["expires_at"],
                claims={"services_token": row["token"]},
            )
        except (httpx.HTTPError, ValueError, KeyError):
            return None


def services_token(endpoint):
    context = get_access_token()
    if context is not None:
        return (context.claims or {}).get("services_token")
    if os.environ.get("GEONEMO_MCP_HTTP") == "1":
        raise ValueError("HTTP MCP request has no authenticated caller")
    return os.environ.get("GEONEMO_SERVICES_TOKEN") or load_credentials(endpoint).get(
        "access_token"
    )


def authenticated_mcp_transport(endpoint, token):
    """Build a client transport with authorization outside URL/configuration data."""
    from contextlib import asynccontextmanager

    import httpx2

    from mcp.client.streamable_http import streamable_http_client

    from .timeouts import canary_read_timeout_seconds

    @asynccontextmanager
    async def transport():
        # Supplying our own authenticated client replaces the SDK defaults.
        # Retain its bounded connection budget and the existing report read budget.
        async with httpx2.AsyncClient(
            headers={"Authorization": "Bearer " + token},
            timeout=httpx2.Timeout(30, read=canary_read_timeout_seconds()),
        ) as client:
            async with streamable_http_client(endpoint, http_client=client) as streams:
                yield streams

    return transport()
