# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit API forwards other services' paths to their processes (phase 7, #94).

When the agent service and monitoring run as their own API processes, the toolkit's API
stays the one address clients use: the console, the MCP server, workers and agent
workloads. A request for a path another service serves (``routing.service_for``) goes to
that service's endpoint as it came, and its response streams back unchanged, so event
streams stay open. The target authenticates the request itself. A service with no endpoint
is not forwarded, so a process that serves every route ("all") is unchanged.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from .routing import service_for

# How long a forwarded request may wait for the target's response headers. It matches the
# production ingress's read timeout, so no request that works through the ingress needs
# longer; once headers arrive, the body has no deadline, so event streams stay open.
RESPONSE_HEADERS_TIMEOUT = 3600.0

# Connection-scoped headers that a proxy must not pass on (RFC 9110, section 7.6.1).
_HOP_BY_HOP = frozenset(
    {
        b"connection",
        b"keep-alive",
        b"proxy-authenticate",
        b"proxy-authorization",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
    }
)


class ServiceForwarding:
    """ASGI middleware that forwards the paths of services with an endpoint."""

    def __init__(
        self,
        app: Any,
        *,
        endpoints: Mapping[str, str],
        transport: httpx.AsyncBaseTransport | None = None,
        response_headers_timeout: float = RESPONSE_HEADERS_TIMEOUT,
    ) -> None:
        self.app = app
        self.endpoints = {name: url.rstrip("/") for name, url in endpoints.items()}
        self._transport = transport
        self.response_headers_timeout = response_headers_timeout
        self._client: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                # Event streams and long agent calls stay open; connecting must not hang.
                timeout=httpx.Timeout(connect=5.0, read=None, write=60.0, pool=10.0),
                # Like a reverse proxy, no cap on open connections: each open event stream
                # holds one, and httpx's default of 100 would queue further requests.
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
                follow_redirects=False,
            )
        return self._client

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        service = service_for(scope["path"])
        base = self.endpoints.get(service)
        if base is None:
            await self.app(scope, receive, send)
            return
        await self._forward(service, base, scope, receive, send)

    async def _forward(self, service: str, base: str, scope, receive, send) -> None:
        target = base + scope.get("raw_path", scope["path"].encode()).decode("latin-1")
        if scope.get("query_string"):
            target += "?" + scope["query_string"].decode("latin-1")
        headers = [
            (name, value)
            for name, value in scope["headers"]
            if name.lower() not in _HOP_BY_HOP and name.lower() != b"host"
        ]

        async def body() -> AsyncIterator[bytes]:
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if chunk:
                    yield chunk
                if not message.get("more_body", False):
                    return

        request = self._http().build_request(
            scope["method"], target, headers=headers, content=body()
        )
        try:
            response = await asyncio.wait_for(
                self._http().send(request, stream=True), self.response_headers_timeout
            )
        except TimeoutError:
            await _unavailable(service, send, status=504, reason="did not answer in time")
            return
        except httpx.HTTPError:
            await _unavailable(service, send)
            return
        try:
            await send(
                {
                    "type": "http.response.start",
                    "status": response.status_code,
                    "headers": [
                        (name, value)
                        for name, value in response.headers.raw
                        if name.lower() not in _HOP_BY_HOP
                    ],
                }
            )
            async for chunk in response.aiter_raw():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            await response.aclose()


async def _unavailable(
    service: str, send, *, status: int = 502, reason: str = "is unavailable"
) -> None:
    body = json.dumps({"detail": f"the {service} API {reason}"}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"cache-control", b"no-store"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


__all__ = ["ServiceForwarding"]
