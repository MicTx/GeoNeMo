# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure actual MCP HTTP traffic, including initialization and SSE response bytes."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

import httpx2
from mcp.client.streamable_http import streamable_http_client

from .state import AbortRun


class Stream(httpx2.AsyncByteStream):
    def __init__(self, response, budget, operation, started, gate):
        self.response, self.budget = response, budget
        self.operation, self.started = operation, started
        self.size, self.recorded = 0, False
        self.gate = gate

    async def __aiter__(self):
        try:
            async for chunk in self.response.stream:
                self.size += len(chunk)
                await asyncio.to_thread(self.budget.consume, len(chunk))
                if self.size > self.budget.limits.max_response_bytes:
                    raise AbortRun("mcp_response_byte_budget")
                yield chunk
        finally:
            self.record()

    def record(self):
        if not self.recorded:
            self.recorded = True
            self.budget.measured(self.operation, self.started, self.response.status_code, self.size)

    async def aclose(self):
        try:
            await self.response.aclose()
            self.record()
        finally:
            if self.gate is not None:
                gate, self.gate = self.gate, None
                await gate.__aexit__(None, None, None)


class Transport(httpx2.AsyncBaseTransport):
    def __init__(self, budget, *, inner=None):
        self.inner, self.budget = inner or httpx2.AsyncHTTPTransport(), budget

    async def handle_async_request(self, request):
        gate = self.budget.async_admission()
        await gate.__aenter__()
        started = time.monotonic()
        operation = request.method + " MCP"
        try:
            response = await self.inner.handle_async_request(request)
        except BaseException:
            try:
                self.budget.measured(operation, started, None, 0)
            finally:
                await gate.__aexit__(None, None, None)
            raise
        try:
            return httpx2.Response(
                response.status_code,
                headers=response.headers,
                extensions=response.extensions,
                stream=Stream(response, self.budget, operation, started, gate),
            )
        except BaseException:
            await response.aclose()
            await gate.__aexit__(None, None, None)
            raise

    async def aclose(self):
        await self.inner.aclose()


@asynccontextmanager
async def authenticated(endpoint, token, budget, timeout):
    headers = {"Authorization": "Bearer " + token} if token else {}
    async with httpx2.AsyncClient(
        headers=headers,
        transport=Transport(budget),
        timeout=httpx2.Timeout(timeout),
        follow_redirects=False,
    ) as http:
        async with streamable_http_client(endpoint, http_client=http) as streams:
            yield streams
