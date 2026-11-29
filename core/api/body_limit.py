# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ASGI request-body enforcement before framework body buffering."""

from __future__ import annotations

import re
import uuid

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class RequestBodyTooLarge(Exception):
    """Raised internally when a streamed request crosses the configured limit."""


class RequestBodyLimitMiddleware:
    """Reject declared and streamed HTTP bodies without first allocating them whole."""

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if scope.get("method") in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return

        content_lengths = [
            value.strip()
            for name, value in scope.get("headers", ())
            if name.lower() == b"content-length"
        ]
        if content_lengths:
            try:
                declared = {int(value) for value in content_lengths}
            except ValueError:
                await self._reject(scope, receive, send, 400, "invalid Content-Length")
                return
            if len(declared) != 1 or next(iter(declared)) < 0:
                await self._reject(scope, receive, send, 400, "invalid Content-Length")
                return
            if next(iter(declared)) > self.max_bytes:
                await self._reject(scope, receive, send, 413, "request body is too large")
                return

        received = 0

        async def bounded_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise RequestBodyTooLarge
            return message

        try:
            await self.app(scope, bounded_receive, send)
        except RequestBodyTooLarge:
            await self._reject(scope, receive, send, 413, "request body is too large")

    @staticmethod
    async def _reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        detail: str,
    ) -> None:
        headers: dict[str, str] = {}
        state = scope.get("state") or {}
        correlation_id = state.get("correlation_id")
        if not correlation_id:
            supplied = next(
                (
                    value.decode("latin-1")
                    for name, value in scope.get("headers", ())
                    if name.lower() == b"x-correlation-id"
                ),
                "",
            )
            correlation_id = (
                supplied
                if re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", supplied)
                else uuid.uuid4().hex
            )
        headers["X-Correlation-ID"] = str(correlation_id)
        response = JSONResponse(
            {"detail": detail},
            status_code=status_code,
            headers=headers,
        )
        await response(scope, receive, send)
