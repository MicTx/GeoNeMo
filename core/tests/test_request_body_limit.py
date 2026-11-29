# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any

from starlette.responses import JSONResponse

from geonemo.core.api.body_limit import RequestBodyLimitMiddleware


def _run_request(
    *,
    chunks: Iterable[bytes],
    headers: list[tuple[bytes, bytes]] | None = None,
    max_bytes: int = 1_024,
) -> tuple[list[dict[str, Any]], list[int]]:
    pending = list(chunks)
    sent: list[dict[str, Any]] = []
    observed: list[int] = []

    async def inner(scope, receive, send) -> None:
        while True:
            message = await receive()
            observed.append(len(message.get("body", b"")))
            if not message.get("more_body", False):
                break
        await JSONResponse({"ok": True})(scope, receive, send)

    middleware = RequestBodyLimitMiddleware(inner, max_bytes=max_bytes)

    async def invoke() -> None:
        index = 0

        async def receive() -> dict[str, Any]:
            nonlocal index
            body = pending[index]
            index += 1
            return {
                "type": "http.request",
                "body": body,
                "more_body": index < len(pending),
            }

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        await middleware(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/catalog/ingest",
                "raw_path": b"/v1/catalog/ingest",
                "query_string": b"",
                "headers": headers or [],
                "client": ("127.0.0.1", 1),
                "server": ("testserver", 80),
                "state": {"correlation_id": "request-limit-test"},
            },
            receive,
            send,
        )

    asyncio.run(invoke())
    return sent, observed


def _response(sent: list[dict[str, Any]]) -> tuple[int, dict[bytes, bytes]]:
    start = next(message for message in sent if message["type"] == "http.response.start")
    return start["status"], dict(start["headers"])


def test_declared_oversized_body_is_rejected_without_reading_it() -> None:
    sent, observed = _run_request(
        chunks=[b"not-read"],
        headers=[(b"content-length", b"1025")],
    )

    status, headers = _response(sent)
    assert status == 413
    assert headers[b"x-correlation-id"] == b"request-limit-test"
    assert observed == []


def test_streamed_body_is_stopped_as_soon_as_aggregate_crosses_limit() -> None:
    sent, observed = _run_request(chunks=[b"a" * 600, b"b" * 600, b"c" * 600])

    status, headers = _response(sent)
    assert status == 413
    assert headers[b"x-correlation-id"] == b"request-limit-test"
    assert observed == [600]


def test_conflicting_content_lengths_are_rejected() -> None:
    sent, observed = _run_request(
        chunks=[b"not-read"],
        headers=[(b"content-length", b"12"), (b"content-length", b"13")],
    )

    status, _ = _response(sent)
    assert status == 400
    assert observed == []
