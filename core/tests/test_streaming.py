# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import anyio

from geonemo.core.api.streaming import sse_response


def _collect(response) -> list[str]:
    async def collect() -> list[str]:
        return [item async for item in response.body_iterator]

    return anyio.run(collect)


def test_sse_response_streams_events() -> None:
    response = sse_response(
        lambda: iter(({"type": "progress", "current": 1}, {"type": "done"})),
        report=lambda exc: str(exc),
    )

    assert _collect(response) == [
        'data: {"type": "progress", "current": 1}\n\n',
        'data: {"type": "done"}\n\n',
    ]
    assert response.media_type == "text/event-stream"
    assert response.headers["cache-control"] == "no-cache, no-transform"


def test_sse_response_redacts_terminal_errors() -> None:
    def fail():
        raise RuntimeError("private detail")
        yield  # pragma: no cover

    response = sse_response(fail, report=lambda _exc: "safe public message")

    assert _collect(response) == [
        'data: {"type": "error", "error": "safe public message"}\n\n'
    ]
