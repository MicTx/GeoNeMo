# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Search timing boundaries, context isolation, and safe response metadata."""

import asyncio

import anyio
import pytest

from geonemo.knowledge.embedding_retrieval.timing import (
    RequestTimings,
    RetrievalTimingMiddleware,
    measure,
)


def test_header_is_bounded_and_uses_only_measured_stages():
    recorder = RequestTimings({"ann": 0.012345, "metadata": 0.003, "private/path": 9})
    assert recorder.header(0.02) == b"api;dur=20.000, ann;dur=12.345, metadata;dur=3.000"
    with measure("ann"):
        pass  # In-process use without an HTTP request does not collect timings.


def test_concurrent_requests_and_worker_thread_stages_are_isolated(monkeypatch):
    import geonemo.knowledge.embedding_retrieval.timing as timing
    from geonemo.core import request_timing

    ticks = iter(range(100))
    monkeypatch.setattr(timing, "perf_counter", lambda: next(ticks) / 1000)
    monkeypatch.setattr(request_timing, "perf_counter", lambda: next(ticks) / 1000)

    async def exercise():
        gate = asyncio.Event()
        count = 0

        async def app(scope, receive, send):
            nonlocal count
            stage = "ann" if scope["query_string"] == b"ann" else "metadata"
            with measure("auth"):
                pass
            await anyio.to_thread.run_sync(lambda: record(stage))
            count += 1
            if count == 2:
                gate.set()
            await gate.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        def record(stage):
            with measure(stage):
                pass

        async def request(stage):
            messages = []

            async def send(message):
                messages.append(message)

            await RetrievalTimingMiddleware(app)(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/retrieval/search",
                    "query_string": stage.encode(),
                },
                None,
                send,
            )
            return dict(messages[0]["headers"])[b"server-timing"]

        return await asyncio.gather(request("ann"), request("metadata"))

    ann, metadata = asyncio.run(exercise())
    assert b"ann;dur=" in ann and b"metadata;dur=" not in ann
    assert b"metadata;dur=" in metadata and b"ann;dur=" not in metadata
    assert b"api;dur=" in ann and b"auth;dur=" in ann


def test_error_cleanup_and_response_start_boundary(monkeypatch):
    import geonemo.knowledge.embedding_retrieval.timing as timing
    from geonemo.core import request_timing

    now = 0.0
    monkeypatch.setattr(timing, "perf_counter", lambda: now)
    monkeypatch.setattr(request_timing, "perf_counter", lambda: now)

    async def exercise():
        async def app(scope, receive, send):
            nonlocal now
            with measure("ann"):
                now += 0.012
            if scope.get("fail"):
                raise RuntimeError("example")
            now += 0.003
            await send(
                {
                    "type": "http.response.start",
                    "status": 422,
                    "headers": [(b"server-timing", b"private;dur=1")],
                }
            )
            now += 5
            await send({"type": "http.response.body", "body": b"{}"})

        messages = []

        async def send(message):
            messages.append(message)

        scope = {"type": "http", "method": "POST", "path": "/v1/retrieval/search"}
        wrapped = RetrievalTimingMiddleware(app)
        with pytest.raises(RuntimeError):
            await wrapped({**scope, "fail": True}, None, send)
        assert request_timing._current.get() is None
        await wrapped(scope, None, send)
        assert request_timing._current.get() is None
        assert dict(messages[0]["headers"])[b"server-timing"] == (b"api;dur=15.000, ann;dur=12.000")
        messages.clear()
        await wrapped({**scope, "path": "/v1/other"}, None, send)
        assert dict(messages[0]["headers"])[b"server-timing"] == b"private;dur=1"

    asyncio.run(exercise())


def test_unknown_retrieval_stages_are_refused_while_recording():
    from geonemo.core.request_timing import recording

    with recording(RequestTimings()), pytest.raises(ValueError, match="unknown"):
        with measure("private/path"):
            pass
