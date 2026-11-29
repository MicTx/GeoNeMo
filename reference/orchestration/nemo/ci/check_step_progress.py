#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prove internal steps refresh HTTP reads through the locked native serving route."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import uvicorn
from nemo_agents_plugin.fabric import server
from nemo_agents_plugin.fabric.runtime import FabricRuntimeResult, FabricRuntimeTimeoutError

from geonemo_agents.fabric_compat import PROGRESS_COMMENT, install

READ_TIMEOUT = 0.2


class Stream:
    def __init__(self, mode="success"):
        self.mode = mode
        self.closed = 0

    async def records(self):
        for _ in range(8):
            if self.mode == "stalled":
                await asyncio.sleep(1)
                return
            await asyncio.sleep(0.05)
            yield {
                "kind": "scope",
                "category": "tool",
                "scope_category": "end",
                "data": {"private": "PRIVATE_TOOL_OUTPUT"},
            }
        if self.mode == "timeout":
            raise FabricRuntimeTimeoutError("offline execution deadline")

    async def result(self):
        if self.mode == "failed":
            return FabricRuntimeResult(status="failed", error={"message": "offline failure"})
        return FabricRuntimeResult(status="succeeded", response="offline answer")

    async def aclose(self):
        self.closed += 1


class Sessions:
    def __init__(self):
        self.requests = []
        self.streams = []
        self.exited = 0

    async def resolve_session(self, identity):
        return SimpleNamespace(session_id=identity or "fixture-session")

    @asynccontextmanager
    async def stream_session(self, session, request):
        self.requests.append(request)
        stream = Stream(request.input)
        self.streams.append(stream)
        try:
            yield stream
        finally:
            self.exited += 1


async def check_cleanup():
    for mode in ("unstarted", "interrupted", "cancelled"):
        sessions = Sessions()
        context = sessions.stream_session(None, SimpleNamespace(input="stalled"))
        stream = await context.__aenter__()
        iterator = server._iter_streaming_chat_completion(
            context, stream, completion_id="fixture", model="fixture"
        )
        if mode != "unstarted":
            await anext(iterator)
        if mode == "cancelled":
            task = asyncio.create_task(anext(iterator))
            await asyncio.sleep(0)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("stream cancellation was swallowed")
        await iterator.aclose()
        await iterator.aclose()
        assert stream.closed == sessions.exited == 1, mode


def check_http_progress():
    sessions = Sessions()
    app = server.create_fabric_serving_app("/offline/agent.yaml")
    app.state.session_manager = sessions
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    runtime = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error"))
    thread = threading.Thread(target=runtime.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not runtime.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise AssertionError("offline serving fixture did not start")
            time.sleep(0.01)
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        timeout = httpx.Timeout(connect=2, read=READ_TIMEOUT, write=2, pool=2)
        with httpx.Client(base_url=origin, timeout=timeout, trust_env=False) as client:
            for mode in ("success", "failed", "timeout"):
                started = time.monotonic()
                with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": mode}], "stream": True},
                ) as response:
                    response.raise_for_status()
                    wire = "".join(response.iter_text())
                assert time.monotonic() - started > READ_TIMEOUT
                assert wire.count(PROGRESS_COMMENT) == 8, wire
                assert "PRIVATE_TOOL_OUTPUT" not in wire
                payloads = [
                    json.loads(line[6:])
                    for line in wire.splitlines()
                    if line.startswith("data: {")
                ]
                if mode == "success":
                    assert "[DONE]" in wire
                    content = "".join(
                        choice["delta"].get("content", "")
                        for payload in payloads
                        for choice in payload.get("choices", [])
                    )
                    assert content == "offline answer", content
                    assert sessions.streams[-1].closed == 0
                else:
                    assert "[DONE]" not in wire
                    assert any("error" in payload for payload in payloads)
                    assert sessions.streams[-1].closed == 1
            # A quiet step retains the read timeout, even though the process is alive.
            try:
                with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "stalled"}], "stream": True},
                ) as response:
                    list(response.iter_bytes())
            except httpx.ReadTimeout:
                pass
            else:
                raise AssertionError("stalled runtime progress masked HTTP inactivity")
            assert len(sessions.requests) == 4
    finally:
        runtime.should_exit = True
        thread.join(timeout=5)
        listener.close()
        assert not thread.is_alive(), "offline server leaked"


def main():
    install()
    assert server._StreamingChatCompletionIterator._geonemo_step_progress
    asyncio.run(check_cleanup())
    check_http_progress()
    print(
        "Step progress refreshed real HTTP read timeouts; idle, error and cleanup checks passed"
    )


if __name__ == "__main__":
    main()
