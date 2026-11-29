# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline progress, stalled-stream, transcript and terminal contracts."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from geonemo_agents.fabric_compat import PROGRESS_COMMENT, progress_frames


class ResultError(Exception):
    pass


@pytest.fixture
def native():
    def model(**fields):
        return fields

    def text(record):
        if record.get("category") == "llm" and record.get("scope_category") == "end":
            return record.get("data", {}).get("content") or None
        return None

    return SimpleNamespace(
        _to_sse_frame=lambda chunk: "data: " + json.dumps(chunk) + "\n\n",
        ChatCompletionStreamResponse=model,
        ChatCompletionStreamChoice=model,
        ChatCompletionStreamDelta=model,
        extract_assistant_text_delta=text,
        FabricStreamResultError=ResultError,
    )


class Stream:
    def __init__(self, records, *, status="succeeded", response="fallback"):
        self.items = records
        self.terminal = SimpleNamespace(status=status, response=response)
        self.result_calls = 0

    async def records(self):
        for record in self.items:
            yield record

    async def result(self):
        self.result_calls += 1
        return self.terminal


def collect(stream, native):
    async def run():
        return [
            frame
            async for frame in progress_frames(
                stream, completion_id="fixture", model="fixture", native=native
            )
        ]

    return asyncio.run(run())


def test_internal_steps_refresh_transport_without_exposing_payloads(native):
    records = [
        {
            "kind": "scope",
            "category": category,
            "scope_category": transition,
            "data": {"content": "", "private": "SECRET_TOOL_ARGUMENT"},
        }
        for category in ("agent", "llm", "tool", "function")
        for transition in ("start", "end")
    ]
    records += [{"kind": "mark", "data": {"private": "SECRET_METADATA"}}]
    stream = Stream(records)
    frames = collect(stream, native)
    assert frames.count(PROGRESS_COMMENT) == 8
    assert "SECRET" not in "".join(frames)
    assert "fallback" in "".join(frames)
    assert frames[-1] == "data: [DONE]\n\n"
    assert stream.result_calls == 1


def test_native_text_is_preserved_and_terminal_fallback_is_not_duplicated(native):
    stream = Stream(
        [
            {
                "kind": "scope",
                "category": "llm",
                "scope_category": "end",
                "data": {"content": "answer part 1"},
            },
            {
                "kind": "scope",
                "category": "llm",
                "scope_category": "end",
                "data": {"content": "answer part 2"},
            },
        ],
        response="must not duplicate",
    )
    frames = collect(stream, native)
    contents = [
        json.loads(frame[6:])["choices"][0]["delta"]["content"]
        for frame in frames
        if frame.startswith("data: {")
    ]
    assert contents == [None, "answer part 1", "answer part 2", None]
    assert "must not duplicate" not in "".join(frames)


@pytest.mark.parametrize("status", ["failed", "cancelled", "timed_out"])
def test_failed_terminal_result_cannot_emit_success(native, status):
    async def run():
        frames = []
        stream = Stream([{"kind": "scope", "scope_category": "end"}], status=status)
        with pytest.raises(ResultError):
            async for frame in progress_frames(
                stream, completion_id="fixture", model="fixture", native=native
            ):
                frames.append(frame)
        assert PROGRESS_COMMENT in frames
        assert "[DONE]" not in "".join(frames)
        assert "fallback" not in "".join(frames)

    asyncio.run(run())


def test_stalled_stream_does_not_emit_timer_heartbeats(native):
    class Stalled(Stream):
        async def records(self):
            yield {"kind": "scope", "scope_category": "start"}
            await asyncio.Event().wait()

    async def run():
        stream = Stalled([])
        frames = progress_frames(
            stream, completion_id="fixture", model="fixture", native=native
        )
        assert (await anext(frames)).startswith("data:")
        assert await anext(frames) == PROGRESS_COMMENT
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(anext(frames), 0.01)
        assert stream.result_calls == 0
        await frames.aclose()

    asyncio.run(run())
