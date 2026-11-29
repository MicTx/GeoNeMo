# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, request-local retrieval timings; no payloads or persistent tracing state.

The recorder and ``measure`` are core's (``request_timing.py``); this module has the
search route's stages and the middleware that reports them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

from geonemo.core.request_timing import measure, recording

# Durations are inclusive: registry work can also be inside query_vector or
# metadata. They describe a request, not an additive breakdown of its total.
STAGES = ("auth", "registry", "query_vector", "ann", "metadata")


@dataclass
class RequestTimings:
    durations: dict[str, float] = field(default_factory=dict)

    def add(self, stage: str, seconds: float) -> None:
        if stage not in STAGES:
            raise ValueError("unknown retrieval timing stage")
        self.durations[stage] = self.durations.get(stage, 0.0) + seconds

    def header(self, api_seconds: float) -> bytes:
        values = [("api", api_seconds)] + [
            (name, self.durations[name]) for name in STAGES if name in self.durations
        ]
        return ", ".join(f"{name};dur={seconds * 1000:.3f}" for name, seconds in values).encode(
            "ascii"
        )


class RetrievalTimingMiddleware:
    """Measure search through response start, including response serialization.

    FastAPI propagates the context into its worker thread. The recorder holds
    only fixed stage names and elapsed durations and is discarded after response
    completion. Body transfer, the Console proxy, and browser parsing are outside
    this server boundary and remain in the benchmark's end-to-end measurement.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/v1/retrieval/search"
        ):
            return await self.app(scope, receive, send)
        recorder = RequestTimings()
        started = perf_counter()

        async def timed_send(message):
            if message["type"] == "http.response.start":
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != b"server-timing"
                ]
                headers.append((b"server-timing", recorder.header(perf_counter() - started)))
                message = {**message, "headers": headers}
            await send(message)

        with recording(recorder):
            await self.app(scope, receive, timed_send)


__all__ = ["STAGES", "RequestTimings", "RetrievalTimingMiddleware", "measure"]
