# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-local stage timings: no payloads and no persistent tracing state.

A route's middleware installs a recorder for one request (``recording``); any code on the
request's path, including core's request authorization, measures a stage into it. Without
a recorder, ``measure`` does nothing. Retrieval's search timing is one such recorder.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Protocol


class TimingRecorder(Protocol):
    def add(self, stage: str, seconds: float) -> None: ...


_current: ContextVar[TimingRecorder | None] = ContextVar("request_timings", default=None)


@contextmanager
def recording(recorder: TimingRecorder) -> Iterator[TimingRecorder]:
    """Collect this request's stage timings in ``recorder``."""
    token = _current.set(recorder)
    try:
        yield recorder
    finally:
        _current.reset(token)


@contextmanager
def measure(stage: str) -> Iterator[None]:
    """Add the time spent in the block to ``stage`` of the request's recorder, if any."""
    recorder = _current.get()
    if recorder is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        recorder.add(stage, perf_counter() - started)


__all__ = ["TimingRecorder", "measure", "recording"]
