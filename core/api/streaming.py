# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream synchronous service work as bounded Server-Sent Events."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterator
from queue import Empty, Queue
from threading import Thread
from typing import Any

from starlette.responses import StreamingResponse

_DONE = object()

def sse_response(
    factory: Callable[[], Iterator[dict[str, Any]]],
    *,
    report: Callable[[BaseException], str],
) -> StreamingResponse:
    async def stream() -> AsyncIterator[str]:
        queue: Queue[Any] = Queue()

        def produce() -> None:
            try:
                for item in factory():
                    queue.put(item)
            except Exception as exc:  # noqa: BLE001 - terminal stream event
                queue.put({"type": "error", "error": report(exc)})
            finally:
                queue.put(_DONE)

        producer = Thread(target=produce, name="geonemo-sse-producer", daemon=True)
        producer.start()
        keepalive_at = time.monotonic() + 15
        try:
            while True:
                try:
                    item = queue.get_nowait()
                except Empty:
                    if time.monotonic() >= keepalive_at:
                        yield ": keepalive\n\n"
                        keepalive_at = time.monotonic() + 15
                    await asyncio.sleep(0.05)
                    continue
                if item is _DONE:
                    break
                yield f"data: {json.dumps(item)}\n\n"
        finally:
            producer.join(timeout=1)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


__all__ = ["sse_response"]
