# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve invocation identity and step progress in the locked Fabric server."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator
from dataclasses import replace
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
from typing import Any
from uuid import UUID

from .trace_context import invocation_identity


def canonical_request_id(value: Any) -> str:
    """Accept only a nonzero UUID; never turn invocation payloads into trace metadata."""
    if not isinstance(value, str):
        raise ValueError("request_id must be a nonzero UUID")
    try:
        identity = UUID(value)
    except ValueError as error:
        raise ValueError("request_id must be a nonzero UUID") from error
    if identity.int == 0 or identity.int & ((1 << 64) - 1) == 0:
        raise ValueError("request_id must be a nonzero UUID")
    return str(identity)


def patch_serving_adapter(server: Any) -> None:
    """Retain the native adapter's transcript and context, changing only correlation."""
    if getattr(server, "_geonemo_invocation_uuid", False):
        return
    original = server._to_fabric_invocation_request
    if list(inspect.signature(original).parameters) != ["request", "session_id"]:
        raise RuntimeError("Locked Fabric serving translator signature changed")

    @wraps(original)
    def invocation_request(request: Any, *, session_id: str) -> Any:
        native_request = original(request, session_id=session_id)
        supplied = getattr(request, "request_id", None)
        if supplied is None:
            if getattr(request, "geonemo_trace_context", None) is not None:
                from fastapi import HTTPException

                raise HTTPException(status_code=422, detail="trace context requires request_id")
            return native_request
        try:
            request_id = canonical_request_id(supplied)
        except ValueError as error:
            from fastapi import HTTPException

            raise HTTPException(status_code=422, detail=str(error)) from error
        trace_context = getattr(request, "geonemo_trace_context", None)
        if trace_context is None:
            return replace(native_request, request_id=request_id)
        try:
            context = invocation_identity(trace_context, request_id)
        except (ValueError, TypeError, AttributeError) as error:
            from fastapi import HTTPException

            raise HTTPException(
                status_code=422, detail="invalid GeoNemo trace context"
            ) from error
        return replace(
            native_request,
            request_id=request_id,
            caller_context={**native_request.caller_context, "geonemo_trace_context": context},
        )

    server._to_fabric_invocation_request = invocation_request
    server._geonemo_invocation_uuid = True


def install() -> None:
    """Apply only to the exact Platform/Fabric release carried by reviewed agent images."""
    try:
        if version("nemo-platform") != "0.5.0" or version("nemo-fabric") != "0.3.0b1":
            return
        from nemo_agents_plugin.fabric import server, streaming
    except (ImportError, PackageNotFoundError):
        # Source-only bridge installs do not carry the native serving runtime.
        return
    patch_serving_adapter(server)
    patch_stream_progress(server, streaming)


PROGRESS_COMMENT = ": progress\n\n"


async def progress_frames(
    stream: Any, *, completion_id: str, model: str, native: Any
) -> AsyncIterator[str]:
    """Keep the assistant transcript separate from actual Fabric scope transitions."""

    def frame(*, content=None, role=None, finish_reason=None) -> str:
        return native._to_sse_frame(
            native.ChatCompletionStreamResponse(
                id=completion_id,
                model=model,
                choices=[
                    native.ChatCompletionStreamChoice(
                        delta=native.ChatCompletionStreamDelta(content=content, role=role),
                        finish_reason=finish_reason,
                    )
                ],
            )
        )

    yield frame(role="assistant")
    emitted_text = False
    async for record in stream.records():
        # Fabric already filters records to this invocation's Relay scope tree.
        # Scope starts/ends show work advancing; metadata and timer ticks do not.
        # Never copy tool arguments, outputs, names or trace metadata to the wire.
        if record.get("kind") == "scope" and record.get("scope_category") in {
            "start",
            "end",
        }:
            yield PROGRESS_COMMENT
        text = native.extract_assistant_text_delta(record)
        if text is not None:
            emitted_text = True
            yield frame(content=text)

    result = await stream.result()
    if result.status != "succeeded":
        raise native.FabricStreamResultError(result)
    if not emitted_text and isinstance(result.response, str) and result.response:
        yield frame(content=result.response)
    yield frame(finish_reason="stop")
    yield "data: [DONE]\n\n"


def patch_stream_progress(server: Any, native: Any) -> None:
    """Retain native iterator ownership, disconnect cleanup and terminal errors."""
    iterator = getattr(server, "_StreamingChatCompletionIterator", None)
    if iterator is None:
        raise RuntimeError("Locked Fabric serving stream iterator changed")
    if getattr(iterator, "_geonemo_step_progress", False):
        return
    if list(inspect.signature(iterator._iter_events).parameters) != ["self"]:
        raise RuntimeError("Locked Fabric serving stream iterator signature changed")
    if list(inspect.signature(iterator.__init__).parameters) != [
        "self",
        "stream_context",
        "fabric_stream",
        "completion_id",
        "model",
    ]:
        raise RuntimeError("Locked Fabric serving stream ownership signature changed")

    async def iter_events(self: Any) -> AsyncIterator[str]:
        try:
            async for event in progress_frames(
                self._fabric_stream,
                completion_id=self._completion_id,
                model=self._model,
                native=native,
            ):
                yield event
            self._close_fabric_stream_on_exit = False
        except asyncio.CancelledError:
            raise
        except Exception as error:
            server.logger.exception("Fabric streaming chat completion failed.")
            yield server.openai_chat_completion_error_sse(error)

    iterator._iter_events = iter_events
    iterator._geonemo_step_progress = True
