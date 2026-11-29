# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded streaming client for the OpenAI-compatible Agents gateway.

Platform 0.5 does not expose this incremental stream through a typed client.
This is the only direct HTTP transport retained by the Services integration.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import httpx


class GatewayHTTPError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"Agents gateway HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail

    def __str__(self) -> str:
        return f"Agents gateway HTTP {self.status_code}: {self.detail}"


class GatewayProtocolError(RuntimeError):
    pass


class GatewayCancelled(RuntimeError):
    pass


_URL = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_NAMED_SECRET = re.compile(
    r"(?i)\b(api[-_ ]?key|authorization|password|secret|token)"
    r"(\s*[:=]\s*)([^\s,;\"'}]+)"
)


def safe_gateway_detail(value: object, *, max_length: int = 8_000) -> str:
    """Bound diagnostic text and remove common credential/endpoint forms."""

    detail = str(value or "no response detail").replace("\r", " ").replace("\n", " ")
    detail = _URL.sub("[redacted-url]", detail)
    detail = _BEARER.sub("Bearer [redacted]", detail)
    detail = _NAMED_SECRET.sub(r"\1\2[redacted]", detail)
    return detail[:max_length]


def iter_sse_data(lines: Iterable[str], *, max_event_bytes: int = 1_048_576) -> Iterator[str]:
    """Decode SSE data fields, including multiline events and keepalives."""

    data: list[str] = []
    size = 0
    for raw_line in lines:
        line = raw_line.rstrip("\r")
        if not line:
            if data:
                yield "\n".join(data)
                data = []
                size = 0
            continue
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if field != "data":
            continue
        if separator and value.startswith(" "):
            value = value[1:]
        size += len(value.encode("utf-8"))
        if size > max_event_bytes:
            raise GatewayProtocolError("Agents gateway event exceeded the configured limit")
        data.append(value)
    if data:
        yield "\n".join(data)


def stream_chat(
    client: httpx.Client,
    *,
    url: str,
    headers: dict[str, str],
    messages: list[dict[str, str]],
    request_id: str | None = None,
    trace_context: dict | None = None,
    cancelled: Callable[[], bool] | None = None,
    max_output_bytes: int = 10_485_760,
) -> Iterator[str]:
    """Yield assistant deltas from one non-replayable gateway request."""

    if cancelled is not None and cancelled():
        raise GatewayCancelled("run cancellation requested")
    with client.stream(
        "POST",
        url,
        headers=headers,
        json={
            "messages": messages,
            "stream": True,
            **({"request_id": request_id} if request_id is not None else {}),
            **({"geonemo_trace_context": trace_context} if trace_context is not None else {}),
        },
    ) as response:
        if response.status_code >= 400:
            response.read()
            detail: Any = response.text
            try:
                body = response.json()
                if isinstance(body, dict):
                    detail = body.get("detail") or body.get("error") or detail
            except (json.JSONDecodeError, ValueError):
                pass
            raise GatewayHTTPError(response.status_code, safe_gateway_detail(detail))

        output_bytes = 0
        terminal = False
        def checked_lines() -> Iterator[str]:
            for line in response.iter_lines():
                # Internal progress comments refresh the HTTP read timeout but
                # carry no data payload. They must also let cancellation advance.
                if cancelled is not None and cancelled():
                    raise GatewayCancelled("run cancellation requested")
                yield line

        for payload in iter_sse_data(checked_lines()):
            if payload == "[DONE]":
                terminal = True
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise GatewayProtocolError("Agents gateway returned invalid JSON") from exc
            error = event.get("error") if isinstance(event, dict) else None
            if isinstance(error, dict) and isinstance(error.get("message"), str):
                raise GatewayProtocolError(safe_gateway_detail(error["message"]))
            try:
                delta = event["choices"][0]["delta"].get("content")
            except (KeyError, IndexError, TypeError):
                continue
            if isinstance(delta, str) and delta:
                output_bytes += len(delta.encode("utf-8"))
                if output_bytes > max_output_bytes:
                    raise GatewayProtocolError(
                        "Agents gateway output exceeded the configured limit"
                    )
                yield delta
        # Platform 0.5 error streams sometimes terminate after a final error
        # frame without [DONE]; a normal answer must carry its terminal marker.
        if not terminal:
            raise GatewayProtocolError("Agents gateway stream ended without [DONE]")
