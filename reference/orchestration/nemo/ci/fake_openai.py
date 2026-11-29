#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded OpenAI-compatible fixture used only by disposable Platform smoke."""

from __future__ import annotations

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "ci-fake-model"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("content-length", "0"))
        except ValueError:
            self._json(400, {"error": "invalid content length"})
            return
        if not 0 <= length <= 1_048_576:
            self._json(413, {"error": "request too large"})
            return
        try:
            body = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "invalid JSON"})
            return
        if not isinstance(body, dict):
            self._json(400, {"error": "request must be an object"})
            return

        skills_count = self._requested_skills_count(body)
        tool_name = self._requested_smoke_tool(body)
        has_tool_result = any(
            isinstance(message, dict) and message.get("role") == "tool"
            for message in body.get("messages", [])
        )
        if skills_count is not None:
            response = self._completion(self._skills_status(body, skills_count))
        elif tool_name and not has_tool_result:
            response = self._tool_call(tool_name)
        elif has_tool_result:
            response = self._completion("GeoNeMo MCP tool invocation succeeded.")
        else:
            response = self._completion("GeoNeMo disposable Platform invocation succeeded.")
        if body.get("stream") is True:
            self._stream(response)
        else:
            self._json(200, response)

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def _json(self, status: int, body: dict[str, object]) -> None:
        payload = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _requested_smoke_tool(self, body: dict[str, Any]) -> str | None:
        messages = body.get("messages")
        if not isinstance(messages, list):
            return None
        text = json.dumps(messages, separators=(",", ":"))
        if "CI_MCP_TOOL_SMOKE" not in text:
            return None
        tools = body.get("tools")
        if not isinstance(tools, list):
            return None
        for tool in tools:
            if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
                continue
            name = tool["function"].get("name")
            if isinstance(name, str) and name.endswith("gkb_search"):
                return name
        return None

    def _requested_skills_count(self, body: dict[str, Any]) -> int | None:
        messages = body.get("messages")
        if not isinstance(messages, list):
            return None
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, str) or not content.startswith("CI_SKILLS_SMOKE:"):
                return None
            try:
                return int(content.split(":", 1)[1])
            except ValueError:
                return -1
        return None

    def _skills_status(self, body: dict[str, Any], expected_count: int) -> str:
        messages = body.get("messages", [])
        system_text = "\n".join(
            str(message.get("content", ""))
            for message in messages
            if isinstance(message, dict) and message.get("role") == "system"
        )
        loaded_count = system_text.count("  -> Read `")
        failed = (
            "<skill_load_warnings>" in system_text
            or "(No skills available yet." in system_text
            or loaded_count != expected_count
        )
        return "GEONEMO_SKILLS_FAILED" if failed else "GEONEMO_SKILLS_LOADED"

    def _completion(self, content: str) -> dict[str, Any]:
        return {
            "id": "chatcmpl-ci",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def _tool_call(self, name: str) -> dict[str, Any]:
        return {
            "id": "chatcmpl-ci-tool",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-ci-gkb-search",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": '{"text":"ci-smoke","limit":1}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def _stream(self, response: dict[str, Any]) -> None:
        choice = response["choices"][0]
        message = choice["message"]
        chunks: list[dict[str, Any]] = [
            {
                "id": response["id"],
                "object": "chat.completion.chunk",
                "created": response["created"],
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }
                ],
            }
        ]
        delta: dict[str, Any]
        if message.get("tool_calls"):
            delta = {"tool_calls": [{"index": 0, **message["tool_calls"][0]}]}
        else:
            delta = {"content": message.get("content", "")}
        chunks.append(
            {
                "id": response["id"],
                "object": "chat.completion.chunk",
                "created": response["created"],
                "model": MODEL,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )
        chunks.append(
            {
                "id": response["id"],
                "object": "chat.completion.chunk",
                "created": response["created"],
                "model": MODEL,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}
                ],
            }
        )
        payload = (
            b"".join(
                f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n".encode()
                for chunk in chunks
            )
            + b"data: [DONE]\n\n"
        )
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "18081"))
    if not 1024 <= port <= 65535:
        raise SystemExit("PORT must be between 1024 and 65535")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
