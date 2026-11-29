#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal GeoNeMo Services fixture proving a deployed MCP tool reached its scope."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    marker: Path

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health/ready":
            self._json(200, {"status": "ready"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/v1/gkb/query":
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
            query = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "invalid JSON"})
            return
        self.marker.write_text(
            json.dumps(
                {
                    "operation": "gkb.query",
                    "project_id": self.headers.get("X-GeoNemo-Project-ID"),
                    "query": query,
                },
                separators=(",", ":"),
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        self._json(200, {"access_path": "canonical", "hits": []})

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def _json(self, status: int, body: dict[str, object]) -> None:
        payload = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    port = int(os.environ.get("PORT", "18082"))
    marker = Path(os.environ.get("MARKER", "/output/received.json"))
    if not 1024 <= port <= 65535 or not marker.is_absolute():
        raise SystemExit("invalid Services fixture configuration")
    marker.parent.mkdir(parents=True, exist_ok=True)
    Handler.marker = marker
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
