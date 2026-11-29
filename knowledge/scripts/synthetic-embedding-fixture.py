#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic deterministic vectors for the local gateway demo; this is not a model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "geonemo/synthetic-embedding-fixture"
DIMENSION = 8
MAX_BYTES = 8_000_000


def synthetic_vector(value: str) -> list[float]:
    digest = hashlib.sha256(value.encode()).digest()
    vector = [
        int.from_bytes(digest[offset : offset + 4], "big") / (2**31) - 1
        for offset in range(0, 32, 4)
    ]
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


class Handler(BaseHTTPRequestHandler):
    def respond(self, status: int, payload: dict):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ok", "synthetic": True})
        else:
            self.respond(404, {"error": "unknown fixture endpoint"})

    def do_POST(self):
        if self.path != "/v1/embeddings":
            self.respond(404, {"error": "unknown fixture endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("size")
            payload = json.loads(self.rfile.read(length))
            values = payload["input"]
            if (
                not isinstance(values, list)
                or not 1 <= len(values) <= 16
                or any(not isinstance(value, str) or not value for value in values)
            ):
                raise ValueError("input")
        except (ValueError, KeyError, TypeError):
            self.respond(422, {"error": "invalid bounded fixture input"})
            return
        if payload.get("model") != MODEL:
            self.respond(404, {"error": "fixture model not found"})
            return
        self.respond(
            200,
            {
                "object": "list",
                "model": MODEL,
                "synthetic": True,
                "data": [
                    {"index": index, "object": "embedding", "embedding": synthetic_vector(value)}
                    for index, value in enumerate(values)
                ],
            },
        )

    def log_message(self, *args):
        # Inputs and Authorization are private; the fixture emits no request logs.
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8400)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
