#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal OTLP/gRPC trace receiver for disposable CI validation."""

from __future__ import annotations

import json
import os
from concurrent import futures
from pathlib import Path

import grpc
from opentelemetry.proto.collector.trace.v1 import (
    trace_service_pb2,
    trace_service_pb2_grpc,
)


class TraceReceiver(trace_service_pb2_grpc.TraceServiceServicer):
    def __init__(self, marker: Path) -> None:
        self._marker = marker
        self._exports = 0
        self._trace_ids: set[str] = set()
        self._trace_spans: dict[str, dict[str, str]] = {}

    def Export(self, request, context):
        del context
        spans = sum(
            len(scope.spans)
            for resource in request.resource_spans
            for scope in resource.scope_spans
        )
        self._exports += 1
        for resource in request.resource_spans:
            for scope in resource.scope_spans:
                for span in scope.spans:
                    if len(self._trace_ids) < 1024:
                        self._trace_ids.add(span.trace_id.hex())
                    if len(self._trace_spans) < 1024:
                        self._trace_spans[span.span_id.hex()] = {
                            "trace_id": span.trace_id.hex(),
                            "name": span.name[:256],
                        }
        self._marker.write_text(
            json.dumps(
                {
                    "exports": self._exports,
                    "spans": spans,
                    "trace_ids": sorted(self._trace_ids),
                    "trace_spans": sorted(
                        self._trace_spans.values(), key=lambda item: item["name"]
                    ),
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        return trace_service_pb2.ExportTraceServiceResponse()


def main() -> None:
    port = int(os.environ.get("PORT", "4317"))
    marker = Path(os.environ.get("MARKER", "/output/received.json"))
    if not 1024 <= port <= 65535 or not marker.is_absolute():
        raise SystemExit("invalid OTLP fixture configuration")
    marker.parent.mkdir(parents=True, exist_ok=True)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    trace_service_pb2_grpc.add_TraceServiceServicer_to_server(TraceReceiver(marker), server)
    if server.add_insecure_port(f"0.0.0.0:{port}") != port:
        raise SystemExit("could not bind OTLP fixture")
    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    main()
