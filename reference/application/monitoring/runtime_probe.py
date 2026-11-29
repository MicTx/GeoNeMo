# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded OTLP-to-Phoenix check for a disposable runtime-network peer."""

from __future__ import annotations

import time
from urllib.parse import quote

import httpx
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

SPAN_NAME = "geonemo.runtime.telemetry-check"


def check_runtime_telemetry(
    otlp_endpoint: str,
    phoenix_endpoint: str,
    *,
    client: httpx.Client,
    timeout_seconds: float = 15,
    project: str = "default",
) -> dict[str, str | int]:
    """Export one credential-free span and confirm the same trace can be read."""
    deadline = time.monotonic() + timeout_seconds
    memory = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource({"openinference.project.name": project}))
    provider.add_span_processor(SimpleSpanProcessor(memory))
    exporter = OTLPSpanExporter(endpoint=otlp_endpoint, timeout=min(5, timeout_seconds))
    try:
        with provider.get_tracer("geonemo.runtime-check").start_as_current_span(
            SPAN_NAME,
            attributes={"openinference.span.kind": "CHAIN", "geonemo.check": "runtime-telemetry"},
        ) as span:
            trace_id = f"{span.get_span_context().trace_id:032x}"
        if exporter.export(memory.get_finished_spans()) != SpanExportResult.SUCCESS:
            raise RuntimeError("runtime OTLP export failed")
        while time.monotonic() < deadline:
            response = client.get(
                phoenix_endpoint.rstrip("/") + f"/v1/projects/{quote(project, safe='')}/spans",
                params={"trace_id": trace_id},
                timeout=max(0.1, min(5, deadline - time.monotonic())),
            )
            # OTLP acknowledgement can precede a new project becoming readable.
            # Retry that transient absence under the same total deadline.
            if response.status_code == 404:
                time.sleep(min(0.25, max(0, deadline - time.monotonic())))
                continue
            response.raise_for_status()
            spans = response.json().get("data", [])
            matching = [
                item
                for item in spans
                if item.get("context", {}).get("trace_id") == trace_id
                and item.get("name") == SPAN_NAME
            ]
            if matching:
                return {"status": "ready", "trace_id": trace_id, "span_count": len(matching)}
            time.sleep(min(0.25, max(0, deadline - time.monotonic())))
        raise RuntimeError("runtime trace was not received by Phoenix before the deadline")
    finally:
        exporter.shutdown()
        provider.shutdown()
