# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Idempotently seed the isolated console stack with deterministic fixtures."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import httpx
from opentelemetry import trace
from PIL import Image, ImageDraw

from geonemo.core.tracing import configure_tracing

API = os.environ.get("GEONEMO_SEED_API_URL", "http://services-api:8000").rstrip("/")
PROJECT = "console-preview"


def request(method: str, path: str, **kwargs):
    headers = {"X-GeoNemo-Project-ID": PROJECT, **kwargs.pop("headers", {})}
    response = httpx.request(method, f"{API}{path}", headers=headers, timeout=30, **kwargs)
    response.raise_for_status()
    return response.json()


def seed_media() -> str:
    root = Path(os.environ.get("GEONEMO_SEED_MEDIA_ROOT", "/storage"))
    root.mkdir(parents=True, exist_ok=True)
    target = root / "console-preview.png"
    if not target.exists():
        image = Image.new("RGB", (640, 400), "#13251a")
        draw = ImageDraw.Draw(image)
        for index in range(10):
            draw.rectangle(
                (index * 64, 0, (index + 1) * 64, 400),
                fill=(20 + index * 9, 55 + index * 8, 30 + index * 4),
            )
        draw.ellipse((180, 70, 460, 350), fill="#76b900", outline="#d9ffa0", width=5)
        draw.text((226, 188), "GeoNeMo", fill="#081000")
        image.save(target, format="PNG")
    return str(target)


def main() -> None:
    media = seed_media()
    request(
        "POST",
        "/v1/catalog/ingest",
        headers={"Idempotency-Key": "dev-seed-catalog-v2"},
        json={
            "collection": "preview-imagery",
            "records": [
                {
                    "id": "preview-coast-001",
                    "source_uri": media,
                    "text": "Deterministic coastal imagery fixture.",
                    "metadata": {"platform": "fixture-sat", "product": "ortho", "cloud_cover": 2.5},
                    "geometry": {"type": "Point", "coordinates": [-122.4, 37.8]},
                    "acquired_at": "2026-08-01T12:00:00Z",
                },
                {
                    "id": "preview-coast-002",
                    "source_uri": media,
                    "text": "Second deterministic image for neighbour search.",
                    "metadata": {"platform": "fixture-sat", "product": "ortho", "cloud_cover": 8.0},
                    "geometry": {"type": "Point", "coordinates": [-122.2, 37.7]},
                    "acquired_at": "2026-08-02T12:00:00Z",
                },
                {
                    "id": "preview-inland-001",
                    "source_uri": media,
                    "text": "Contrasting inland fixture.",
                    "metadata": {
                        "platform": "fixture-plane",
                        "product": "survey",
                        "cloud_cover": 0.0,
                    },
                    "geometry": {"type": "Point", "coordinates": [-121.7, 38.1]},
                    "acquired_at": "2026-08-03T12:00:00Z",
                },
            ],
        },
    )
    request(
        "POST",
        "/v1/gkb/artifacts",
        headers={"Idempotency-Key": "dev-seed-gkb-v1"},
        json={
            "draft": {
                "artifact_id": "gkb_01J00000000000000000000901",
                "kind": "observation",
                "project_id": PROJECT,
                "title": "Preview shoreline observation",
                "summary": "A deterministic GKB fixture for console verification.",
                "source": {"name": "services-dev-seed", "version": "1"},
                "created_at": "2026-08-01T12:05:00Z",
                "confidence": 0.91,
                "finding": (
                    "The preview shoreline is stable within the synthetic "
                    "observation window."
                ),
                "geometry": {"type": "Point", "coordinates": [-122.4, 37.8]},
                "evidence": ["catalog://preview-imagery/preview-coast-001"],
                "limitations": ["Synthetic development fixture."],
                "tags": ["preview", "coast"],
            }
        },
    )

    configure_tracing(
        service_name="geonemo-services-dev-seed",
        otlp_endpoint=os.environ.get("GEONEMO_OTLP_ENDPOINT", "http://phoenix:4317"),
    )
    with trace.get_tracer(__name__).start_as_current_span("seed-console-preview") as span:
        context = span.get_span_context()
        trace_id = f"{context.trace_id:032x}"
        span_id = f"{context.span_id:016x}"
        now = datetime.now(UTC).isoformat()
        request(
            "POST",
            "/v1/telemetry/events/batch",
            json={"items": [{
                "id": "evt_console_preview_seed",
                "timestamp": now,
                "event_type": "development.seed",
                "service_id": "geonemo-services-dev-seed",
                "component": "seed",
                "operation": "seed-console-preview",
                "outcome": "success",
                "message": "Deterministic console fixtures are available.",
                "project_id": PROJECT,
                "trace_id": trace_id,
                "span_id": span_id,
            }]},
        )
        request(
            "POST",
            "/v1/telemetry/errors/batch",
            json={"items": [{
                "id": "err_console_preview_example",
                "timestamp": now,
                "severity": "warning",
                "component": "seed",
                "operation": "example-warning",
                "exception_type": "PreviewWarning",
                "message": "Synthetic warning retained for telemetry UI verification.",
                "project_id": PROJECT,
                "trace_id": trace_id,
                "span_id": span_id,
            }]},
        )
    provider = trace.get_tracer_provider()
    shutdown = getattr(provider, "shutdown", None)
    if shutdown is not None:
        shutdown()
    print("GeoNeMo Services development fixtures are ready.")


if __name__ == "__main__":
    main()
