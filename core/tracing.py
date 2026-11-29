# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process-wide OpenTelemetry initialization.

Initialization is guarded so the provider is configured once per API process,
never once per request.  The module degrades to the OpenTelemetry no-op API
when exporter packages are not installed (for example in offline unit tests).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

_LOCK = threading.Lock()
_CONFIGURED = False


def configure_tracing(*, service_name: str, otlp_endpoint: str) -> bool:
    global _CONFIGURED
    if os.getenv("GEONEMO_TRACING_ENABLED", "1").lower() in {"0", "false", "off"}:
        return False
    if _CONFIGURED:
        return True
    with _LOCK:
        if _CONFIGURED:
            return True
        try:
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            provider = TracerProvider(
                resource=Resource.create(
                    {
                        "service.name": service_name,
                        "openinference.project.name": "geonemo-service-diagnostics",
                    }
                )
            )
            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True))
            )
            trace.set_tracer_provider(provider)
            _CONFIGURED = True
            return True
        except Exception:  # noqa: BLE001 - tracing must not prevent service startup
            logging.getLogger(__name__).info(
                "OTLP tracing unavailable; continuing without exporter",
                exc_info=True,
            )
            return False


def get_tracer(name: str) -> Any:
    try:
        from opentelemetry import trace

        return trace.get_tracer(name)
    except Exception:  # pragma: no cover - only when optional API is absent
        return _NoopTracer()


class _NoopSpan:
    def set_attribute(self, _key: str, _value: Any) -> None:
        return None


class _NoopSpanContext:
    def __enter__(self) -> _NoopSpan:
        return _NoopSpan()

    def __exit__(self, *_args: Any) -> None:
        return None


class _NoopTracer:
    def start_as_current_span(self, _name: str, **_options: Any) -> _NoopSpanContext:
        return _NoopSpanContext()
