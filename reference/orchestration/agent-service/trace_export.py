# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hosted-agent roots: one exporter, real request ancestry, no payload capture.

The agent service emits its run traces through OpenTelemetry from here; monitoring reads
them from the trace store.
"""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.trace import Link, SpanContext, Status, StatusCode, TraceFlags

from geonemo.client.agent_runs import AgentTraceContext, request_uuid

_ids: ContextVar[uuid.UUID | None] = ContextVar("geonemo_agent_root_ids", default=None)
_log = logging.getLogger(__name__)


def root_span_context(run_id: str) -> SpanContext:
    value = request_uuid(run_id)
    return SpanContext(value.int, value.int & ((1 << 64) - 1), False, TraceFlags(1))


def predecessor_context(value) -> SpanContext:
    if isinstance(value, str):
        return root_span_context(value)
    trace_id, span_id = value
    return SpanContext(int(trace_id, 16), int(span_id, 16), True, TraceFlags(1))


class _RequestIdGenerator(RandomIdGenerator):
    def generate_trace_id(self):
        value = _ids.get()
        return value.int if value else super().generate_trace_id()

    def generate_span_id(self):
        value = _ids.get()
        return value.int & ((1 << 64) - 1) if value else super().generate_span_id()


class AgentTraceExporter:
    def __init__(self, endpoint: str, project: str, *, exporter=None):
        self.provider = TracerProvider(
            resource=Resource(
                {"service.name": "geonemo.hosted-agents", "openinference.project.name": project}
            ),
            id_generator=_RequestIdGenerator(),
        )
        if exporter is None:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

            exporter = OTLPSpanExporter(endpoint=endpoint, timeout=2)
        self.provider.add_span_processor(BatchSpanProcessor(exporter))
        self.tracer = self.provider.get_tracer("geonemo.agent-traces", "1")

    @contextmanager
    def turn(self, context: AgentTraceContext, *, predecessors=()):
        token = _ids.set(request_uuid(context.run_id))
        span = None
        try:
            try:
                span = self.tracer.start_span(
                    "geonemo.agent.turn",
                    context=Context(),
                    attributes={
                        "openinference.span.kind": "AGENT",
                        "session.id": context.session_id,
                        "metadata": json.dumps({"geonemo": context.model_dump(exclude_none=True)}),
                    },
                    links=[
                        Link(predecessor_context(run_id)) for run_id in dict.fromkeys(predecessors)
                    ],
                )
            except Exception:
                _log.warning("Hosted-agent root could not be started")
        finally:
            _ids.reset(token)
        try:
            yield span
        except BaseException as exc:
            self._finish_status(
                span,
                "cancelled" if "Cancelled" in type(exc).__name__ else "failed",
                type(exc).__name__[:128],
            )
            raise
        else:
            self._finish_status(span, "succeeded")
        finally:
            if span is not None:
                try:
                    span.end()
                except Exception:
                    _log.warning("Hosted-agent root could not be exported")

    @staticmethod
    def _finish_status(span, outcome, error_type=None):
        if span is None:
            return
        try:
            # Never record exception messages, arguments, or stack traces.
            span.set_attribute("geonemo.outcome", outcome)
            span.set_status(
                Status(StatusCode.ERROR, error_type) if error_type else Status(StatusCode.OK)
            )
        except Exception:
            _log.warning("Hosted-agent status could not be exported")

    def close(self):
        try:
            self.provider.shutdown()
        except Exception:
            _log.warning("Hosted-agent exporter shutdown failed")
