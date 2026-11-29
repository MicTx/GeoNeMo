# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline real-OTLP regression for the runtime-network deployment gate."""

from concurrent.futures import ThreadPoolExecutor

import grpc
import httpx
import pytest
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2, trace_service_pb2_grpc
from opentelemetry.sdk.trace.export import SpanExportResult

from geonemo.reference.application.monitoring.runtime_probe import (
    SPAN_NAME,
    check_runtime_telemetry,
)


@pytest.mark.parametrize("project", ["default", "host-project", "new-project"])
def test_runtime_probe_requires_the_exact_exported_trace_and_span(project):
    captured = []

    class Collector(trace_service_pb2_grpc.TraceServiceServicer):
        def Export(self, request, context):
            for resource in request.resource_spans:
                attrs = {a.key: a.value.string_value for a in resource.resource.attributes}
                assert attrs["openinference.project.name"] == project
                for scope in resource.scope_spans:
                    captured.extend(scope.spans)
            return trace_service_pb2.ExportTraceServiceResponse()

    server = grpc.server(ThreadPoolExecutor(max_workers=1))
    trace_service_pb2_grpc.add_TraceServiceServicer_to_server(Collector(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    reads = []

    def phoenix(request):
        assert request.url.path == f"/v1/projects/{project}/spans"
        trace_id = request.url.params["trace_id"]
        reads.append(trace_id)
        assert len(captured) == 1
        assert captured[0].trace_id.hex() == trace_id
        assert captured[0].name == SPAN_NAME
        # OTLP can accept a span before a new project is visible to REST.
        if project == "new-project" and len(reads) == 1:
            return httpx.Response(404)
        # A wrong trace must not make a readiness gate pass.
        if len(reads) == (2 if project == "new-project" else 1):
            return httpx.Response(
                200, json={"data": [{"name": SPAN_NAME, "context": {"trace_id": "other"}}]}
            )
        return httpx.Response(
            200, json={"data": [{"name": SPAN_NAME, "context": {"trace_id": trace_id}}]}
        )

    try:
        with httpx.Client(transport=httpx.MockTransport(phoenix)) as client:
            receipt = check_runtime_telemetry(
                f"http://127.0.0.1:{port}", "http://phoenix.test", client=client, project=project
            )
        assert receipt == {"status": "ready", "trace_id": reads[0], "span_count": 1}
        assert len(reads) == (3 if project == "new-project" else 2)
        assert all(attribute.key != "input.value" for attribute in captured[0].attributes)
    finally:
        server.stop(0).wait()


def test_runtime_probe_fails_when_otlp_export_fails(monkeypatch):
    monkeypatch.setattr(
        "geonemo.reference.application.monitoring.runtime_probe.OTLPSpanExporter.export",
        lambda *_args: SpanExportResult.FAILURE,
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _r: pytest.fail("must not query"))) as c:
        with pytest.raises(RuntimeError, match="runtime OTLP export failed"):
            check_runtime_telemetry("http://collector.test:4317", "http://phoenix.test", client=c)


@pytest.mark.parametrize("status", [200, 404])
def test_runtime_probe_fails_when_exported_trace_never_arrives(monkeypatch, status):
    monkeypatch.setattr(
        "geonemo.reference.application.monitoring.runtime_probe.OTLPSpanExporter.export",
        lambda *_args: SpanExportResult.SUCCESS,
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(status, json={"data": []}))
    ) as c:
        with pytest.raises(RuntimeError, match="not received by Phoenix"):
            check_runtime_telemetry(
                "http://collector.test:4317", "http://phoenix.test", client=c, timeout_seconds=0.02
            )


@pytest.mark.parametrize("status", [401, 403, 500])
def test_runtime_probe_does_not_retry_nonproject_read_errors(monkeypatch, status):
    monkeypatch.setattr(
        "geonemo.reference.application.monitoring.runtime_probe.OTLPSpanExporter.export",
        lambda *_args: SpanExportResult.SUCCESS,
    )
    reads = []

    def phoenix(request):
        reads.append(request)
        return httpx.Response(status)

    with httpx.Client(transport=httpx.MockTransport(phoenix)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            check_runtime_telemetry(
                "http://collector.test:4317", "http://phoenix.test", client=client
            )
    assert len(reads) == 1
