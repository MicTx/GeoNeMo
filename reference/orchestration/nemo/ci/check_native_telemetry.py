#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline native model/tool traces, turn correlation, and failure telemetry."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import grpc
import yaml
from fastapi.testclient import TestClient
from nemo_agents_plugin.fabric.server import create_fabric_serving_app
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2, trace_service_pb2_grpc

from geonemo_agents.fabric_compat import PROGRESS_COMMENT

RUN_IDS = (
    "3bde1876-8d53-4fee-beea-3091d2d313c9",
    "491bb778-9bb8-471e-a59d-0feb723f3b5f",
    "d6f4ce7c-4b82-4994-8d6b-01d23f546c96",
)
IDENTITY = {
    "schema_version": 1,
    "environment": "isolated-development",
    "phoenix_project": "fixture-agents",
    "project_id": "fixture-project",
    "agent_id": "definition-A",
    "agent_instance_id": "instance-A",
    "release_id": "release-A",
    "deployment_id": "deployment-A",
}
FIXTURE_KEY = "offline-provider-not-for-export"


def require_safe_exports(export_failures: list[str]) -> None:
    assert not export_failures, "fixture credential leaked into telemetry"


def main() -> None:
    spans = []
    model_requests = []
    export_failures: list[str] = []

    class Collector(trace_service_pb2_grpc.TraceServiceServicer):
        def Export(self, request, context):
            if FIXTURE_KEY.encode() in request.SerializeToString():
                # gRPC worker assertions do not reach main. Keep only a fixed
                # failure marker and reject the payload before recording spans.
                if not export_failures:
                    export_failures.append("credential marker")
                return trace_service_pb2.ExportTraceServiceResponse()
            for resource in request.resource_spans:
                for scope in resource.scope_spans:
                    spans.extend(scope.spans)
            return trace_service_pb2.ExportTraceServiceResponse()

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model_requests.append(payload)
            messages = payload["messages"]
            last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            if "FAIL_FIXTURE" in last_user:
                self.send_response(422)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"offline model failure"}}')
                return
            if "FOLLOW_UP" in last_user:
                assert any(m.get("content") == "592 records." for m in messages)
                assert any("INVENTORY_MARKER" in str(m.get("content")) for m in messages)
                message = {"role": "assistant", "content": "592 records retained."}
                finish = "stop"
            elif messages[-1]["role"] == "tool":
                assert "592" in messages[-1]["content"]
                message = {"role": "assistant", "content": "592 records."}
                finish = "stop"
            else:
                assert any(t["function"]["name"] == "read_file" for t in payload["tools"])
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "offline-file-read",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"file_path":"/fixture.txt"}',
                            },
                        }
                    ],
                }
                finish = "tool_calls"
            document = {
                "id": "offline-model",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "fixture-model",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(document).encode())

    # Negative control proves an unsafe export cannot satisfy acceptance even if
    # gRPC swallows a worker exception. No payload or credential is retained.
    unsafe = trace_service_pb2.ExportTraceServiceRequest()
    unsafe.resource_spans.add().resource.attributes.add(
        key="fixture", value={"string_value": FIXTURE_KEY}
    )
    Collector().Export(unsafe, None)
    assert not spans and export_failures == ["credential marker"]
    try:
        require_safe_exports(export_failures)
    except AssertionError:
        export_failures.clear()
    else:
        raise AssertionError("unsafe export passed acceptance")

    collector = grpc.server(ThreadPoolExecutor(max_workers=1))
    trace_service_pb2_grpc.add_TraceServiceServicer_to_server(Collector(), collector)
    port = collector.add_insecure_port("127.0.0.1:0")
    collector.start()
    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    os.environ.update(
        NVIDIA_API_KEY=FIXTURE_KEY,
        GEONEMO_MODEL_TIMEOUT_SECONDS="120",
        GEONEMO_MODEL_MAX_RETRIES="2",
    )
    try:
        with tempfile.TemporaryDirectory(prefix="native-telemetry-") as directory:
            root = Path(directory)
            (root / "workspace").mkdir()
            (root / "workspace/fixture.txt").write_text("record_count=592\n")
            config = {
                "config_format": "nemo-agents-spec-v1",
                "name": "offline-telemetry",
                "default_harness": "deepagents",
                "harnesses": {
                    "deepagents": {"kind": "deepagents", "settings": {"deepagents": {}}}
                },
                "models": {
                    "default": {
                        "provider": "nvidia",
                        "model": "fixture-model",
                        "base_url": f"http://127.0.0.1:{model.server_port}/v1",
                        "api_key_env": "NVIDIA_API_KEY",
                    }
                },
                "skills": {"paths": []},
                "mcp": {"servers": {}},
                "tools": {
                    "blocked": [
                        "task",
                        "execute",
                        "ls",
                        "write_file",
                        "edit_file",
                        "glob",
                        "grep",
                    ]
                },
                "runtime": {"timeout_seconds": 45, "max_turns": 24},
                "environment": {"workspace": "./workspace", "artifacts": "./artifacts"},
                "telemetry": {
                    "enabled": True,
                    "provider": "relay",
                    "output_dir": "./artifacts/relay",
                    "opentelemetry": {
                        "enabled": True,
                        "endpoints": [
                            {
                                "type": "openinference",
                                "transport": "grpc",
                                "endpoint": f"http://127.0.0.1:{port}",
                                "service_name": "offline-telemetry",
                                "resource_attributes": {
                                    "openinference.project.name": "fixture-agents",
                                    "geonemo.trace.identity": json.dumps(IDENTITY),
                                },
                            }
                        ],
                    },
                },
            }
            path = root / "agent.yaml"
            path.write_text(yaml.safe_dump(config))
            with TestClient(create_fabric_serving_app(path)) as client:
                session = None
                for request_id, prompt in zip(
                    RUN_IDS,
                    ("INVENTORY_MARKER read fixture.txt", "FOLLOW_UP", "FAIL_FIXTURE"),
                    strict=True,
                ):
                    response = client.post(
                        "/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": prompt}],
                            "stream": True,
                            "request_id": request_id,
                            "geonemo_trace_context": {
                                "schema_version": 1,
                                "conversation_id": "conversation-A",
                                "run_id": request_id,
                                "workflow_execution_ids": ["workflow-A", "source-B"],
                                "workflow_execution_count": 2,
                            },
                        },
                        headers={"X-Nemo-Session-Id": session} if session else {},
                    )
                    assert response.status_code == 200, (
                        response.status_code,
                        response.text[:1000],
                    )
                    assert PROGRESS_COMMENT in response.text
                    session = response.headers["X-Nemo-Session-Id"]
                    if prompt == "FAIL_FIXTURE":
                        assert "offline model failure" in response.text
                    else:
                        assert "592 records" in response.text and "[DONE]" in response.text
                invalid = client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "input"}],
                        "request_id": "invalid",
                    },
                    headers={"X-Nemo-Session-Id": session},
                )
                assert invalid.status_code == 422
        require_safe_exports(export_failures)
        expected = {value.replace("-", "") for value in RUN_IDS}
        assert {span.trace_id.hex() for span in spans} == expected
        for span in spans:
            attrs = {a.key: a.value.string_value for a in span.attributes}
            identity = json.loads(attrs["metadata"])["geonemo"]
            assert all(identity[key] == value for key, value in IDENTITY.items())
            assert identity["run_id"].replace("-", "") == span.trace_id.hex()
            assert identity["conversation_id"] == "conversation-A"
            assert identity["workflow_execution_ids"] == ["workflow-A", "source-B"]
            assert identity["workflow_execution_count"] == 2
            assert (
                identity["session_id"]
                == "geonemo:isolated-development:fixture-project:conversation-A"
            )
        assert any(span.name == "read_file" for span in spans)
        assert any(span.name == "fixture-model" for span in spans)
        assert any(span.status.code == 2 for span in spans)
        assert len(model_requests) == 4, (
            "an agent turn was replayed or invalid input reached the model"
        )
        print(
            json.dumps(
                {
                    "status": "passed",
                    "traces": len(expected),
                    "spans": len(spans),
                    "model_requests": len(model_requests),
                }
            )
        )
    finally:
        model.shutdown()
        collector.stop(0).wait()


if __name__ == "__main__":
    main()
