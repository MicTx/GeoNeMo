#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-free proof of native serving -> Fabric -> Relay -> local OTLP identity."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from concurrent import futures
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import grpc
import httpx
from fake_otlp import TraceReceiver
from nemo_agents_plugin.fabric import server as serving
from nemo_agents_plugin.fabric.runtime import (
    FabricRuntimeResult,
    _with_platform_invocation_context,
)
from nemo_agents_plugin.session_protocol import SESSION_ID_HEADER
from nemo_fabric_adapters.common.utils import relay_request_context
from nemo_relay import ScopeType, plugin, scope
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2, trace_service_pb2_grpc

from geonemo_agents.fabric_compat import install

RUN_ID = "3bde1876-8d53-4fee-beea-3091d2d313c9"
SECOND_ID = "9c48ba25-027e-4c79-b0cb-3f1a4be3b79e"

ENTRYPOINT_PROBE = """
import runpy
from pathlib import Path
import importlib.util
package = Path(importlib.util.find_spec("geonemo_agents").origin).parent
runpy.run_path(str(package.parent / "sitecustomize.py"))
from nemo_agents_plugin.fabric import server
from nemo_agents_plugin.fabric.serving_models import ChatCompletionRequest
from geonemo_agents.fabric_compat import install

assert server._geonemo_invocation_uuid
wrapped = server._to_fabric_invocation_request
install(); install()
assert server._to_fabric_invocation_request is wrapped

def probe_main():
    body = ChatCompletionRequest(messages=[{"role":"user","content":"fixture"}],
        request_id="3BDE18768D534FEEBEEA3091D2D313C9")
    result = server._to_fabric_invocation_request(body, session_id="entrypoint-fixture")
    assert result.request_id == "3bde1876-8d53-4fee-beea-3091d2d313c9"
    assert result.caller_context == {"session_id":"entrypoint-fixture"}
    assert result.input == "fixture" and result.timeout_seconds is None
    print("packaged-serving-entrypoint-verified")
server.main = probe_main
"""


def check_entrypoint(root: Path) -> None:
    probe = root / "entrypoint"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(ENTRYPOINT_PROBE)
    result = subprocess.run(
        [sys.executable, "-m", "nemo_agents_plugin.fabric.server"],
        env={
            **os.environ,
            "PYTHONPATH": str(probe) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        },
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    assert "packaged-serving-entrypoint-verified" in result.stdout, result.stderr
    print("Packaged python -m serving startup and repeated installation passed")


class Sessions:
    """Replace only provider/session execution, retaining the exact native serving route."""

    def __init__(self) -> None:
        self.native_requests = []
        self.trace_ids: list[str | None] = []
        self.trace_names: list[str] = []

    async def resolve_session(self, session_id):
        return SimpleNamespace(session_id=session_id or "fixture-session")

    async def invoke_session(self, session, request):
        assert request.caller_context == {"session_id": session.session_id}
        self.native_requests.append(request)
        native = _with_platform_invocation_context(request)
        request_context, metadata = relay_request_context(native.request_id)
        name = f"fixture-request-{native.request_id}"
        with request_context, scope.scope(name, ScopeType.Agent, metadata=metadata):
            # Yield while the real Relay request ContextVar is active. Concurrent
            # invocations must retain their own UUID, not a process-global value.
            await asyncio.sleep(0)
            self.trace_ids.append(UUID(native.request_id).hex if request.request_id else None)
            self.trace_names.append(name)
        return FabricRuntimeResult(status="succeeded", response="offline complete")


async def check_usage(port: int) -> dict[str, str | None]:
    sessions = Sessions()
    app = serving.create_fabric_serving_app("/offline/agent.yaml")
    app.state.session_manager = sessions
    config = {
        "version": 1,
        "components": [
            {
                "kind": "observability",
                "enabled": True,
                "config": {
                    "version": 3,
                    "opentelemetry": {
                        "enabled": True,
                        "endpoints": [
                            {
                                "type": "openinference",
                                "transport": "grpc",
                                "endpoint": f"http://127.0.0.1:{port}",
                                "service_name": "offline-fixture",
                            }
                        ],
                    },
                },
            }
        ],
    }
    async with (
        plugin.plugin(config),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://offline.invalid"
        ) as consumer,
    ):
        # Cycle 1: native model, uppercase/hex UUID, multi-turn transcript and fixed session.
        response = await consumer.post(
            "/v1/chat/completions",
            headers={SESSION_ID_HEADER: "fixture-fixed-session"},
            json={
                "messages": [
                    {"role": "assistant", "content": "earlier"},
                    {"role": "user", "content": "PRIVATE_PROMPT"},
                ],
                "request_id": RUN_ID.replace("-", "").upper(),
                "caller_context": {"provider_key": "PRIVATE_CREDENTIAL"},
            },
        )
        response.raise_for_status()
        assert sessions.native_requests[-1].request_id == RUN_ID
        assert sessions.native_requests[-1].caller_context == {
            "session_id": "fixture-fixed-session"
        }
        assert (
            sessions.native_requests[-1].input == "assistant: earlier\n\nuser: PRIVATE_PROMPT"
        )
        assert sessions.trace_ids[-1] == UUID(RUN_ID).hex
        print("Usage cycle 1: native serving body UUID reaches real Relay trace context")

        # Cycle 2: no correlation supplied retains the native autogenerated request identity.
        response = await consumer.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "legacy"}]}
        )
        response.raise_for_status()
        assert sessions.native_requests[-1].request_id is None
        assert sessions.trace_ids[-1] is None
        print("Usage cycle 2: absent UUID preserves native request/default trace behavior")

        # Cycle 3: invalid IDs fail before execution; concurrent valid IDs stay separate.
        before = len(sessions.native_requests)
        for invalid in (
            "secret=PRIVATE_CREDENTIAL",
            "0" * 32,
            {"endpoint": "PRIVATE_ENDPOINT"},
        ):
            response = await consumer.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "fixture"}],
                    "request_id": invalid,
                },
            )
            assert response.status_code == 422
            assert response.json() == {"detail": "request_id must be a nonzero UUID"}
        assert len(sessions.native_requests) == before
        responses = await asyncio.gather(
            *[
                consumer.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "fixture"}],
                        "request_id": identity,
                    },
                )
                for identity in (RUN_ID, SECOND_ID)
            ]
        )
        assert all(response.status_code == 200 for response in responses)
        assert set(sessions.trace_ids[-2:]) == {UUID(RUN_ID).hex, UUID(SECOND_ID).hex}
        print("Usage cycle 3: safe invalid-ID rejection and concurrent Relay UUID isolation")
    return dict(zip(sessions.trace_names, sessions.trace_ids, strict=True))


class FixtureReceiver(TraceReceiver):
    def __init__(self, marker: Path) -> None:
        super().__init__(marker)
        self.export_failed = False

    def require_safe_exports(self) -> None:
        assert not self.export_failed, (
            "invocation-only credential bindings leaked into telemetry"
        )

    def Export(self, request, context):
        # Inspect in memory; never persist payloads while testing telemetry safety.
        encoded = request.SerializeToString()
        if any(marker in encoded for marker in (b"PRIVATE_CREDENTIAL", b"PRIVATE_ENDPOINT")):
            self.export_failed = True
            return trace_service_pb2.ExportTraceServiceResponse()
        return super().Export(request, context)


def main() -> None:
    install()
    assert serving._geonemo_invocation_uuid
    with tempfile.TemporaryDirectory(prefix="geonemo-fabric-trace-") as directory:
        root = Path(directory)
        check_entrypoint(root)
        marker = root / "received.json"
        # Prove an unsafe export fails acceptance even when the gRPC worker
        # returns normally. Retain only a boolean; never persist payloads.
        unsafe = trace_service_pb2.ExportTraceServiceRequest()
        unsafe.resource_spans.add().resource.attributes.add(
            key="fixture", value={"string_value": "PRIVATE_CREDENTIAL"}
        )
        negative = FixtureReceiver(root / "unsafe.json")
        negative.Export(unsafe, None)
        assert not (root / "unsafe.json").exists()
        try:
            negative.require_safe_exports()
        except AssertionError:
            pass
        else:
            raise AssertionError("unsafe export passed acceptance")

        receiver = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        observed = FixtureReceiver(marker)
        trace_service_pb2_grpc.add_TraceServiceServicer_to_server(observed, receiver)
        port = receiver.add_insecure_port("127.0.0.1:0")
        assert port
        receiver.start()
        try:
            expected = asyncio.run(check_usage(port))
            observed.require_safe_exports()
            received = json.loads(marker.read_text())
            assert received["exports"] > 0 and received["spans"] > 0
            actual = {span["name"]: span["trace_id"] for span in received["trace_spans"]}
            assert actual.keys() == expected.keys(), received
            for name, identity in expected.items():
                if identity is not None:
                    assert actual[name] == identity, (name, actual, expected)
                else:
                    assert int(actual[name], 16) != 0 and actual[name] not in expected.values()
            assert len(received["trace_ids"]) == 3, received
            assert "PRIVATE_" not in marker.read_text()
            print(json.dumps({"native_relay_otlp": "passed", "receiver": received}))
        finally:
            receiver.stop(0).wait()


if __name__ == "__main__":
    main()
