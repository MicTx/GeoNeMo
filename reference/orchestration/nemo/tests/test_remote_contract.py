# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise public conversation/run HTTP and SSE without a hosted agent."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from geonemo_agents.remote import ServicesError, invoke_remote


@contextmanager
def services_fixture(mode):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send(self, value, status=200, *, sse=False):
            content = value.encode() if sse else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("content-type", "text/event-stream" if sse else "application/json")
            self.send_header("content-length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            calls.append(("GET", self.path))
            assert self.headers["authorization"] == "Bearer fixture"
            if self.path == "/v1/agents":
                self.send({"items": [{"name": "observer", "id": "agent"}]})
            elif self.path.startswith("/events?"):
                if mode == "fallback":
                    self.send({"detail": "unavailable"}, 503)
                else:
                    self.send('event: run.succeeded\ndata: {"run_id":"run"}\n\n', sse=True)
            elif self.path == "/v1/runs/run":
                self.send(
                    {
                        "id": "run",
                        "status": "failed" if mode == "failed" else "succeeded",
                        "output_message_id": "output",
                    }
                )
            elif self.path == "/v1/conversations/conversation":
                self.send(
                    {
                        "messages": [
                            {
                                "id": "output",
                                "role": "assistant",
                                "content": "Observed fixture evidence.",
                            }
                        ]
                    }
                )
            else:
                self.send({}, 404)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
            calls.append(("POST", self.path))
            if self.path == "/v1/conversations":
                assert payload["deployment_id"] == "owned-deployment"
                assert payload["agent_id"] == "agent" and payload["project_id"] == "project"
                self.send({"id": "conversation"})
            else:
                assert self.path == "/v1/conversations/conversation/runs"
                assert payload == {"message": "inspect"}
                self.send({"id": "run", "events_url": "/events"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("mode", ["stream", "fallback", "failed"])
def test_remote_run_uses_owned_deployment_and_observes_terminal_state(mode, capsys):
    with services_fixture(mode) as (origin, calls):
        arguments = dict(
            services_url=origin,
            agent_name="observer",
            message="inspect",
            project_id="project",
            deployment_id="owned-deployment",
            token="fixture",
            timeout_seconds=5,
        )
        if mode == "failed":
            with pytest.raises(ServicesError, match="status failed"):
                invoke_remote(**arguments)
        else:
            assert invoke_remote(**arguments) == "conversation"
            assert "Observed fixture evidence." in capsys.readouterr().out
        assert ("GET", "/v1/runs/run") in calls
        assert ("GET", "/v1/conversations/conversation") in calls


def test_remote_new_conversation_requires_explicit_deployment():
    with services_fixture("stream") as (origin, calls):
        with pytest.raises(ServicesError, match="owned deployment"):
            invoke_remote(
                services_url=origin,
                agent_name="observer",
                message="inspect",
                project_id="project",
                token="fixture",
                timeout_seconds=5,
            )
        assert not any(method == "POST" for method, _ in calls)
