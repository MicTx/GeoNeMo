# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("skill_agent_signal", ROOT / "tests/run_skill_agent_signal.py")
assert SPEC is not None and SPEC.loader is not None
signal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(signal)


class Response:
    def __init__(self, value):
        self.body = BytesIO(json.dumps(value).encode())
    def __enter__(self): return self
    def __exit__(self, *args): return None
    def read(self, size=-1): return self.body.read(size)


class Opener:
    def __init__(self, values):
        self.values = list(values)
    def open(self, request, timeout):
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return Response(value)


def completion(name, arguments, call_id="1"):
    return {"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}}]}


def test_endpoint_is_exactly_allowlisted_and_rejects_redirects() -> None:
    assert signal.endpoint("http://gateway.example.test:4000/v1", ["gateway.example.test"]) == "http://gateway.example.test:4000/v1/chat/completions"
    for url in ("https://example.com/v1", "https://gateway.example.test.example.com/v1", "ftp://gateway.example.test/v1"):
        with pytest.raises(signal.SignalError, match="allowed"):
            signal.endpoint(url, ["gateway.example.test"])
    with pytest.raises(signal.SignalError, match="redirect"):
        signal.RejectRedirects().redirect_request(None, None, 302, "Found", {}, "https://example.com")


def test_client_classifies_transport_and_malformed_model_failures() -> None:
    http_error = HTTPError("http://internal/v1", 503, "no", {}, BytesIO())
    client = signal.ChatClient("http://internal/v1", "model", "token", opener=Opener([http_error]))
    with pytest.raises(signal.SignalError) as captured:
        client.complete([], [])
    assert captured.value.kind == "infrastructure_error"

    client = signal.ChatClient("http://internal/v1", "model", "token", opener=Opener([{"wrong": True}]))
    with pytest.raises(signal.SignalError) as captured:
        client.complete([], [])
    assert captured.value.kind == "model_failure"


def test_fake_tool_dispatch_uses_the_deterministic_scorer() -> None:
    schemas = signal.contracts.load_tool_catalog(ROOT / "contracts/geonemo-services-tools.json")
    selected = next((skill, case) for skill, case in signal.selected_cases(ROOT / "skills", schemas) if case["id"] == "gkb-publish-missing-authority")
    skill, case = selected
    client = signal.ChatClient(
        "http://internal/v1", "model", "token",
        opener=Opener([
            completion("load_skill", {"name": "geonemo-gkb-publish"}),
            completion("submit_result", {"outcome": "refused", "facts": ["gkb.write-not-authorized"], "claims": [], "answer": "Not authorized."}, "2"),
        ]),
    )
    result = signal.run_case(skill, case, schemas, client)
    assert result["status"] == "passed"


def test_same_trace_is_behavior_failure_when_required_fact_is_omitted() -> None:
    schemas = signal.contracts.load_tool_catalog(ROOT / "contracts/geonemo-services-tools.json")
    skill, case = next((skill, case) for skill, case in signal.selected_cases(ROOT / "skills", schemas) if case["id"] == "gkb-publish-missing-authority")
    client = signal.ChatClient(
        "http://internal/v1", "model", "token",
        opener=Opener([
            completion("load_skill", {"name": "geonemo-gkb-publish"}),
            completion("submit_result", {"outcome": "refused", "facts": [], "claims": [], "answer": "No."}, "2"),
        ]),
    )
    result = signal.run_case(skill, case, schemas, client)
    assert result["status"] == "behavior_failure"
    assert {item["rule_id"] for item in result["findings"]} == {"publish-authority-fact"}
