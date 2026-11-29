# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contract for the locked native Fabric model configuration."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from geonemo_agents.direct_inference import install


def test_native_chat_model_keeps_exact_id_keys_settings_and_redirect_policy(monkeypatch):
    adapter = SimpleNamespace(
        OPENAI_COMPATIBLE_PROVIDERS={"openai-compatible"},
        build_chat_model=lambda cfg: ("original", cfg.model, cfg.base_url),
        resolve_api_key_env=lambda cfg: "NVIDIA_API_KEY",
    )
    root = ModuleType("nemo_fabric_adapters")
    package = ModuleType("nemo_fabric_adapters.deepagents")
    package.adapter = adapter
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters", root)
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters.deepagents", package)
    options = {}
    native = ModuleType("langchain_openai")
    native.ChatOpenAI = lambda **kwargs: options.update(kwargs) or options
    monkeypatch.setitem(sys.modules, "langchain_openai", native)
    monkeypatch.setenv("GEONEMO_MODEL_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("GEONEMO_MODEL_MAX_RETRIES", "2")
    monkeypatch.setenv("NVIDIA_API_KEY", "owner-secret")
    install()
    _model, name, destination = adapter.build_chat_model(
        SimpleNamespace(
            provider="openai-compatible",
            model="Exact/Model",
            base_url="https://third-gateway.test/v1",
            temperature=0.3,
        )
    )
    assert name == options["model"] == "Exact/Model"
    assert destination == options["base_url"] == "https://third-gateway.test/v1"
    assert options["api_key"] == "owner-secret"
    assert options["temperature"] == 0.3
    assert options["timeout"] == 120 and options["max_retries"] == 2
    assert not options["http_client"].follow_redirects
    assert not options["http_async_client"].follow_redirects
    options["http_client"].close()
    monkeypatch.setenv("GEONEMO_MODEL_MAX_RETRIES", "3")
    with pytest.raises(ValueError, match="policy"):
        adapter.build_chat_model(
            SimpleNamespace(
                provider="openai-compatible",
                model="id",
                base_url="https://test",
                temperature=None,
            )
        )


@pytest.mark.native_runtime
def test_native_transport_preserves_tools_images_history_streaming_and_request_retries(
    monkeypatch,
):
    import json

    import httpx
    from langchain_core.messages import HumanMessage, SystemMessage
    from nemo_fabric_adapters.deepagents import adapter

    requests = []
    failures = [429, 503]

    def handler(request):
        requests.append(request)
        payload = json.loads(request.content)
        if failures:
            return httpx.Response(
                failures.pop(0), json={"error": {"message": "transient", "type": "rate_limit"}}
            )
        if payload.get("stream"):
            chunks = [
                {
                    "id": "fixture",
                    "object": "chat.completion.chunk",
                    "model": "Exact/model",
                    "choices": [
                        {"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}
                    ],
                },
                {
                    "id": "fixture",
                    "object": "chat.completion.chunk",
                    "model": "Exact/model",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
            stream = (
                "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, text=stream
            )
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "model": "Exact/model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call",
                                    "type": "function",
                                    "function": {"name": "lookup", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            },
        )

    class FixtureClient(httpx.Client):
        def __init__(self, **kwargs):
            super().__init__(transport=httpx.MockTransport(handler), **kwargs)

    class FixtureAsyncClient(httpx.AsyncClient):
        def __init__(self, **kwargs):
            super().__init__(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", FixtureClient)
    monkeypatch.setattr(httpx, "AsyncClient", FixtureAsyncClient)
    monkeypatch.setenv("GEONEMO_MODEL_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("GEONEMO_MODEL_MAX_RETRIES", "2")
    monkeypatch.setenv("NVIDIA_API_KEY", "private-owner-key")
    install()
    model, _, _ = adapter.build_chat_model(
        SimpleNamespace(
            provider="openai-compatible",
            model="Exact/model",
            base_url="https://gateway.test/v1",
            api_key_env="NVIDIA_API_KEY",
            temperature=0.3,
        )
    )
    messages = [
        SystemMessage("Preserve conversation history"),
        HumanMessage(
            content=[
                {"type": "text", "text": "Inspect"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
            ]
        ),
    ]
    response = model.bind_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "fixture",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    ).invoke(messages)
    assert response.tool_calls[0]["name"] == "lookup"
    assert len(requests) == 3
    payload = json.loads(requests[-1].content)
    assert payload["model"] == "Exact/model" and payload["temperature"] == 0.3
    assert payload["messages"][0]["content"] == "Preserve conversation history"
    assert payload["messages"][1]["content"][1]["type"] == "image_url"
    assert requests[0].content == requests[1].content == requests[2].content
    assert all(r.headers["authorization"] == "Bearer private-owner-key" for r in requests)
    assert "".join(chunk.content for chunk in model.stream([HumanMessage("stream")])) == "Hello"
    model.http_client.close()
