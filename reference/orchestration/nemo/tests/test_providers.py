# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json

import httpx
from conftest import COMPARISON_SCHEMA

from geonemo_agents.providers import OpenAICompatibleProvider
from geonemo_agents.services import MediaAsset


def test_openai_compatible_vision_contract() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "protocol_revision": "geonemo-change-vision/v1",
                                    "answer": "stable",
                                    "observations": [],
                                    "interpretations": [],
                                    "uncertainties": [],
                                    "limitations": [],
                                }
                            )
                        }
                    }
                ]
            },
        )

    async def exercise() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleProvider(
            "https://models.example.test/v1",
            token="scoped-token",
            vision_model="vision-alias",
            timeout_seconds=5,
            client=client,
        )
        image = MediaAsset(
            "eo",
            "record-1",
            b"synthetic-image",
            "image/png",
            "a" * 64,
            "preview.png",
            "source",
            "rgb",
            "2.0",
            "affine_crs",
            {},
        )
        comparison = await provider.compare_images(
            (image, image),
            system_prompt="Exact prompt from the skill.",
            context={
                "protocol_revision": "geonemo-change-vision/v1",
                "question": "What changed?",
                "before_sha256": "a" * 64,
                "after_sha256": "a" * 64,
            },
            response_schema=COMPARISON_SCHEMA,
        )
        assert comparison["answer"] == "stable"
        await client.aclose()

    asyncio.run(exercise())

    assert all(request.url.path == "/v1/chat/completions" for request in requests)
    assert all(
        request.headers["authorization"] == "Bearer scoped-token" for request in requests
    )
    assert b"data:image/png;base64" in requests[0].content
    vision_payload = json.loads(requests[0].content)
    assert vision_payload["messages"][0] == {
        "role": "system",
        "content": "Exact prompt from the skill.",
    }


def test_provider_retries_only_transient_calls_and_never_follows_credential_redirects(
    monkeypatch,
):
    import pytest

    from geonemo_agents.providers import ProviderError

    attempts = []
    status = [429, 503, 200]

    def handler(request):
        attempts.append(request)
        code = status.pop(0)
        return httpx.Response(
            code, json={"ok": True}, headers={"location": "https://attacker.test"}
        )

    async def no_delay(_delay):
        return None

    monkeypatch.setattr("geonemo_agents.providers.asyncio.sleep", no_delay)

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=True
        ) as client:
            provider = OpenAICompatibleProvider(
                "https://gateway.test/v1",
                token="owner-key",
                vision_model="Exact/id",
                timeout_seconds=120,
                client=client,
            )
            assert await provider._post({"model": "Exact/id"}) == {"ok": True}
            assert len(attempts) == 3
            assert all(r.url.host == "gateway.test" for r in attempts)
            status.extend([302])
            with pytest.raises(ProviderError, match="redirect"):
                await provider._post({"model": "Exact/id"})
            assert len(attempts) == 4
            status.extend([401])
            with pytest.raises(ProviderError, match="request failed"):
                await provider._post({"model": "Exact/id"})
            assert len(attempts) == 5

    asyncio.run(exercise())
