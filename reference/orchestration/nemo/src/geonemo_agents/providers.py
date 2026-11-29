# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned vision-provider seam used only for bounded imagery inference."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any, Protocol, runtime_checkable

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from .services import MediaAsset


class ProviderError(RuntimeError):
    """A provider response failed the bounded runtime contract."""


@runtime_checkable
class VisionProvider(Protocol):
    """Replaceable seam for host-owned image comparison and ship detection."""

    @property
    def vision_revision(self) -> str: ...

    @property
    def detector_revision(self) -> str: ...

    @property
    def vision_model_alias(self) -> str: ...

    async def compare_images(
        self,
        images: tuple[MediaAsset, MediaAsset],
        *,
        system_prompt: str,
        context: dict[str, Any],
        response_schema: dict[str, Any],
    ) -> dict[str, Any]: ...

    async def detect_ships(
        self,
        images: tuple[MediaAsset, ...],
        *,
        system_prompt: str,
        context: dict[str, Any],
        response_schema: dict[str, Any],
    ) -> dict[str, Any]: ...


class OpenAICompatibleProvider:
    """Minimal OpenAI-compatible client; model aliases and transport are host-owned."""

    provider_revision = "openai-compatible-v1"

    def __init__(
        self,
        base_url: str,
        *,
        token: str,
        vision_model: str,
        timeout_seconds: int,
        client: httpx.AsyncClient | None = None,
        max_response_bytes: int = 1_048_576,
    ) -> None:
        base = base_url.rstrip("/")
        self._endpoint = (
            f"{base}/chat/completions"
            if base.endswith("/v1")
            else f"{base}/v1/chat/completions"
        )
        self._token = token
        self._vision_model = vision_model
        self._timeout = timeout_seconds
        self._client = client
        self._max_response = max_response_bytes

    @property
    def vision_revision(self) -> str:
        return f"{self.provider_revision}:{self._vision_model}"

    @property
    def detector_revision(self) -> str:
        return self.provider_revision

    @property
    def vision_model_alias(self) -> str:
        return self._vision_model

    async def compare_images(
        self,
        images: tuple[MediaAsset, MediaAsset],
        *,
        system_prompt: str,
        context: dict[str, Any],
        response_schema: dict[str, Any],
    ) -> dict[str, Any]:
        return await self._vision_json(system_prompt, context, response_schema, images)

    async def detect_ships(
        self,
        images: tuple[MediaAsset, ...],
        *,
        system_prompt: str,
        context: dict[str, Any],
        response_schema: dict[str, Any],
    ) -> dict[str, Any]:
        return await self._vision_json(system_prompt, context, response_schema, images)

    async def _vision_json(
        self,
        system_prompt: str,
        context: dict[str, Any],
        response_schema: dict[str, Any],
        images: tuple[MediaAsset, ...],
    ) -> dict[str, Any]:
        if not system_prompt or len(system_prompt) > 16_384:
            raise ProviderError("skill provider prompt is outside its bound")
        context_text = json.dumps(context, allow_nan=False, separators=(",", ":"))
        content: list[dict[str, Any]] = [{"type": "text", "text": context_text}]
        content.extend(_image_part(image) for image in images)
        body = await self._post(
            {
                "model": self._vision_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0,
                "max_tokens": 4096,
            }
        )
        try:
            raw = body["choices"][0]["message"]["content"]
            value = json.loads(raw, parse_constant=_reject_json_constant)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError("vision provider returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise ProviderError("vision provider result must be a JSON object")
        try:
            Draft202012Validator.check_schema(response_schema)
            Draft202012Validator(response_schema).validate(value)
        except (SchemaError, ValidationError) as exc:
            raise ProviderError(
                "vision provider result violated the skill response schema"
            ) from exc
        if value.get("protocol_revision") != context.get("protocol_revision"):
            raise ProviderError("vision provider result has the wrong protocol revision")
        return value

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._token}"}
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(
            timeout=self._timeout, follow_redirects=False
        )
        try:
            for attempt in range(3):
                try:
                    response = await client.post(
                        self._endpoint, headers=headers, json=payload, follow_redirects=False
                    )
                    if 300 <= response.status_code < 400:
                        raise ProviderError("provider redirects are not permitted")
                    response.raise_for_status()
                    break
                except (
                    httpx.TimeoutException,
                    httpx.TransportError,
                    httpx.HTTPStatusError,
                ) as exc:
                    transient = not isinstance(
                        exc, httpx.HTTPStatusError
                    ) or exc.response.status_code in {408, 409, 429, 500, 502, 503, 504}
                    if not transient or attempt == 2:
                        raise
                    await asyncio.sleep(0.25 * (2**attempt))
            if len(response.content) > self._max_response:
                raise ProviderError("provider response exceeded its bound")
            body = response.json()
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise ProviderError("provider request failed") from exc
        finally:
            if owns_client:
                await client.aclose()
        if not isinstance(body, dict):
            raise ProviderError("provider response must be a JSON object")
        return body


def _image_part(image: MediaAsset) -> dict[str, Any]:
    if not image.media_type.startswith("image/"):
        raise ProviderError("model-visible media must be a rendered image")
    if len(image.content) > 8 * 1024 * 1024:
        raise ProviderError("model-visible media exceeds 8 MiB")
    encoded = base64.b64encode(image.content).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{image.media_type};base64,{encoded}", "detail": "high"},
    }


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value} is not allowed")
