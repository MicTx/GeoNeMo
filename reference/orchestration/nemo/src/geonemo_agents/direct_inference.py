# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure the locked Fabric chat factory without another model transport."""

from __future__ import annotations

import os
from typing import Any


def install() -> None:
    try:
        from nemo_fabric_adapters.deepagents import adapter
    except ImportError:
        # Source-only MCP installations do not carry the native harness.
        return
    if getattr(adapter, "_geonemo_direct_inference", False):
        return
    original = adapter.build_chat_model

    def build_chat_model(model_config: Any) -> tuple[Any, str, str | None]:
        if not os.environ.get("GEONEMO_MODEL_TIMEOUT_SECONDS"):
            return original(model_config)
        if model_config.provider not in adapter.OPENAI_COMPATIBLE_PROVIDERS:
            return original(model_config)
        import httpx
        from langchain_openai import ChatOpenAI

        timeout = float(os.environ["GEONEMO_MODEL_TIMEOUT_SECONDS"])
        retries = int(os.environ.get("GEONEMO_MODEL_MAX_RETRIES", "2"))
        if timeout != 120 or retries != 2:
            raise ValueError("Unsupported hosted model transport policy")
        if not model_config.base_url:
            raise ValueError("Hosted inference requires an explicit gateway destination")
        options = {
            "model": model_config.model,
            "api_key": os.environ[adapter.resolve_api_key_env(model_config)],
            "base_url": model_config.base_url,
            "timeout": timeout,
            "max_retries": retries,
            "http_client": httpx.Client(timeout=timeout, follow_redirects=False),
            "http_async_client": httpx.AsyncClient(timeout=timeout, follow_redirects=False),
        }
        if model_config.temperature is not None:
            options["temperature"] = model_config.temperature
        return ChatOpenAI(**options), model_config.model, model_config.base_url

    adapter.build_chat_model = build_chat_model
    adapter._geonemo_direct_inference = True
