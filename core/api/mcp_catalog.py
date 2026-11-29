# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded Console access to the inventory exposed by the live MCP process."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException

from .deps import RuntimeDep

MAX_INVENTORY_BYTES = 2 * 1024 * 1024
InventoryFetcher = Callable[[str], dict[str, Any]]


def fetch_mcp_inventory(endpoint: str) -> dict[str, Any]:
    url = f"{endpoint.rstrip('/')}/catalogz"
    try:
        with httpx.Client(timeout=5, follow_redirects=False) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                declared_size = response.headers.get("content-length")
                if declared_size is not None:
                    try:
                        oversized = int(declared_size) > MAX_INVENTORY_BYTES
                    except ValueError as exc:
                        raise RuntimeError("MCP inventory has invalid content length") from exc
                    if oversized:
                        raise RuntimeError("MCP inventory exceeds the response limit")
                content = bytearray()
                for chunk in response.iter_bytes():
                    content.extend(chunk)
                    if len(content) > MAX_INVENTORY_BYTES:
                        raise RuntimeError("MCP inventory exceeds the response limit")
    except (httpx.HTTPError, OSError) as exc:
        raise RuntimeError("MCP inventory is unavailable") from exc
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("MCP inventory is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("MCP inventory is not a JSON object")
    return payload


def create_mcp_catalog_router(*, fetcher: InventoryFetcher = fetch_mcp_inventory) -> APIRouter:
    router = APIRouter(prefix="/v1/console/mcp", tags=["console"])

    @router.get("/catalog", operation_id="getConsoleMcpCatalog", summary="Get console MCP catalog")
    def catalog(runtime: RuntimeDep) -> dict[str, Any]:
        """Returns the tool inventory published by the configured MCP server. Fails with 503 when
        that server cannot be reached or its inventory is unusable.
        """
        try:
            return fetcher(runtime.settings.mcp_endpoint)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return router


router = create_mcp_catalog_router()

__all__ = ["MAX_INVENTORY_BYTES", "create_mcp_catalog_router", "fetch_mcp_inventory", "router"]
