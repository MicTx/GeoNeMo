# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from geonemo.core.api.mcp_catalog import create_mcp_catalog_router


def _endpoint(router):
    return next(route.endpoint for route in router.routes if route.path.endswith("/catalog"))


def test_console_catalog_proxies_the_live_mcp_inventory() -> None:
    seen: list[str] = []
    payload = {"status": "ready", "resources": [], "resource_templates": [], "tools": []}
    router = create_mcp_catalog_router(fetcher=lambda endpoint: seen.append(endpoint) or payload)
    runtime = SimpleNamespace(settings=SimpleNamespace(mcp_endpoint="http://mcp:8200"))

    assert _endpoint(router)(runtime) == payload
    assert seen == ["http://mcp:8200"]


def test_console_catalog_reports_a_bounded_unavailable_error() -> None:
    def unavailable(_endpoint: str):
        raise RuntimeError("MCP inventory is unavailable")

    router = create_mcp_catalog_router(fetcher=unavailable)
    runtime = SimpleNamespace(settings=SimpleNamespace(mcp_endpoint="http://secret-host:8200"))

    with pytest.raises(HTTPException) as caught:
        _endpoint(router)(runtime)
    assert caught.value.status_code == 503
    assert caught.value.detail == "MCP inventory is unavailable"
    assert "secret-host" not in caught.value.detail
