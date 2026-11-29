# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pass injected secrets only to the packaged GeoNemo stdio bridge."""

from __future__ import annotations

import os
from typing import Any


def install() -> None:
    try:
        from nemo_fabric_adapters.deepagents import adapter
    except ImportError:
        return
    if getattr(adapter, "_geonemo_mcp_credentials", False):
        return
    original = adapter._mcp_connection

    def connection(name: str, spec: Any) -> dict[str, Any]:
        result = original(name, spec)
        if result.get("transport") == "stdio" and result.get("command") == "geonemo-tools":
            # MCP's default subprocess environment deliberately excludes secrets.
            # Bind only these injected values at the in-memory launch boundary;
            # never mutate the config, serialize values, or inherit ambient env.
            environment = dict(result.get("env") or {})
            for key in ("GEONEMO_SERVICES_TOKEN", "NVIDIA_API_KEY"):
                if value := os.environ.get(key):
                    environment[key] = value
            result = {**result, "env": environment}
        return result

    adapter._mcp_connection = connection
    adapter._geonemo_mcp_credentials = True
