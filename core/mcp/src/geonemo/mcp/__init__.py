# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified MCP resource catalog and Services tool adapter."""

from __future__ import annotations

from typing import Any

__all__ = ["TOOL_NAMES", "create_server"]


def __getattr__(name: str) -> Any:
    # Resolved on first use: the server's catalog loads the tool families when it is
    # imported, and a family in a part imports ``geonemo.mcp.families``, which must not
    # import the server first (#99).
    if name in __all__:
        from . import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
