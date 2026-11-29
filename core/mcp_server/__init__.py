# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The old name of :mod:`geonemo.mcp`, the separately packaged MCP server.

Kept for one release, like the other old import names (decision P3); it is removed with
them. Each submodule is the ``geonemo.mcp`` module object. New code imports
``geonemo.mcp``.
"""

from geonemo.mcp import TOOL_NAMES, create_server

__all__ = ["TOOL_NAMES", "create_server"]
