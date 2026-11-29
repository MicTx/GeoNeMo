# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-controlled read budgets for synchronous report rendering and its canary."""

from __future__ import annotations

import math
import os

RENDER_TIMEOUT_ENV = "GEONEMO_MCP_RENDER_TIMEOUT_SECONDS"
DEFAULT_RENDER_TIMEOUT_SECONDS = 600.0
MAX_RENDER_TIMEOUT_SECONDS = 3600.0
CANARY_TIMEOUT_MARGIN_SECONDS = 30.0


def render_read_timeout_seconds() -> float:
    """Allow a cold render without making ordinary tool requests wait longer."""
    message = f"{RENDER_TIMEOUT_ENV} must be positive, finite, and at most 3600 seconds"
    try:
        value = float(os.environ.get(RENDER_TIMEOUT_ENV, str(DEFAULT_RENDER_TIMEOUT_SECONDS)))
    except ValueError:
        raise ValueError(message) from None
    if not math.isfinite(value) or not 0 < value <= MAX_RENDER_TIMEOUT_SECONDS:
        raise ValueError(message)
    return value


def canary_read_timeout_seconds() -> float:
    """Wait beyond the inner API read budget so MCP can return its result or error."""
    return max(300.0, render_read_timeout_seconds() + CANARY_TIMEOUT_MARGIN_SECONDS)
