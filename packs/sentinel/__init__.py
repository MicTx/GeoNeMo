# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local Sentinel-1 and Sentinel-2 collection utilities."""

from __future__ import annotations

from typing import Any

__all__ = ["SentinelSettings"]


def __getattr__(name: str) -> Any:
    # Loaded on first use: the Sentinel client (``client/``) also runs in the vessel worker
    # images and light client installs, which have no server settings library.
    if name == "SentinelSettings":
        from .settings import SentinelSettings

        return SentinelSettings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
