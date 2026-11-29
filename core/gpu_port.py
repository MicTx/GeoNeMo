# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core's GPU admission port (decision P48).

Embedding hosting admits GPU work through it without importing tools. Tools' GPU control
client implements ``GpuAdmission``, raises ``GpuUnavailable``, and the runtime attaches it.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import Any, Protocol


class GpuUnavailable(RuntimeError):
    """The selected device cannot admit new work."""


class GpuAdmission(Protocol):
    def admission(
        self, device: str | None = None, *, metadata: Mapping[str, Any] | None = None
    ) -> AbstractContextManager[Any]: ...


__all__ = ["GpuAdmission", "GpuUnavailable"]
