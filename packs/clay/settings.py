# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Clay model pack's settings."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, Field


class ClaySettings(BaseModel):
    """Locally hosted Clay and its GPU.

    Core composes these fields into its Settings (``PartRegistry.add_settings``), so
    they read the same ``GEONEMO_`` environment variables and configuration file keys.
    """

    # (configuration file section, key) -> field name
    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {}

    clay_enabled: bool = Field(
        default=False, description="Whether the locally hosted Clay embedding model is enabled."
    )
    clay_gpu_uuid: str = Field(
        default="", description="UUID of the physical GPU (GPU-...) that serves Clay."
    )
