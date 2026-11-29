# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tools' settings: the tools database and the GPU admission pool.

Core composes these fields into its Settings (``PartRegistry.add_settings``), so they read
the same ``GEONEMO_`` environment variables as before (decision P131).
"""

from __future__ import annotations

import json
from typing import ClassVar

from pydantic import BaseModel, Field, SecretStr, field_validator


class ToolsSettings(BaseModel):
    """Async tool runs and retrieval state in the tools database, and GPU time sharing."""

    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {}

    tools_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_tools_runtime@postgres:5432/geonemo_tools"),
        description=(
            "Connection URL of the tools database (tool runs and retrieval state), used at "
            "runtime. Secret."
        ),
    )
    tools_migration_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_tools_migrator@postgres:5432/geonemo_tools"),
        description=(
            "Connection URL of the tools database for schema migrations, a login with schema "
            "rights. Secret."
        ),
    )
    # Empty preserves existing installations until an operator selects a launch pool.
    gpu_pool_uuids: str = Field(
        default="",
        description=(
            "JSON list of the physical GPU UUIDs (GPU-...) that GPU time sharing may use. "
            "Empty disables the pool."
        ),
    )

    @field_validator("gpu_pool_uuids")
    @classmethod
    def validate_gpu_pool(cls, value):
        if not value.strip():
            return ""
        rows = json.loads(value)
        if (
            not isinstance(rows, list)
            or len(rows) > 64
            or any(not isinstance(uuid, str) or not uuid.startswith("GPU-") for uuid in rows)
            or len(rows) != len(set(rows))
        ):
            raise ValueError("GPU pool must be a JSON list of unique physical GPU UUIDs")
        return value

    def resolve_tools_database_url(self) -> str:
        return self.tools_database_url.get_secret_value()

    def resolve_tools_migration_database_url(self) -> str:
        return self.tools_migration_database_url.get_secret_value()
