# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Sentinel pack's server settings: the on-demand L1B ortho service."""

from __future__ import annotations

from typing import ClassVar
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator


class SentinelL1bSettings(BaseModel):
    """Where the API reaches the L1B ortho service (``cugeo-pipeline ortho-service``).

    Core composes these fields into its Settings (``PartRegistry.add_settings``), so
    they read the same ``GEONEMO_`` environment variables. Without an endpoint the
    ``l1b-ortho`` media routes answer 404.
    """

    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {}

    l1b_ortho_endpoint: str | None = Field(
        default=None,
        description=(
            "Origin URL of the L1B ortho service. Unset, the l1b-ortho media routes answer 404."
        ),
    )
    l1b_ortho_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        le=600,
        description="Seconds to wait for the L1B ortho service to answer (up to 600).",
    )

    @field_validator("l1b_ortho_endpoint")
    @classmethod
    def private_origin(cls, value: str | None) -> str | None:
        if not value:
            return None
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("the L1B ortho endpoint must be a credential-free HTTP(S) origin")
        return value.rstrip("/")
