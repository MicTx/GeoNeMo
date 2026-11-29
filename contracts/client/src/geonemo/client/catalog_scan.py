# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative bounded keyset traversal, independent of ranked search."""

from typing import Any

from pydantic import Field, field_validator

from ._models import WireModel
from .catalog import CatalogRecord


class CatalogScanRequest(WireModel):
    """Request for one page of a full scan of a catalog collection, optionally limited by exact
    metadata filters.

    Supported filters are ``sensor``, ``platform``, ``instrument``, ``product`` and ``modality``.
    """

    collection: str = Field(min_length=1, max_length=128)
    cursor: str | None = Field(default=None, min_length=1, max_length=5500)
    limit: int = Field(default=50, ge=1, le=100)
    filters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("filters")
    @classmethod
    def exact_filters(cls, value):
        """Allow only the supported filter names with non-empty string values of at most 128
        characters.
        """
        if set(value) - {"sensor", "platform", "instrument", "product", "modality"} or any(
            not isinstance(v, str) or not v or len(v) > 128 for v in value.values()
        ):
            raise ValueError("scan supports bounded exact metadata selectors")
        return value


class CatalogScanResponse(WireModel):
    """A page of catalog records and the cursor for the next page, or ``None`` at the end."""

    items: list[CatalogRecord]
    next_cursor: str | None
