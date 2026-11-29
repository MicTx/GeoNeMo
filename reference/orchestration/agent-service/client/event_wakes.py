# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owner-controlled persistent-agent event wake policy."""

from datetime import datetime
from typing import Any

from pydantic import Field, field_validator

from geonemo.client._models import WireModel


class WakePolicy(WireModel):
    catalog_changes: bool = False
    gkb_project_changes: bool = False
    debounce_seconds: int = Field(default=60, ge=1, le=3600)
    wake_at: datetime | None = None
    interval_seconds: int | None = Field(default=None, ge=60, le=31_536_000)

    @field_validator("wake_at")
    @classmethod
    def aware_timer(cls, value):
        if value is not None and value.tzinfo is None:
            raise ValueError("wake_at must include a timezone")
        return value

    @property
    def enabled(self):
        return bool(
            self.catalog_changes
            or self.gkb_project_changes
            or self.wake_at
            or self.interval_seconds
        )


class WakeRecord(WireModel):
    id: str
    generation: int
    cause: str
    event_ids: list[str] = Field(default_factory=list)
    ancestry: list[str] = Field(default_factory=list)
    deadline: datetime
    outcome: str = "pending"
    execution_id: str | None = None
    execution_epoch: int | None = None
    created_at: datetime
    completed_at: datetime | None = None


class WakeHistoryPage(WireModel):
    items: list[WakeRecord]
    total: int
    limit: int
    offset: int


class WakeDeliveryPage(WireModel):
    items: list[dict[str, Any]]
    total: int
    limit: int
    offset: int
