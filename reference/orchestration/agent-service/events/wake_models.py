# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wake state of the reference orchestration's agent instances.

Split from ``events/models.py``, whose source events and origins are the toolkit's event
feeds; wakes belong to the agent service.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from geonemo.client.source_events import now
from geonemo.reference.orchestration.agent_service.client.event_wakes import WakePolicy

__all__ = ["WaitingState", "Wake", "WakePolicy"]


class Wake(BaseModel):
    workflow_execution_id: str | None = None
    id: str
    generation: int
    cause: str
    event_ids: list[str] = Field(default_factory=list)
    ancestry: list[str] = Field(default_factory=list)
    deadline: datetime
    outcome: str = "pending"
    execution_id: str | None = None
    execution_epoch: int | None = None
    created_at: datetime = Field(default_factory=now)
    completed_at: datetime | None = None


class WaitingState(BaseModel):
    initialized: bool = False
    policy: WakePolicy = Field(default_factory=WakePolicy)
    status: str = "idle"
    sleep_reason: str | None = None
    sleeping_since: datetime | None = None
    generation: int = 0
    completed_generation: int = 0
    pending: Wake | None = None
    active: Wake | None = None
    last_outcome: str | None = None
    operator_required: bool = False
    next_interval_at: datetime | None = None
    timer_fired_at: datetime | None = None
