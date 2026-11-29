# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Neutral authoritative catalog result types."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SearchHit:
    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class FacetValue:
    value: str | int
    count: int
