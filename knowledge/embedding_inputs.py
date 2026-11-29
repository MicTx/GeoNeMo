# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor inputs that encoders consume and input types produce.

A sensor pack registers an input type (``PartRegistry.add_input_type``) that prepares
these chips; a model pack supplies the ``ChipRecipe`` it needs. Neither imports the other.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from affine import Affine
from pyproj import CRS


@dataclass(frozen=True)
class ChipGrid:
    """Explicit fixed grid that can be reused across acquisitions."""

    crs: str
    transform: Affine

    def __post_init__(self) -> None:
        crs = CRS.from_user_input(self.crs)
        if not crs.is_projected or any(axis.unit_name != "metre" for axis in crs.axis_info):
            raise ValueError("chip grid must use a projected CRS in meters")
        if not all(math.isfinite(v) for v in self.transform):
            raise ValueError("chip transform must be finite")
        if self.transform.a != 10 or self.transform.e != -10:
            raise ValueError("chip grid must have 10 m pixels")
        if self.transform.b != 0 or self.transform.d != 0:
            raise ValueError("chip grid must be north-up")


@dataclass(frozen=True)
class ChipRecipe:
    """What a model reads from a multispectral input type."""

    bands: tuple[str, ...]
    size: int
    space_id: str
    encode_time: Callable[[datetime], np.ndarray]
    encode_location: Callable[[float, float], np.ndarray]


@dataclass(frozen=True)
class PreparedChip:
    pixels: np.ndarray
    time: np.ndarray
    latlon: np.ndarray
    provenance: dict[str, Any]
