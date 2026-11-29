# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clay's Sentinel-2 input: its chip recipe for the registered ``sentinel2`` input type.

The Sentinel pack provides that input type through the part registry, so Clay does not
import the Sentinel pack.
"""

from __future__ import annotations

from typing import Any

from geonemo.core.parts import environment_parts
from geonemo.knowledge.embedding_inputs import ChipGrid, ChipRecipe, PreparedChip

from .profile import BANDS, SIZE, SPACE_ID, encode_location, encode_time

CLAY_CHIPS = ChipRecipe(
    bands=BANDS,
    size=SIZE,
    space_id=SPACE_ID,
    encode_time=encode_time,
    encode_location=encode_location,
)

__all__ = ["CLAY_CHIPS", "ChipGrid", "PreparedChip", "center_grid", "prepare_chip"]


def _sentinel2(parts: Any = None) -> Any:
    input_types = (parts or environment_parts()).input_types
    if "sentinel2" not in input_types:
        raise ValueError("Clay's chips need the sentinel2 input type from the Sentinel pack")
    return input_types["sentinel2"]()


def center_grid(manifest: Any, *, parts: Any = None) -> ChipGrid:
    """One native-grid center chip of Clay's size (``parts``: the runtime's registry)."""
    return _sentinel2(parts).center_grid(manifest, SIZE)


def prepare_chip(manifest: Any, grid: ChipGrid, *, parts: Any = None) -> PreparedChip:
    """Read Clay's bands from one L2A window (``parts``: the runtime's registry)."""
    return _sentinel2(parts).prepare_chip(manifest, grid, CLAY_CHIPS)
