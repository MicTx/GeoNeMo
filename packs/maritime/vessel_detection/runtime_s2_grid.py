# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scene bounds shared by the prepared-band loader and pinned prediction graph."""

from __future__ import annotations

from typing import Any


def projection_pixel_bounds(reference: Any) -> tuple[int, int, int, int]:
    left = int(reference.transform.c / reference.transform.a)
    top = int(reference.transform.f / reference.transform.e)
    return left, top, left + reference.width, top + reference.height


def padded_scene_bounds(bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    # The pinned upstream pipeline pads absolute projection pixels to multiples
    # of four. Preserve this even when the raster origin is negative/non-zero.
    return (
        (bounds[0] // 4) * 4,
        (bounds[1] // 4) * 4,
        ((bounds[2] + 3) // 4) * 4,
        ((bounds[3] + 3) // 4) * 4,
    )
