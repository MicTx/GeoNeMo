# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from geonemo.packs.maritime.vessel_detection.runtime_inference import S1_TILE_SIZE, S1_TILE_STEP
from geonemo.packs.maritime.vessel_detection.runtime_s1_reference import reference_regions


@pytest.mark.parametrize("height,width", [(16743, 25217), (8192, 8192), (12345, 23456)])
def test_reference_regions_cover_native_edges_and_both_overlap_directions(height, width):
    regions = reference_regions(height, width)
    assert regions[0][:2] == (0, 0)
    assert regions[-1][0] + regions[-1][2] == height
    assert regions[-1][1] + regions[-1][3] == width
    assert any(h > S1_TILE_SIZE for _, _, h, _ in regions)
    assert any(w > S1_TILE_SIZE for _, _, _, w in regions)
    for row, column, h, w in regions:
        assert 0 <= row <= height - h and 0 <= column <= width - w
        assert h * w <= 2048 * 8192  # bounded GPU comparison, never the whole scene
        for length in (h, w):
            assert length % S1_TILE_SIZE == 0
            ends = [
                start + S1_TILE_SIZE for start in range(0, length - S1_TILE_SIZE + 1, S1_TILE_STEP)
            ]
            assert ends[-1] == length  # no zero-denominator strip in upstream TileMerger
            assert all(b - a <= S1_TILE_SIZE for a, b in zip(ends, ends[1:], strict=False))


@pytest.mark.parametrize("height,width", [(2048, 4096), (8191, 25217), (16743, 8191)])
def test_reference_regions_reject_scenes_too_small_for_both_overlap_directions(height, width):
    with pytest.raises(ValueError, match="fully covered overlap"):
        reference_regions(height, width)
