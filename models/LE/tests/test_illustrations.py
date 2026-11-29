# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import xml.etree.ElementTree as ET

import torch

from little_engine_core.illustrations import FIGURES, receptive_field_growth, window_sweep
from little_engine_core.illustrations.fields import (
    attention_receptive_fields, bounding_box, conv_receptive_fields, sta_connectivity,
)


def test_figures_are_well_formed_svg():
    for figure in FIGURES.values():
        for dark in (None, False, True):
            root = ET.fromstring(figure(dark=dark))
            assert root.tag.endswith('svg')
    ET.fromstring(window_sweep(t=3.0, dark=True))


def test_animated_figure_freezes_without_keyframes():
    assert '@keyframes' in window_sweep()
    assert '@keyframes' not in window_sweep(t=0.0)


def test_sta_connectivity_matches_clamped_tile_windows():
    connectivity = sta_connectivity((16, 16), (4, 4), (3, 3))
    # Query token (1, 13) lies in tile (0, 3): its window clamps to tiles x 0..2, y 1..3.
    box = bounding_box(connectivity[13 * 16 + 1].view(16, 16))
    assert (box.x0, box.x1, box.y0, box.y1) == (0, 12, 4, 16)


def test_receptive_fields_grow_by_window_per_layer():
    connectivity = sta_connectivity((32, 32), (4, 4), (3, 3))
    fields = attention_receptive_fields(connectivity, 14 * 32 + 13, 4)
    assert [bool(field.all()) for field in fields] == [False, False, False, True]
    conv = conv_receptive_fields((32, 32), (13, 14), 3, 6)
    assert [int(field.sum()) for field in conv] == [9, 25, 49, 81, 121, 169]
    assert torch.equal(conv[0], conv[0] & conv[1])


def test_growth_figure_rejects_unshaded_depth():
    try:
        receptive_field_growth(layers=7)
    except ValueError:
        return
    raise AssertionError('expected ValueError')


def test_motion_interpolates_and_holds():
    from little_engine_core.illustrations.svg import Motion

    motion = Motion(10.0, ((2.0, {'x': 0.0, 'o': 0.0}), (4.0, {'x': 8.0, 'o': 1.0}), (6.0, {'s': 2.0})))
    pick = lambda state: {key: state[key] for key in 'xyso'}
    assert pick(motion.at(1.0)) == {'x': 0.0, 'y': 0.0, 's': 1.0, 'o': 0.0}
    assert motion.at(3.0)['x'] == 4.0
    assert pick(motion.at(5.0)) == {'x': 8.0, 'y': 0.0, 's': 1.5, 'o': 1.0}
    assert motion.at(12.0) == motion.at(2.0)


def test_cait_readout_uses_mask_readout_positions():
    from little_engine_core.illustrations.readout import ReadoutGeometry, _steps

    geo = ReadoutGeometry()
    connectivity = sta_connectivity(
        (12, 12), (2, 2), (4, 4), (2, 2), w=2, readout_w_start=1, readout_tokens_per_window=1,
    )
    occupied = connectivity.any(0).view(12, 12, 2)[..., 1]
    assert sorted(map(tuple, occupied.nonzero().tolist())) == [(y, x) for y in (0, 4, 8) for x in (0, 4, 8)]
    steps = _steps(geo, connectivity)
    assert len(steps) == 9
    # The centre cell's window: tiles 1..4 on both axes, i.e. tokens 2..9.
    centre = bounding_box(steps[4].reads[..., 0])
    assert (centre.x0, centre.x1, centre.y0, centre.y1) == (2, 10, 2, 10)


def test_discrete_motion_holds_until_next_key():
    from little_engine_core.illustrations.svg import Motion

    motion = Motion(10.0, ((0.0, {'x': 0.0}), (2.0, {'x': 5.0}), (4.0, {'x': 9.0})), discrete=True)
    assert motion.at(1.9)['x'] == 0.0
    assert motion.at(2.0)['x'] == 5.0
    assert motion.at(3.9)['x'] == 5.0
    assert motion.at(8.0)['x'] == 9.0
