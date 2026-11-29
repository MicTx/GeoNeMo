# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vanilla ViT with a CLS token, animated on the same floor as the readout figures.

Storyboard, one loop:

1. A learned CLS token joins the image token grid, beside it in the same plane.
2. Dense self-attention layers: the CLS token and every grid token form one
   query group, and that group is also the context; the window is everything.
3. Drop the grid; the CLS token feeds the classifier head.

Compare ``readout.cait_readout``: there the CLS token only joins at the end,
beside a small readout grid pooled by STA.
"""

from .figures import FIG_W, PAD_X, _lines
from .projection import Oblique
from .stage import add_defs, captions, classifier_head, cls_chip, drop_keys, visible
from .svg import Figure, Motion


__all__ = ['vit_cls']

CANVAS, CELL = 12, 30.0

# Timeline (seconds). Each beat's caption spans its interval.
PERIOD = 23.4
BEATS = (
    (0.0, 1.6, 'The image token grid: one token per image patch.'),
    (1.6, 3.8, '1 · Add a learned CLS token beside the grid.'),
    (3.8, 12.6, '2 · Dense self-attention layers: every token, CLS included, reads every token.'),
    (12.6, 20.8, '3 · Drop the grid; the CLS token feeds the classifier head.'),
)
CLS_IN = (1.9, 3.1)
LAYERS = ((4.2, 7.4), (8.8, 12.0))  # attention pulses; the CLS token updates at each end
DROP = (12.8, 13.8)
HEAD = 13.5
RESET = (20.8, 21.6)
RESTORE = (21.7, 22.6)


def _visible(*spans: tuple[float, float], fade: float = 0.3) -> Motion:
    return visible(PERIOD, *spans, fade=fade)


def vit_cls(*, t: float | None = None, dark: bool | None = None, oblique: Oblique = Oblique(scale=0.9)) -> str:
    """Animated vanilla ViT: CLS joins the grid, dense layers mix everything, CLS feeds the head."""
    n, c = CANVAS, CELL
    grid = n * c
    floor_w, floor_h = oblique.footprint(grid)
    top = 120.0
    sheet = (0.0, 0.0)
    sx = oblique.anchor_for_center(PAD_X + 0.5 * (FIG_W - 2 * PAD_X), grid)
    screen = (sx, top)
    middle = top + floor_h / 2
    label_x = sx + oblique.scale * grid + 28
    cls_box = (-3.0 * c, (n / 2 - 0.5) * c, c)  # one token, clear of the grid's slanted edge
    pad = 8.0  # the dense window's outline encloses grid and CLS token

    fig = Figure(FIG_W, top + floor_h + 90, 'Vanilla ViT with a CLS token',
                 'Animation: a learned CLS token joins the image token grid; each dense self-attention '
                 'layer computes every token, CLS included, from every token; then the CLS token feeds '
                 'a classifier head.')
    add_defs(fig)
    captions(fig, t, PERIOD, 'Vanilla ViT with a CLS token', BEATS)

    fig.open_motion(Motion(PERIOD, ((0.0, {'o': 1.0, 'y': 0.0}), *drop_keys(DROP, RESTORE))), t)
    oblique.open(fig, sheet, screen)
    fig.rect(0, 0, grid, grid, 'canvas')
    for on, off in LAYERS:
        fig.open_motion(_visible((on, off)), t)
        fig.rect(0, 0, grid, grid, 'hatch', fill='url(#hatch)')
        fig.close()
    fig.path(_lines(0, 0, grid, n), 's-grid', stroke_width=0.75)
    fig.rect(0, 0, grid, grid, 's-tile', stroke_width=1.25)
    for on, off in LAYERS:
        fig.open_motion(_visible((on, off)), t)
        fig.rect(0, 0, grid, grid, 's-query', stroke_width=2)
        x0 = cls_box[0] - pad
        fig.rect(x0, -pad, grid + pad - x0, grid + 2 * pad, 's-window-edge', stroke_width=1.5)
        fig.close()
    fig.close()  # floor
    fig.text(label_x, middle, 'image tokens', size=13, anchor='start', weight=600)
    fig.text(label_x, middle + 16, f'{n} × {n} grid', cls='muted', size=10.5, anchor='start')
    for number, (on, off) in enumerate(LAYERS, start=1):
        fig.open_motion(_visible((on, off)), t)
        fig.text(label_x, middle - 26, f'layer {number} of L', cls='window-edge', size=12, anchor='start',
                 weight=600)
        fig.close()
    fig.close()  # drop motion

    # The CLS token: slides in beside the grid, updates per layer, then moves to the head.
    cls_chip(fig, t, PERIOD, oblique, sheet, screen, cls_box, middle, enter=CLS_IN,
             colours=((CLS_IN[0], 'readout'), (LAYERS[0][1], 'readout1'), (LAYERS[1][1], 'readout2')),
             engaged=LAYERS, head=HEAD, reset=RESET)

    classifier_head(fig, t, PERIOD, HEAD, RESET[0], middle)
    return fig.to_svg(dark=dark)
