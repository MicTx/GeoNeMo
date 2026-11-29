# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""STA and hybrid convolution/attention backbones, animated on the ViT figure's floor.

``sta_backbone``: STA layers interleave window geometries (narrow, narrow, wide,
repeating), each sweeping its query tiles; an STA-compatible readout follows
(see ``readout.cait_readout``). Windows come from the STA mask predicate.

``hybrid_backbone``: token-grid convolutions over the dense attention token grid
for a few layers, then a dense SDPA layer. A CLS token waits beside the grid,
engaged only by attention, as in ``vit.vit_cls``.
"""

from collections.abc import Sequence

from .fields import bounding_box, sta_connectivity
from .figures import FIG_W, PAD_X, _lines
from .projection import Oblique
from .stage import add_defs, captions, classifier_head, cls_chip, drop_keys, layer_strip, visible
from .svg import Figure, Motion


__all__ = ['sta_backbone', 'hybrid_backbone']

CANVAS, CELL, TILE = 12, 30.0, 2
_CENTER = PAD_X + 0.42 * (FIG_W - 2 * PAD_X)  # leaves room for labels and the layer strip


def _sweep(fig: Figure, t: float | None, period: float, span: tuple[float, float], step: float,
           slots: Sequence[tuple[float, float]], rects: Sequence[tuple[float, float, float, str]],
           fills: bool) -> None:
    """Rects ``(dx, dy, size, role)`` stepping through ``slots`` (sheet offsets) during ``span``.

    ``role`` is ``'query'`` (hatched) or ``'context'`` (tinted); ``fills`` picks
    the fill pass (under grid lines) or the edge pass (over them).
    """
    fig.open_motion(visible(period, span, fade=0.1), t)
    fig.open_motion(Motion(period, tuple((span[0] + i * step, {'x': x, 'y': y}) for i, (x, y) in enumerate(slots)),
                           discrete=True), t)
    for dx, dy, size, role in rects:
        if fills:
            if role == 'query':
                fig.rect(dx, dy, size, size, 'hatch', fill='url(#hatch)')
            else:
                fig.rect(dx, dy, size, size, 'window')
        else:
            cls, width = ('s-query', 2) if role == 'query' else ('s-window-edge', 1.5)
            fig.rect(dx, dy, size, size, cls, stroke_width=width)
    fig.close()
    fig.close()


def _sta_window_starts(window_tiles: int) -> list[int]:
    """Window start (tokens) per query tile along one axis, from the mask; checked separable."""
    n, tiles = CANVAS, CANVAS // TILE
    connectivity = sta_connectivity((n, n), (TILE, TILE), (window_tiles, window_tiles))
    boxes = {(tx, ty): bounding_box(connectivity[ty * TILE * n + tx * TILE].view(n, n))
             for ty in range(tiles) for tx in range(tiles)}
    starts = [boxes[tx, 0].x0 for tx in range(tiles)]
    if any(box.x0 != starts[tx] or box.y0 != starts[ty] for (tx, ty), box in boxes.items()):
        raise AssertionError('STA windows are not separable per axis')
    return starts


# STA backbone timeline (seconds).
STA_WINDOWS = (3, 3, 5)  # window side in tiles per layer: narrow, narrow, wide
STA_STEP = 0.15  # seconds per query tile
STA_LAYERS = tuple((2.0 + i * 5.9, 2.0 + i * 5.9 + (CANVAS // TILE) ** 2 * STA_STEP) for i in range(3))
STA_READOUT = (19.8, 21.4)  # the readout slice drops in along w
STA_RESET = (26.0, 26.8)
STA_PERIOD = 27.4
STA_BEATS = (
    (0.0, 1.8, f'The image token grid, cut into {TILE} × {TILE}-token tiles for STA.'),
    (1.8, 19.4, '1 · STA layers interleave window geometries: narrow, narrow, wide, repeating.'),
    (19.4, STA_RESET[0], '2 · STA-compatible readout follows: a readout slice joins along w.'),
)


def sta_backbone(*, t: float | None = None, dark: bool | None = None,
                 oblique: Oblique = Oblique(scale=0.9)) -> str:
    """Animated STA backbone: interleaved narrow and wide windows, then a readout slice joins."""
    n, c, period = CANVAS, CELL, STA_PERIOD
    grid, tiles = n * c, n // TILE
    floor_w, floor_h = oblique.footprint(grid)
    stack_gap = floor_h + 46.0
    top = 104.0
    floor1_top, floor0_top = top, top + stack_gap
    sheet = (0.0, 0.0)
    sx = oblique.anchor_for_center(_CENTER, grid)
    label_x = sx + oblique.scale * grid + 28
    middle0, middle1 = floor0_top + floor_h / 2, floor1_top + floor_h / 2
    lift = oblique.lift(stack_gap)

    fig = Figure(FIG_W, floor0_top + floor_h + 50, 'STA backbone with interleaved windows',
                 'Animation: STA layers with narrow, narrow, then wide tile windows sweep the token grid; '
                 'then a readout slice joins along w for STA-compatible readout.')
    add_defs(fig)
    captions(fig, t, period, 'STA backbone with interleaved windows', STA_BEATS)

    layers = []
    for (start, end), window in zip(STA_LAYERS, STA_WINDOWS):
        starts = _sta_window_starts(window)
        windows = [(starts[tx] * c, starts[ty] * c) for ty in range(tiles) for tx in range(tiles)]
        queries = [(tx * TILE * c, ty * TILE * c) for ty in range(tiles) for tx in range(tiles)]
        layers.append(((start, end), window, windows, queries))

    oblique.open(fig, sheet, (sx, floor0_top))
    fig.rect(0, 0, grid, grid, 'canvas')
    for fills in (True, False):
        for span, window, windows, queries in layers:
            _sweep(fig, t, period, span, STA_STEP, windows, [(0, 0, window * TILE * c, 'context')], fills)
            _sweep(fig, t, period, span, STA_STEP, queries, [(0, 0, TILE * c, 'query')], fills)
        if fills:
            fig.path(_lines(0, 0, grid, n), 's-grid', stroke_width=0.75)
            fig.path(_lines(0, 0, grid, tiles), 's-tile', stroke_width=1.25)
            fig.rect(0, 0, grid, grid, 's-tile', stroke_width=1.25)
    # Once the readout slice lands, corner edges close both slices into one 3D grid.
    fig.open_motion(visible(period, (STA_READOUT[1] - 0.2, STA_RESET[0])), t)
    for x, y in ((0, 0), (grid, 0), (grid, grid), (0, grid)):
        fig.line(x, y, x + lift[0], y + lift[1], 'tile', width=1.25)
    fig.close()
    fig.close()  # floor 0
    fig.text(label_x, middle0, 'w = 0: image tokens', size=13, anchor='start', weight=600)
    fig.text(label_x, middle0 + 16, f'{n} × {n} grid, {TILE} × {TILE}-token tiles', cls='muted', size=10.5,
             anchor='start')
    layer_strip(fig, t, period, label_x, middle0 - 74,
                [(f'{w}×{w}', span) for span, w, _, _ in layers], 'STA window per layer, in tiles')

    # The readout slice: one readout per stride cell, zero elsewhere, dropping in along w.
    stride_tiles = 2
    occupied = sta_connectivity(
        (n, n), (TILE, TILE), (4, 4), (stride_tiles, stride_tiles), w=2,
        readout_w_start=1, readout_tokens_per_window=1,
    ).any(0).view(n, n, 2)[..., 1]
    fig.open_motion(Motion(period, ((0.0, {'y': -50.0, 'o': 0.0}), (STA_READOUT[0], {'y': -50.0, 'o': 0.0}),
                                    (STA_READOUT[1], {'y': 0.0, 'o': 1.0}), (STA_RESET[0], {'o': 1.0}),
                                    (STA_RESET[1], {'o': 0.0}), (STA_RESET[1] + 0.1, {'y': -50.0}))), t)
    oblique.open(fig, sheet, (sx, floor1_top))
    fig.rect(0, 0, grid, grid, 'canvas')
    for y in range(n):
        for x in range(n):
            if not occupied[y, x]:
                fig.add(f'<circle cx="{(x + 0.5) * c:g}" cy="{(y + 0.5) * c:g}" r="2.2" class="zero"/>')
            else:
                fig.rect(x * c, y * c, c, c, 'readout')
    fig.path(_lines(0, 0, grid, n), 's-grid', stroke_width=0.75)
    fig.path(_lines(0, 0, grid, tiles // stride_tiles), 's-readout', stroke_width=1.5, stroke_dasharray='5 3')
    fig.rect(0, 0, grid, grid, 's-tile', stroke_width=1.25)
    fig.close()  # floor 1
    fig.text(label_x, middle1, 'w = 1: readout slice', size=13, anchor='start', weight=600)
    fig.text(label_x, middle1 + 16, 'pooled by STA; see the readout animation', cls='muted', size=10.5,
             anchor='start')
    fig.close()  # drop-in motion
    return fig.to_svg(dark=dark)


# Hybrid backbone timeline (seconds).
CONV_STEP = 0.035  # seconds per token position
_CONV_SPAN = CANVAS ** 2 * CONV_STEP
HYB_CLS_IN = (1.9, 3.1)
HYB_LAYERS = (('conv', (3.6, 3.6 + _CONV_SPAN)), ('conv', (9.1, 9.1 + _CONV_SPAN)), ('attn', (14.6, 17.8)))
HYB_DROP = (18.4, 19.4)
HYB_HEAD = 19.1
HYB_RESET = (26.0, 26.8)
HYB_RESTORE = (26.9, 27.8)
HYB_PERIOD = 28.4
HYB_BEATS = (
    (0.0, 1.6, 'The image token grid.'),
    (1.6, 3.4, '1 · Add a learned CLS token beside the grid.'),
    (3.4, 14.3, '2 · Token-grid convolutions mix local neighbourhoods; the CLS token sits out.'),
    (14.3, 18.2, '3 · A dense attention layer: the CLS token joins every token.'),
    (18.2, HYB_RESET[0], '4 · Drop the grid; the CLS token feeds the classifier head.'),
)


def hybrid_backbone(*, t: float | None = None, dark: bool | None = None, kernel: int = 3,
                    oblique: Oblique = Oblique(scale=0.9)) -> str:
    """Animated hybrid backbone: token-grid convolutions, then dense attention with a CLS token."""
    n, c, period = CANVAS, CELL, HYB_PERIOD
    grid = n * c
    floor_w, floor_h = oblique.footprint(grid)
    top = 120.0
    sheet = (0.0, 0.0)
    sx = oblique.anchor_for_center(_CENTER, grid)
    screen = (sx, top)
    middle = top + floor_h / 2
    label_x = sx + oblique.scale * grid + 28
    cls_box = (-3.0 * c, (n / 2 - 0.5) * c, c)
    pad, half = 8.0, kernel // 2
    convs = [span for kind, span in HYB_LAYERS if kind == 'conv']
    attns = [span for kind, span in HYB_LAYERS if kind == 'attn']

    fig = Figure(FIG_W, top + floor_h + 90, 'Hybrid convolution and attention backbone',
                 'Animation: token-grid convolutions sweep small kernels over the token grid while a CLS '
                 'token waits beside it; a dense attention layer then mixes every token with the CLS '
                 'token, which feeds a classifier head.')
    add_defs(fig)
    fig.add_def(f'<clipPath id="hybrid-canvas"><rect width="{grid:g}" height="{grid:g}"/></clipPath>')
    captions(fig, t, period, 'Hybrid convolution and attention backbone', HYB_BEATS)

    positions = [(x * c, y * c) for y in range(n) for x in range(n)]
    fig.open_motion(Motion(period, ((0.0, {'o': 1.0, 'y': 0.0}), *drop_keys(HYB_DROP, HYB_RESTORE))), t)
    oblique.open(fig, sheet, screen)
    fig.rect(0, 0, grid, grid, 'canvas')
    for fills in (True, False):
        # Zero-padded kernels run past the canvas edge; clip the padding away.
        fig.add('<g clip-path="url(#hybrid-canvas)">')
        for span in convs:
            _sweep(fig, t, period, span, CONV_STEP, positions,
                   [(-half * c, -half * c, kernel * c, 'context'), (0, 0, c, 'query')], fills)
        fig.close()
        for span in attns:
            fig.open_motion(visible(period, span), t)
            if fills:
                fig.rect(0, 0, grid, grid, 'hatch', fill='url(#hatch)')
            else:
                fig.rect(0, 0, grid, grid, 's-query', stroke_width=2)
                x0 = cls_box[0] - pad
                fig.rect(x0, -pad, grid + pad - x0, grid + 2 * pad, 's-window-edge', stroke_width=1.5)
            fig.close()
        if fills:
            fig.path(_lines(0, 0, grid, n), 's-grid', stroke_width=0.75)
            fig.rect(0, 0, grid, grid, 's-tile', stroke_width=1.25)
    fig.close()  # floor
    fig.text(label_x, middle, 'image tokens', size=13, anchor='start', weight=600)
    fig.text(label_x, middle + 16, f'{n} × {n} grid', cls='muted', size=10.5, anchor='start')
    layer_strip(fig, t, period, label_x, middle - 74, [(kind, span) for kind, span in HYB_LAYERS],
                'layer type')
    fig.close()  # drop motion

    cls_chip(fig, t, period, oblique, sheet, screen, cls_box, middle, enter=HYB_CLS_IN,
             colours=((HYB_CLS_IN[0], 'readout'), *((span[1], 'readout2') for span in attns)),
             engaged=attns, head=HYB_HEAD, reset=HYB_RESET,
             dim=((convs[0][0] - 0.2, convs[-1][1]),))
    classifier_head(fig, t, period, HYB_HEAD, HYB_RESET[0], middle)
    return fig.to_svg(dark=dark)
