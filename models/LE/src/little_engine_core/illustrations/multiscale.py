# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A two-tower multiscale STA backbone (in the spirit of HRNet/HRFormer), animated.

Storyboard, one loop:

1. STA layers on the full-resolution grid: one narrow window, one wide.
2. Downsample exactly as the readout does: a learned token spreads into a sparse
   ``w`` slice, joint STA pools it (zero padding masked out), the padding drops
   away, and the one real token per tile grows to tile a half-resolution grid:
   the low-resolution tower, an STA grid of its own.
3. Both towers run STA in parallel; the low-resolution window covers 4x the area.
4. Exchange, attention only: upsample by padding (each low-resolution token takes
   one slot per tile of a zero-padded ``w`` slice), joint STA across both
   resolutions with padding masked, then split on ``w`` and keep the one real
   token per tile to return to the low-resolution tower.
5. The cycle repeats; finally the floors turn top-down to show both outputs.

Downsampling and upsampling are the same sparse-slice moves in both directions,
so one implementation (``_sparse_slice``) draws the readout and exchange slices.

TODO(future): a convolution-based exchange (strided convolution down, transposed
convolution up). These operations consume native grids prepared with
``canvas.conv_grid``, so the illustration should show the layout transitions
between those grids and STA's tile raster.

Every grid keeps the same physical footprint, so resolution changes are cells
merging or splitting in place, and the towers stay co-registered for ``w``
concatenation. Windows and readout positions come from the STA mask predicate.
"""

from collections.abc import Callable, Sequence

from .fields import sta_connectivity, sta_window_starts
from .figures import FIG_W, PAD_X, _lines
from .projection import Oblique
from .stage import add_defs, captions, masked_marks, prism, sweep, visible
from .svg import Figure, Motion


__all__ = ['multiscale_sta']

HI, LO, TILE = 16, 8, 2  # tokens per side; tile side in tokens on both grids
GRID = 360.0  # sheet units per canvas side, shared by both resolutions
C, LC = GRID / HI, GRID / LO  # high- and low-resolution cell sides
NARROW, WIDE, LOW_WINDOW = 3, 5, 3  # window sides in tiles
HI_STEP, LO_STEP = 0.06, 0.28  # seconds per query tile in solo and parallel sweeps
PAR_STEP = 0.07  # seconds per high-resolution tile while the towers run in parallel


def _span(start: float, tiles: int, step: float) -> tuple[float, float]:
    return start, start + tiles * step


# Timeline (seconds).
HI_N = _span(1.8, (HI // TILE) ** 2, HI_STEP)
HI_W = _span(6.0, (HI // TILE) ** 2, HI_STEP)
RO_IN = 10.1  # readout slice outline appears in the stacked slot
RO_CHIP = (10.1, 12.7)
RO_FLY, RO_STAGGER = 10.4, 0.02
PAD_IN = (12.4, 12.9)
RO_STACK = (12.9, 18.4)
RO_PASS = _span(13.1, (HI // TILE) ** 2, PAR_STEP)
SEP = (18.4, 19.1)
FALL = (19.2, 20.2)
GROW = (20.3, 21.2)
MOVE = (21.5, 22.9)
LO_IN = (22.9, 23.2)
PAR1 = _span(23.6, (HI // TILE) ** 2, PAR_STEP)
UP = (28.4, 29.9)  # a copy of the low-resolution tower flies over the stack
SHRINK = (30.0, 30.7)  # its tokens shrink into one slot per tile
PAD2 = (30.7, 31.2)  # zero padding fills the rest of the slice
J_STACK = (31.2, 36.6)
JOINT = _span(31.5, (HI // TILE) ** 2, PAR_STEP)
SPLIT = (36.2, 36.8)
FALL2 = (36.9, 37.7)
GROW2 = (37.8, 38.5)
DOWN = (38.7, 40.1)
PAR2 = _span(40.8, (HI // TILE) ** 2, PAR_STEP)
ROT = (45.8, 47.8)
RESET = (56.3, 57.1)  # outputs hold for about 8.5 s
RESTORE = (57.7, 58.3)
PERIOD = 58.7
BEATS = (
    (0.0, 1.6, f'The full-resolution input token grid, in {TILE} × {TILE}-token STA tiles.'),
    (1.6, 10.0, '1 · STA layers at full resolution: one narrow window, one wide.'),
    (10.0, 13.0, '2 · A learned token spreads into a sparse w slice, as in the readout.'),
    (13.0, 18.3, '3 · Joint STA over both w slices pools into the readouts; zero padding is masked out.'),
    (18.3, 23.4, '4 · Drop the padding; the readouts tile a half-resolution STA grid: the low-resolution tower.'),
    (23.4, 28.3, f'5 · Both towers run STA in parallel: the same {NARROW * TILE} × {NARROW * TILE}-token window '
                 'spans 4× the image area at low resolution.'),
    (28.3, 31.3, '6 · Upsample by padding: each low-resolution token takes one slot per tile of a new w slice.'),
    (31.3, 36.1, '7 · Joint STA across both resolutions; zero padding is masked out.'),
    (36.1, 40.6, '8 · Split on w and keep the one real token per tile: back to the low-resolution tower.'),
    (40.6, 45.6, '9 · The cycle repeats.'),
    (45.6, RESET[0], 'Outputs: two token grids at two resolutions.'),
)


def _tile_slots(n: int, cell: float, starts: list[int] | None = None) -> list[tuple[float, float]]:
    """Per query tile in raster order: its window offset (``starts``) or its own offset."""
    tiles = n // TILE
    pick = (lambda i: starts[i]) if starts is not None else (lambda i: i * TILE)
    return [(pick(tx) * cell, pick(ty) * cell) for ty in range(tiles) for tx in range(tiles)]


def _sta_pass(fig: Figure, t: float | None, span: tuple[float, float], step: float, n: int, cell: float,
              window: int, *, fills: bool, lift: tuple[float, float] | None = None) -> None:
    """One STA layer's sweep on a grid: tinted window and hatched query tile, or their edges.

    With ``lift``, the edge pass also raises the window as a prism through stacked slices.
    """
    starts = sta_window_starts(n, TILE, window)
    side = window * TILE * cell

    def draw_window() -> None:
        if fills:
            fig.rect(0, 0, side, side, 'window')
        elif lift is not None:
            prism(fig, 0, 0, side, side, lift)
        else:
            fig.rect(0, 0, side, side, 's-window-edge', stroke_width=1.5)

    def draw_query() -> None:
        q = TILE * cell
        if fills:
            fig.rect(0, 0, q, q, 'hatch', fill='url(#hatch)')
        else:
            fig.rect(0, 0, q, q, 's-query', stroke_width=2)

    sweep(fig, t, PERIOD, span, step, _tile_slots(n, cell, starts), draw_window)
    sweep(fig, t, PERIOD, span, step, _tile_slots(n, cell), draw_query)


def _floor_keys(oblique_state: dict[str, float], top_down: dict[str, float]) -> tuple:
    """A floor turning top-down during ROT, fading at RESET, back to oblique for the next loop."""
    return ((ROT[0], oblique_state), (ROT[1], top_down), (RESET[0], {'o': 1.0}), (RESET[1], {'o': 0.0}),
            (RESET[1] + 0.1, oblique_state))


def multiscale_sta(*, t: float | None = None, dark: bool | None = None,
                   oblique: Oblique = Oblique(scale=0.62)) -> str:
    """Animated two-tower multiscale STA: readout-style downsampling, parallel towers, exchange."""
    floor_w, floor_h = oblique.footprint(GRID)
    stack_gap = floor_h + 44.0
    stack_top = 112.0
    floor_top = stack_top + stack_gap
    centers = (PAD_X + 0.27 * (FIG_W - 2 * PAD_X), PAD_X + 0.73 * (FIG_W - 2 * PAD_X))
    left = (oblique.anchor_for_center(centers[0], GRID), floor_top)
    right = (oblique.anchor_for_center(centers[1], GRID), floor_top)
    slot = (left[0], stack_top)
    side = oblique.scale * GRID
    top_down_y = 120.0
    top_down = [{'x': cx - side / 2, 'y': top_down_y, 'k': 0.0, 's': oblique.scale, 'v': 1.0} for cx in centers]
    lift = oblique.lift(stack_gap)
    label_y = floor_top + floor_h + 24

    fig = Figure(FIG_W, max(label_y, top_down_y + side + 24) + 62, 'Multiscale STA with two towers',
                 'Animation: full-resolution STA layers; readout-style downsampling into a low-resolution '
                 'STA tower; both towers run STA in parallel and exchange through a transposed convolution, '
                 'joint STA along w, and a strided convolution; finally both output grids are shown top-down.')
    add_defs(fig)
    captions(fig, t, PERIOD, 'Multiscale STA with two towers', BEATS)

    # Readout occupancy from the mask: one readout at the origin of every high-resolution tile.
    occupied = sta_connectivity((HI, HI), (TILE, TILE), (NARROW, NARROW), (1, 1), w=2,
                                readout_w_start=1, readout_tokens_per_window=1).any(0).view(HI, HI, 2)[..., 1]
    readouts = [(x, y) for y, x in occupied.nonzero().tolist()]
    assert all(x % TILE == 0 and y % TILE == 0 for x, y in readouts) and len(readouts) == (HI // TILE) ** 2

    # High-resolution tower: solo layers, readout pooling, parallel passes, joint passes.
    left_state = oblique.state(left)
    fig.open_motion(Motion(PERIOD, ((0.0, {**left_state, 'o': 1.0}), *_floor_keys(left_state, top_down[0]),
                                    (RESTORE[1], {'o': 1.0}))), t)
    fig.add('<g class="floor">')
    fig.rect(0, 0, GRID, GRID, 'canvas')
    passes = ((HI_N, HI_STEP, NARROW, False), (HI_W, HI_STEP, WIDE, False), (RO_PASS, PAR_STEP, NARROW, True),
              (PAR1, PAR_STEP, NARROW, False), (JOINT, PAR_STEP, NARROW, True), (PAR2, PAR_STEP, NARROW, False))
    for fills in (True, False):
        for span, step, window, stacked in passes:
            _sta_pass(fig, t, span, step, HI, C, window, fills=fills, lift=lift if stacked else None)
        if fills:
            fig.path(_lines(0, 0, GRID, HI), 's-grid', stroke_width=0.75)
            fig.path(_lines(0, 0, GRID, HI // TILE), 's-tile', stroke_width=1.25)
            fig.rect(0, 0, GRID, GRID, 's-tile', stroke_width=1.25)
    fig.open_motion(visible(PERIOD, RO_STACK, J_STACK), t)
    for x, y in ((0, 0), (GRID, 0), (GRID, GRID), (0, GRID)):
        fig.line(x, y, x + lift[0], y + lift[1], 'tile', width=1.25)
    fig.close()
    fig.close()  # floor class
    fig.close()  # floor motion

    # While its tokens are away in the exchange, the low-resolution tower's slot sits empty.
    right_state = oblique.state(right)
    fig.open_motion(visible(PERIOD, (UP[0] + 0.1, DOWN[1] + 0.2)), t)
    oblique.open(fig, (0.0, 0.0), right)
    fig.rect(0, 0, GRID, GRID, 's-tile', stroke_width=1.25, stroke_dasharray='6 4')
    fig.close()
    fig.close()

    # Low-resolution tower: appears when the readouts arrive, runs its own STA, and moves out
    # bodily into the exchange (the departing slice fades in as the tower fades out), then back.
    fig.open_motion(Motion(PERIOD, ((0.0, {**right_state, 'o': 0.0}), (LO_IN[0], {'o': 0.0}),
                                    (LO_IN[1], {'o': 1.0}), (UP[0], {'o': 1.0}), (UP[0] + 0.3, {'o': 0.0}),
                                    (DOWN[1] + 0.1, {'o': 0.0}), (DOWN[1] + 0.4, {'o': 1.0}),
                                    *_floor_keys(right_state, top_down[1]))), t)
    fig.add('<g class="floor">')
    fig.rect(0, 0, GRID, GRID, 'readout')
    for fills in (True, False):
        for span in (PAR1, PAR2):
            _sta_pass(fig, t, span, LO_STEP, LO, LC, LOW_WINDOW, fills=fills)
        if fills:
            fig.path(_lines(0, 0, GRID, LO), 's-grid', stroke_width=0.75)
            fig.path(_lines(0, 0, GRID, LO // TILE), 's-tile', stroke_width=1.5)
            fig.rect(0, 0, GRID, GRID, 's-tile', stroke_width=1.25)
    fig.close()
    fig.close()

    _readout_slice(fig, t, oblique, slot, right, readouts)
    _exchange_slice(fig, t, oblique, slot, right, readouts)
    _labels(fig, t, oblique, centers, left, label_y, top_down, side, stack_top, floor_top)
    return fig.to_svg(dark=dark)


def _sparse_slice(fig: Figure, t: float | None, oblique: Oblique, slice_keys: Sequence[tuple],
                  token_keys: Callable[[int, int, int], Sequence[tuple]], tiles: Sequence[tuple[int, int]], *,
                  pad: tuple[float, float], fall: tuple[float, float], low_lines: Motion,
                  pass_span: tuple[float, float], outline: tuple[float, float] | None = None,
                  chip: tuple[tuple[float, float], tuple[float, float]] | None = None) -> None:
    """A w slice holding one real token per tile origin; everything else is zero padding.

    ``slice_keys`` move the whole slice; ``token_keys(i, x, y)`` animate each real
    token (drawn at its slot, so scale 2 fills its tile as a low-resolution
    token). Padding shows during ``pad``, falls away during ``fall``, and is
    masked during the joint pass over ``pass_span``. ``low_lines`` sets when the
    low-resolution grid lines show.
    """
    fig.open_motion(Motion(PERIOD, tuple(slice_keys)), t)
    fig.add('<g class="floor">')

    falling = oblique.lift(-70.0)
    fig.open_motion(Motion(PERIOD, ((0.0, {'o': 0.0, 'x': 0.0, 'y': 0.0}), (pad[0], {'o': 0.0}),
                                    (pad[1], {'o': 1.0}), (fall[0], {'o': 1.0, 'x': 0.0, 'y': 0.0}),
                                    (fall[1], {'o': 0.0, 'x': falling[0], 'y': falling[1]}),
                                    (fall[1] + 0.05, {'x': 0.0, 'y': 0.0}))), t)
    fig.rect(0, 0, GRID, GRID, 'canvas')
    real = set(tiles)
    for y in range(HI):
        for x in range(HI):
            if (x, y) not in real:
                fig.add(f'<circle cx="{(x + 0.5) * C:g}" cy="{(y + 0.5) * C:g}" r="1.6" class="zero"/>')
    fig.path(_lines(0, 0, GRID, HI), 's-grid', stroke_width=0.75)
    fig.path(_lines(0, 0, GRID, HI // TILE), 's-readout', stroke_width=1.25, stroke_dasharray='4 3')
    fig.close()
    if outline is not None:
        fig.open_motion(visible(PERIOD, outline), t)
        fig.rect(0, 0, GRID, GRID, 's-tile', stroke_width=1.25, stroke_dasharray='6 4')
        fig.close()
    if chip is not None:
        position, span = chip
        fig.open_motion(visible(PERIOD, span), t)
        fig.rect(*position, C, C, 'readout')
        fig.rect(*position, C, C, 's-tile', stroke_width=1)
        fig.close()

    for i, (x, y) in enumerate(tiles):
        fig.open_motion(Motion(PERIOD, tuple(token_keys(i, x, y))), t)
        fig.rect(0, 0, C, C, 'readout')
        fig.close()
    fig.open_motion(low_lines, t)
    fig.path(_lines(0, 0, GRID, LO), 's-grid', stroke_width=0.75)
    fig.path(_lines(0, 0, GRID, LO // TILE), 's-tile', stroke_width=1.5)
    fig.rect(0, 0, GRID, GRID, 's-tile', stroke_width=1.25)
    fig.close()

    # Joint pass: each tile's query group, the real tokens its window reads, the masked padding.
    q, span = TILE * C, NARROW * TILE

    def reads() -> None:
        # Windows are tile aligned, so the read tokens and masked padding form a fixed pattern.
        for j in range(NARROW):
            for i in range(NARROW):
                fig.rect(i * q, j * q, C, C, 'window', opacity=0.8)
        masked_marks(fig, [(x, y) for y in range(span) for x in range(span) if x % TILE or y % TILE], C)
        fig.rect(0, 0, span * C, span * C, 's-window-edge', stroke_width=1.5)

    def query() -> None:
        fig.rect(0, 0, q, q, 'hatch', fill='url(#hatch)')
        fig.rect(0, 0, q, q, 's-query', stroke_width=2)

    sweep(fig, t, PERIOD, pass_span, PAR_STEP, _tile_slots(HI, C, sta_window_starts(HI, TILE, NARROW)), reads)
    sweep(fig, t, PERIOD, pass_span, PAR_STEP, _tile_slots(HI, C), query)
    fig.close()  # floor class
    fig.close()  # slice motion


def _readout_slice(fig: Figure, t: float | None, oblique: Oblique, slot: tuple[float, float],
                   right: tuple[float, float], readouts: list[tuple[int, int]]) -> None:
    """Downsampling: a learned token fills the sparse slice, is pooled, and becomes the low-resolution tower."""
    home, raised, tower = oblique.state(slot), oblique.state((slot[0], slot[1] - 40)), oblique.state(right)
    chip = (-3.0 * C, (HI / 2 - 0.5) * C)

    def token_keys(i: int, x: int, y: int) -> tuple:
        fly = RO_FLY + RO_STAGGER * i
        return ((0.0, {'x': chip[0], 'y': chip[1], 'o': 0.0}), (fly, {'o': 0.0}), (fly + 0.1, {'o': 1.0}),
                (fly + 0.6, {'x': x * C, 'y': y * C}), (GROW[0], {'s': 1.0}), (GROW[1], {'s': float(TILE)}),
                (LO_IN[1] + 0.3, {'o': 1.0}),  # hold while the slice fades out
                (LO_IN[1] + 0.4, {'s': 1.0, 'x': chip[0], 'y': chip[1], 'o': 0.0}))

    _sparse_slice(
        fig, t, oblique,
        ((0.0, {**home, 'o': 0.0}), (RO_IN, {'o': 0.0}), (RO_IN + 0.3, {'o': 1.0}),
         (SEP[0], home), (SEP[1], raised), (MOVE[0], raised), (MOVE[1], tower),
         (LO_IN[1], {'o': 1.0}), (LO_IN[1] + 0.3, {'o': 0.0}), (LO_IN[1] + 0.4, home)),
        token_keys, readouts, pad=PAD_IN, fall=FALL, pass_span=RO_PASS,
        low_lines=visible(PERIOD, (GROW[1] - 0.2, LO_IN[1])), outline=(RO_IN, FALL[0]), chip=(chip, RO_CHIP),
    )


def _exchange_slice(fig: Figure, t: float | None, oblique: Oblique, slot: tuple[float, float],
                    right: tuple[float, float], tiles: list[tuple[int, int]]) -> None:
    """Exchange: a low-resolution copy is padded into the stack, joint STA runs, and it returns."""
    home, raised, tower = oblique.state(slot), oblique.state((slot[0], slot[1] - 40)), oblique.state(right)

    def token_keys(i: int, x: int, y: int) -> tuple:
        # Scale 2 fills the tile: a low-resolution token. Scale 1 is its single padded-grid slot.
        return ((0.0, {'x': x * C, 'y': y * C, 's': float(TILE)}), (SHRINK[0], {'s': float(TILE)}),
                (SHRINK[1], {'s': 1.0}), (GROW2[0], {'s': 1.0}), (GROW2[1], {'s': float(TILE)}))

    _sparse_slice(
        fig, t, oblique,
        ((0.0, {**tower, 'o': 0.0}), (UP[0], {'o': 0.0}), (UP[0] + 0.3, {'o': 1.0}), (UP[1], home),
         (SPLIT[0], home), (SPLIT[1], raised), (DOWN[0], raised), (DOWN[1], tower),
         (DOWN[1] + 0.1, {'o': 1.0}), (DOWN[1] + 0.4, {'o': 0.0})),
        token_keys, tiles, pad=PAD2, fall=FALL2, pass_span=JOINT,
        low_lines=Motion(PERIOD, ((0.0, {'o': 1.0}), (SHRINK[0], {'o': 1.0}), (SHRINK[1], {'o': 0.0}),
                                  (GROW2[1] - 0.3, {'o': 0.0}), (GROW2[1], {'o': 1.0}))),
    )


def _labels(fig: Figure, t: float | None, oblique: Oblique, centers: tuple[float, float],
            left: tuple[float, float], label_y: float, top_down: list[dict[str, float]], side: float,
            stack_top: float, floor_top: float) -> None:
    # Both windows hold the same token count; at half resolution it spans twice the extent per axis.
    tokens = NARROW * TILE
    assert tokens == LOW_WINDOW * TILE
    extents = (tokens, LOW_WINDOW * TILE * (HI // LO))
    for (on, off), cx, title, sub in (
        ((0.0, 9.9), centers[0], 'Input token grid', f'{HI} × {HI} tokens, {TILE} × {TILE}-token tiles'),
        ((9.9, ROT[0]), centers[0], 'High-resolution tower', f'{HI} × {HI} tokens'),
        ((LO_IN[1], ROT[0]), centers[1], 'Low-resolution tower', f'{LO} × {LO} tokens, same footprint'),
        ((ROT[1], RESET[0]), centers[0], 'Narrow field, high resolution', 'output embeddings'),
        ((ROT[1], RESET[0]), centers[1], 'Wide field, low resolution', 'output embeddings'),
    ):
        y = label_y if off <= ROT[0] else top_down[0]['y'] + side + 24
        fig.open_motion(visible(PERIOD, (on, off)) if on > 0 else Motion(PERIOD, (
            (0.0, {'o': 1.0}), (off, {'o': 1.0}), (off + 0.3, {'o': 0.0}),
            (PERIOD - 0.6, {'o': 0.0}), (PERIOD - 0.2, {'o': 1.0}))), t)
        fig.text(cx, y, title, size=13, weight=600)
        fig.text(cx, y + 16, sub, cls='muted', size=10.5)
        fig.close()
    for span in (PAR1, PAR2):
        fig.open_motion(visible(PERIOD, span), t)
        for cx, extent in zip(centers, extents):
            fig.text(cx, label_y + 36, f'{tokens} × {tokens}-token window', cls='window-edge', size=11,
                     weight=600)
            fig.text(cx, label_y + 51, f'spans {extent} × {extent} full-resolution tokens', cls='window-edge',
                     size=10.5)
        fig.close()
    tag_x = left[0] + oblique.scale * GRID + 8
    fig.open_motion(visible(PERIOD, RO_STACK, J_STACK), t)
    fig.text(tag_x, stack_top + 8, 'w = 1', cls='muted', size=11, anchor='start', weight=600)
    fig.text(tag_x, floor_top + 8, 'w = 0', cls='muted', size=11, anchor='start', weight=600)
    fig.close()
