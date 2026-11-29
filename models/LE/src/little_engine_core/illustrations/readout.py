# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CaiT-style readout through STA pooling, animated on stacked ``w`` floors.

Storyboard, one loop:

1. Replicate one learned readout token into each stride cell's occupied slot.
2. Fill the rest of the readout slice with zero padding.
3. Concatenate the slice onto the residual token grid along ``w``: one 3D grid.
4. Run two STA self-attention passes over the whole grid, one stride cell's
   query group at a time. The residual grid's fate is left to the reader.
5. Separate the ``w`` slices.
6. Drop the zero padding out of the readout slice.
7. Gather the readouts into a dense grid beside a CLS token.
8. Dense class attention: the CLS token reads the readout grid.
9. Drop the grids; the CLS token feeds the classifier head.

Minus the dense class-attention and classifier stages (8-9), this is an embedding model for
arbitrary inference geometry: the readout grid's shape follows the canvas.
Recycle this implementation when illustrating that model.

Readout positions, padding, windows, and connectivity come from the STA mask
predicate (see ``build_sta_xyztw``'s sparse readout contract).
"""

from dataclasses import dataclass

import torch

from .fields import bounding_box, sta_connectivity
from .figures import FIG_W, PAD_X, _lines
from .projection import Oblique
from .stage import add_defs, captions, chip_offset, classifier_head, masked_marks, visible
from .svg import Figure, Motion, cells_to_path


__all__ = ['ReadoutGeometry', 'cait_readout']


@dataclass(frozen=True)
class ReadoutGeometry:
    canvas: int = 12  # tokens per side
    tile: int = 2  # tokens per tile side
    window_tiles: int = 4
    stride_tiles: int = 2  # stride cell side in tiles: one readout group per cell
    k: int = 1  # occupied readout slots per stride cell
    cell: float = 30.0
    gathered_scale: float = 2.0  # readouts grow as they gather, for legibility

    @property
    def gathered(self) -> float:
        """Side of one gathered readout token, in sheet units."""
        return self.cell * self.gathered_scale

    @property
    def gathered_origin(self) -> float:
        """Sheet offset of the gathered grid, centred on the slice."""
        return (self.grid - self.n_cells * self.gathered) / 2

    @property
    def grid(self) -> float:
        return self.canvas * self.cell

    @property
    def cell_tokens(self) -> int:
        return self.stride_tiles * self.tile

    @property
    def n_cells(self) -> int:
        return self.canvas // self.cell_tokens


# Timeline (seconds). Each beat's caption spans its interval.
PERIOD = 45.0
BEATS = (
    (0.0, 1.6, 'The image token grid from the backbone: one w slice.'),
    (1.6, 4.8, '1 · Replicate one learned readout token into each stride cell.'),
    (4.8, 6.4, '2 · Fill the rest of the new slice with zero padding.'),
    (6.4, 8.6, '3 · Concatenate along w: one 12 × 12 × 2 token grid.'),
    (8.6, 22.6, '4 · Two STA self-attention passes over the whole 3D grid; zero padding is masked out.'),
    (22.6, 24.6, '5 · Separate the w slices.'),
    (24.6, 26.4, '6 · Drop the zero padding out of the readout slice.'),
    (26.4, 29.0, '7 · Gather the readouts into a dense grid beside a CLS token.'),
    (29.0, 35.0, '8 · Dense class attention: the CLS token reads the readout grid.'),
    (35.0, 42.6, '9 · Drop the grids; the CLS token feeds the classifier head.'),
)
PASS_STARTS = (8.9, 15.9)
STEP = 0.7  # seconds per stride cell
FALL = (24.8, 26.2)  # zero padding falls out of the readout slice
GATHER = (26.8, 28.2)  # readouts slide together into a dense grid
CLS_IN = (27.6, 28.6)  # the CLS token slides in beside them
ATTEND = (30.6, 33.4)  # class attention; the CLS token updates at its end
DROP = (35.2, 36.2)  # both grids fall away before the classifier stage
HEAD = 35.9  # classifier stage begins
RESET = (42.6, 43.4)  # everything added fades out; the loop restarts from the token grid
RESTORE = (43.5, 44.4)  # dropped grids snap back while hidden, then fade in


def _visible(*spans: tuple[float, float], fade: float = 0.3) -> Motion:
    return visible(PERIOD, *spans, fade=fade)


def _fall(on: float) -> Motion:
    """Fade in at ``on``, then fall out of the readout slice during FALL."""
    return Motion(PERIOD, ((0.0, {'o': 0.0, 'y': 0.0}), (on, {'o': 0.0}), (on + 0.3, {'o': 1.0}),
                           (FALL[0], {'o': 1.0, 'y': 0.0}), (FALL[1], {'o': 0.0, 'y': 90.0}),
                           (FALL[1] + 0.05, {'y': 0.0})))


def _drop(opacity: float) -> tuple[tuple[float, dict[str, float]], ...]:
    """Motion keys: fall away from ``opacity`` during DROP, then return during RESTORE."""
    return ((DROP[0], {'o': opacity, 'y': 0.0}), (DROP[1], {'o': 0.0, 'y': 70.0}),
            (RESTORE[0], {'o': 0.0, 'y': 70.0}), (RESTORE[0] + 0.05, {'y': 0.0}), (RESTORE[1], {'o': 1.0}))


def _quad(fig: Figure, points: list[tuple[float, float]], cls: str, **attrs: object) -> None:
    fig.path('M' + 'L'.join(f'{x:g} {y:g}' for x, y in points) + 'Z', cls, **attrs)


@dataclass(frozen=True)
class _Step:
    cell: tuple[int, int]  # stride cell (x, y)
    reads: torch.Tensor  # [y, x, w] union of what the cell's query group reads


def _steps(geo: ReadoutGeometry, connectivity: torch.Tensor) -> list[_Step]:
    n, m = geo.canvas, geo.cell_tokens
    steps = []
    for cy in range(geo.n_cells):
        for cx in range(geo.n_cells):
            rows = [(y * n + x) * 2 + w for y in range(cy * m, cy * m + m)
                    for x in range(cx * m, cx * m + m) for w in (0, 1)]
            steps.append(_Step((cx, cy), connectivity[rows].any(0).view(n, n, 2)))
    return steps


def _classifier(fig: Figure, t: float | None, oblique: Oblique, sheet: tuple[float, float],
                screen: tuple[float, float], geo: ReadoutGeometry, middle: float) -> None:
    """The CLS token beside the readout grid: class attention, then the classifier head."""
    base, g = geo.gathered_origin, geo.gathered
    x0, y0, size = base - 1.5 * g, base + (geo.n_cells - 1) / 2 * g, g
    dx, dy, corners = chip_offset(oblique, sheet, screen, (x0, y0, size), middle)
    # The chip slides from beside the grid to the head once the grids drop away.
    fig.open_motion(Motion(PERIOD, ((0.0, {'x': 0.0, 'y': 0.0}), (HEAD + 0.1, {'x': 0.0, 'y': 0.0}),
                                    (HEAD + 1.7, {'x': dx, 'y': dy}), (RESET[1], {'x': dx, 'y': dy}),
                                    (RESET[1] + 0.1, {'x': 0.0, 'y': 0.0}))), t)
    oblique.open(fig, sheet, screen)
    # A learned CLS token slides in from the left of the dense readout grid.
    fig.open_motion(Motion(PERIOD, ((0.0, {'x': -g}), (CLS_IN[0], {'x': -g}), (CLS_IN[1], {'x': 0.0}),
                                    (RESET[1], {'x': 0.0}), (RESET[1] + 0.1, {'x': -g}))), t)
    for (on, off), cls in (((CLS_IN[0], RESET[0]), 'readout'), ((ATTEND[1], RESET[0]), 'readout2')):
        fig.open_motion(_visible((on, off)), t)
        fig.rect(x0, y0, size, size, cls)
        fig.rect(x0, y0, size, size, 's-tile', stroke_width=1.25)
        fig.close()
    fig.open_motion(_visible(ATTEND), t)
    fig.rect(x0, y0, size, size, 'hatch', fill='url(#hatch)')
    fig.rect(x0, y0, size, size, 's-query', stroke_width=2)
    fig.close()
    fig.close()  # entry slide
    fig.close()  # floor
    lx = (corners[2][0] + corners[3][0]) / 2
    fig.open_motion(_visible((CLS_IN[1], RESET[0])), t)
    fig.text(lx, corners[2][1] + 16, 'CLS token', cls='muted', size=10.5)
    fig.close()
    fig.close()  # chip motion

    classifier_head(fig, t, PERIOD, HEAD, RESET[0], middle)


def cait_readout(*, t: float | None = None, dark: bool | None = None,
                 geo: ReadoutGeometry = ReadoutGeometry(), oblique: Oblique = Oblique(scale=0.9)) -> str:
    """Animated CaiT-style readout: replicate, pad, stack, STA-pool, separate, extract, attend."""
    n, c, m = geo.canvas, geo.cell, geo.cell_tokens
    connectivity = sta_connectivity(
        (n, n), (geo.tile,) * 2, (geo.window_tiles,) * 2, (geo.stride_tiles,) * 2,
        w=2, readout_w_start=1, readout_tokens_per_window=geo.k,
    )
    occupied = connectivity.any(0).view(n, n, 2)[..., 1]
    if geo.k != 1:
        raise NotImplementedError('extraction assumes one readout at each stride cell origin')
    readouts = [(x, y) for y, x in occupied.nonzero().tolist()]  # raster order
    assert all(x % m == 0 and y % m == 0 for x, y in readouts)
    steps = _steps(geo, connectivity)

    floor_w, floor_h = oblique.footprint(geo.grid)
    stack_gap, rise = floor_h + 46.0, 64.0
    top = 104.0
    floor1_top, floor0_top = top, top + rise + stack_gap
    sheet = (0.0, 0.0)
    sx = oblique.anchor_for_center(PAD_X + 0.47 * (FIG_W - 2 * PAD_X), geo.grid)
    fig = Figure(FIG_W, floor0_top + floor_h + 40, 'CaiT-style readout with STA pooling',
                 'Animation: a learned readout token is replicated into each stride cell of a padded w '
                 'slice, stacked on the image token grid, pooled by two STA self-attention passes, '
                 'extracted as a coarser grid, and read by a CLS token with dense class attention.')
    add_defs(fig)
    captions(fig, t, PERIOD, 'CaiT-style readout with STA pooling', BEATS)

    pass_steps = [(start + i * STEP, step) for start in PASS_STARTS for i, step in enumerate(steps)]
    label_x = sx + oblique.scale * geo.grid + 28
    lift = oblique.lift(stack_gap)

    # w = 0: the residual token grid, dimmed once the readouts have been extracted.
    fig.open_motion(Motion(PERIOD, ((0.0, {'o': 1.0}), (24.6, {'o': 1.0}), (25.4, {'o': 0.3}),
                                    *_drop(0.3))), t)
    oblique.open(fig, sheet, (sx, floor0_top))
    fig.rect(0, 0, geo.grid, geo.grid, 'canvas')
    for ts, step in pass_steps:
        fig.open_motion(_visible((ts, ts + STEP - 0.05), fade=0.05), t)
        fig.path(cells_to_path(step.reads[..., 0].tolist(), 0, 0, c), 'window')
        fig.rect(step.cell[0] * m * c, step.cell[1] * m * c, m * c, m * c, 'hatch', fill='url(#hatch)')
        fig.close()
    fig.path(_lines(0, 0, geo.grid, n), 's-grid', stroke_width=0.75)
    fig.path(_lines(0, 0, geo.grid, n // geo.tile), 's-tile', stroke_width=1.25)
    fig.rect(0, 0, geo.grid, geo.grid, 's-tile', stroke_width=1.25)
    # Once stacked, corner edges close the two slices into one 3D grid.
    fig.open_motion(_visible((8.1, 22.6)), t)
    for x, y in ((0, 0), (geo.grid, 0), (geo.grid, geo.grid), (0, geo.grid)):
        fig.line(x, y, x + lift[0], y + lift[1], 'tile', width=1.25)
    fig.close()
    for ts, step in pass_steps:
        # The STA window: one prism through both w slices, drawn while floors are stacked.
        box = bounding_box(step.reads[..., 0])
        x0, y0, x1, y1 = box.x0 * c, box.y0 * c, box.x1 * c, box.y1 * c
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        fig.open_motion(_visible((ts, ts + STEP - 0.05), fade=0.05), t)
        fig.rect(step.cell[0] * m * c, step.cell[1] * m * c, m * c, m * c, 's-query', stroke_width=2)
        for a, b in ((3, 0), (1, 2), (2, 3)):  # left, right, front faces
            p, q = corners[a], corners[b]
            _quad(fig, [p, q, (q[0] + lift[0], q[1] + lift[1]), (p[0] + lift[0], p[1] + lift[1])],
                  'window', opacity=0.2)
        fig.rect(x0, y0, x1 - x0, y1 - y0, 's-window-edge', stroke_width=1.5)
        for x, y in corners:
            fig.line(x, y, x + lift[0], y + lift[1], 'window-edge', width=1.25)
        fig.close()
    fig.close()
    fig.text(label_x, floor0_top + floor_h / 2, 'w = 0: image tokens', size=13, anchor='start', weight=600)
    fig.text(label_x, floor0_top + floor_h / 2 + 16, 'the residual token grid', cls='muted', size=10.5,
             anchor='start')
    fig.close()

    # w = 1: the readout slice, staged above, stacked for pooling, then lifted off again.
    fig.open_motion(Motion(PERIOD, ((0.0, {'y': 0.0, 'o': 1.0}), (6.6, {'y': 0.0}), (8.4, {'y': rise}),
                                    (22.8, {'y': rise}), (24.4, {'y': 0.0}), *_drop(1.0))), t)
    # The slice outline, then padding, slot grid, and stride cells; both fall away together.
    fig.open_motion(_fall(1.6), t)
    oblique.open(fig, sheet, (sx, floor1_top))
    fig.rect(0, 0, geo.grid, geo.grid, 's-tile', stroke_width=1.25, stroke_dasharray='6 4')
    fig.close()
    fig.close()
    fig.open_motion(_fall(4.8), t)
    oblique.open(fig, sheet, (sx, floor1_top))
    fig.rect(0, 0, geo.grid, geo.grid, 'canvas')
    for y in range(n):
        for x in range(n):
            if not occupied[y, x]:
                fig.add(f'<circle cx="{(x + 0.5) * c:g}" cy="{(y + 0.5) * c:g}" r="2.2" class="zero"/>')
    fig.path(_lines(0, 0, geo.grid, n), 's-grid', stroke_width=0.75)
    fig.path(_lines(0, 0, geo.grid, geo.n_cells), 's-readout', stroke_width=1.5, stroke_dasharray='5 3')
    fig.rect(0, 0, geo.grid, geo.grid, 's-tile', stroke_width=1.25)
    fig.close()
    fig.close()
    oblique.open(fig, sheet, (sx, floor1_top))

    # The learned readout token waits beside the slice, in its plane.
    chip = (-3.0 * c, (n / 2 - 0.5) * c)
    fig.open_motion(_visible((0.6, 4.9)), t)
    fig.rect(*chip, c, c, 'readout')
    fig.rect(*chip, c, c, 's-tile', stroke_width=1)
    fig.close()

    # Readout tokens: fly in, update per pass, then gather into a dense grid.
    base, g = geo.gathered_origin, geo.gathered
    for i, (x, y) in enumerate(readouts):
        fly = 1.9 + 0.22 * i
        cell = (x // m, y // m)
        updates = [ts + 0.55 * STEP for ts, step in pass_steps if step.cell == cell]
        fig.open_motion(Motion(PERIOD, (
            (0.0, {'x': chip[0], 'y': chip[1], 'o': 0.0}), (fly, {'o': 0.0}), (fly + 0.15, {'o': 1.0}),
            (fly + 0.9, {'x': x * c, 'y': y * c}), (GATHER[0] + 0.05 * i, {'x': x * c, 'y': y * c}),
            (GATHER[1] - 0.4 + 0.05 * i, {'x': base + cell[0] * g, 'y': base + cell[1] * g,
                                           's': geo.gathered_scale}),
            (RESET[0], {'o': 1.0}), (RESET[1], {'o': 0.0}),
            (RESET[1] + 0.1, {'x': chip[0], 'y': chip[1], 's': 1.0}),  # snap back while hidden
        )), t)
        fig.rect(0, 0, c, c, 'readout')
        for layer, at in enumerate(updates, start=1):
            fig.open_motion(_visible((at, RESET[1]), fade=0.25), t)
            fig.rect(0, 0, c, c, f'readout{layer}')
            fig.close()
        fig.rect(0, 0, c, c, 's-tile', stroke_width=1)
        fig.close()

    # During pooling: the cell's query group, the readouts it reads, and the masked padding.
    for ts, step in pass_steps:
        box = bounding_box(step.reads[..., 0])
        fig.open_motion(_visible((ts, ts + STEP - 0.05), fade=0.05), t)
        fig.path(cells_to_path((step.reads[..., 1] & occupied).tolist(), 0, 0, c), 'window', opacity=0.75)
        fig.rect(step.cell[0] * m * c, step.cell[1] * m * c, m * c, m * c, 'hatch', fill='url(#hatch)')
        fig.rect(step.cell[0] * m * c, step.cell[1] * m * c, m * c, m * c, 's-query', stroke_width=2)
        masked_marks(fig, [(x, y) for y in range(box.y0, box.y1) for x in range(box.x0, box.x1)
                           if not occupied[y, x]], c)
        fig.rect(box.x0 * c, box.y0 * c, box.width * c, box.height * c, 's-window-edge', stroke_width=1.5)
        fig.close()

    # The dense readout grid, then class attention from the CLS token beside it.
    side = geo.n_cells * g
    fig.open_motion(_visible((GATHER[1], RESET[0])), t)
    fig.path(_lines(base, base, side, geo.n_cells), 's-tile', stroke_width=1.25)
    fig.rect(base, base, side, side, 's-tile', stroke_width=1.5)
    fig.close()
    fig.open_motion(_visible(ATTEND), t)
    fig.rect(base, base, side, side, 'window', opacity=0.45)
    fig.rect(base, base, side, side, 's-window-edge', stroke_width=1.5)
    fig.close()
    fig.close()  # floor

    for (on, off), title, sub in (
        ((1.6, GATHER[0]), 'w = 1: readout slice', f'{geo.k} readout per stride cell, other slots zero'),
        ((GATHER[0], RESET[0]), 'Readout grid', f'dense {geo.n_cells}×{geo.n_cells} grid and a CLS token'),
    ):
        fig.open_motion(_visible((on, off)), t)
        fig.text(label_x, floor1_top + floor_h / 2, title, size=13, anchor='start', weight=600)
        fig.text(label_x, floor1_top + floor_h / 2 + 16, sub, cls='muted', size=10.5, anchor='start')
        fig.close()
    lx, ly = oblique.project((chip[0] + c / 2, chip[1] + c), sheet, (sx, floor1_top))
    fig.open_motion(_visible((0.6, 4.6)), t)
    fig.text(lx, ly + 16, 'learned readout token', cls='muted', size=10.5)
    fig.close()
    fig.close()  # floor motion
    for number, start in enumerate(PASS_STARTS, start=1):
        fig.open_motion(_visible((start, start + len(steps) * STEP - 0.1), fade=0.2), t)
        fig.text(label_x, floor1_top + rise + floor_h / 2 - 26,
                 f'STA pass {number} of {len(PASS_STARTS)}', cls='window-edge', size=12, anchor='start',
                 weight=600)
        fig.close()
    fig.open_motion(_visible((8.1, 22.6)), t)
    fig.text(label_x, floor1_top + rise + floor_h / 2 + stack_gap / 2 + 4,
             f'one {n} × {n} × 2 grid (x, y, w)', size=12, anchor='start', weight=600)
    fig.close()

    _classifier(fig, t, oblique, sheet, (sx, floor1_top), geo, (top + floor0_top + floor_h) / 2)

    return fig.to_svg(dark=dark)
