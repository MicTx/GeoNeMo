# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Receptive-field figures comparing dense attention, STA, and convolutions.

Every panel in a figure shares one token canvas so window scales compare
directly. Rasters are toy-sized for legibility, not production settings
(64-128 tokens per tile; 16x16-pixel patches).
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .fields import Box, attention_receptive_fields, bounding_box, conv_receptive_fields, sta_connectivity
from .projection import Oblique
from .svg import RAMP, Figure, Track, cells_to_path


__all__ = ['window_sweep', 'receptive_field_growth']


@dataclass(frozen=True)
class Geometry:
    """Square toy canvas: token extent, STA tiling, pixel density, and draw scale."""

    canvas: int  # tokens per side
    tile: int  # tokens per STA tile side
    window_tiles: int  # STA window side in tiles
    px_per_token: int  # pixels per token side
    kernel: int  # convolution kernel side
    cell: float  # drawing units per token
    cols: int = 4  # panels per row

    @property
    def grid(self) -> float:
        return self.canvas * self.cell

    @property
    def panel_w(self) -> float:
        return (FIG_W - 2 * PAD_X) / self.cols

    @property
    def row_pitch(self) -> float:
        """Vertical distance between panel rows: canvas plus title and overhang room."""
        return self.grid + ROW_GAP

    def height(self, panels: int, bottom: float) -> float:
        rows = -(-panels // self.cols)
        return TOP + rows * self.row_pitch - ROW_GAP + bottom

    @property
    def n_tiles(self) -> int:
        return self.canvas // self.tile

    @property
    def n_pixels(self) -> int:
        return self.canvas * self.px_per_token


# Scales roughly double: pixel kernel 1.5 tokens, token kernel 3, STA window 6, dense 12.
# Twelve tokens leave the STA window room to slide between edge clamps.
SWEEP = Geometry(canvas=12, tile=2, window_tiles=3, px_per_token=2, kernel=3, cell=30.0, cols=2)
GROWTH = Geometry(canvas=32, tile=4, window_tiles=3, px_per_token=4, kernel=3, cell=6.0)

# Seconds per swept window, and the pause opening each cycle. Panels loop
# independently for legibility, not to scale.
STA_STEP, TOKEN_STEP, PIXEL_STEP = 0.4, 0.15, 0.08
HOLD = 3.0

FIG_W = 976.0
PAD_X = 16.0
TOP = 144.0
ROW_GAP = 116.0


@dataclass(frozen=True)
class _Panel:
    title: str
    subtitle: str


def _panels(geo: Geometry) -> tuple[_Panel, ...]:
    return (
        _Panel('Dense attention', 'SDPA: every query reads every key'),
        _Panel('Sliding tile attention',
               f'{geo.window_tiles}×{geo.window_tiles}-tile windows, {geo.tile}×{geo.tile}-token tiles'),
        _Panel('Token-grid convolution', f'{geo.kernel}×{geo.kernel} kernel over tokens'),
        _Panel('Pixel convolution',
               f'{geo.kernel}×{geo.kernel} kernel, {geo.px_per_token}×{geo.px_per_token} pixels per token'),
    )


def _origin(geo: Geometry, panel: int) -> tuple[float, float]:
    row, col = divmod(panel, geo.cols)
    return _center(geo, panel) - geo.grid / 2, TOP + row * geo.row_pitch


def _center(geo: Geometry, panel: int) -> float:
    return PAD_X + (panel % geo.cols + 0.5) * geo.panel_w


def _lines(x0: float, y0: float, size: float, count: int) -> str:
    """Interior lines splitting a ``size`` square into ``count`` bands per axis."""
    step = size / count
    parts = []
    for i in range(1, count):
        parts.append(f'M{x0 + i * step:g} {y0:g}v{size:g}')
        parts.append(f'M{x0:g} {y0 + i * step:g}h{size:g}')
    return ''.join(parts)


def _heading(fig: Figure, heading: str, caption: str) -> None:
    fig.text(PAD_X + 4, 26, heading, size=16, anchor='start', weight=600)
    fig.text(PAD_X + 4, 45, caption, cls='muted', size=12, anchor='start')


def _panel_title(fig: Figure, geo: Geometry, index: int, top: float) -> None:
    """Panel title and subtitle above a canvas whose screen top is ``top``."""
    panel = _panels(geo)[index]
    fig.text(_center(geo, index), top - 58, panel.title, size=13, weight=600)
    fig.text(_center(geo, index), top - 42, panel.subtitle, cls='muted', size=10.5)


def _panel_base(fig: Figure, geo: Geometry, index: int, *, pixels: bool = False, title: bool = True) -> None:
    """Title, canvas, and grid lines; drawn under the highlighted regions."""
    x0, y0 = _origin(geo, index)
    if title:
        _panel_title(fig, geo, index, y0)
    fig.rect(x0, y0, geo.grid, geo.grid, 'canvas')
    if pixels:
        fig.path(_lines(x0, y0, geo.grid, geo.n_pixels), 's-grid', stroke_width=0.75)


def _panel_lines(fig: Figure, geo: Geometry, index: int, *, tiles: bool, tokens: bool = True) -> None:
    """Optional token and tile lines, and border; drawn over region fills."""
    x0, y0 = _origin(geo, index)
    if tokens:
        fig.path(_lines(x0, y0, geo.grid, geo.canvas), 's-grid', stroke_width=0.75)
    if tiles:
        fig.path(_lines(x0, y0, geo.grid, geo.n_tiles), 's-tile', stroke_width=1.25)
    fig.rect(x0, y0, geo.grid, geo.grid, 's-tile', stroke_width=1.25)


def _region(fig: Figure, x: float, y: float, w: float, h: float, role: str, *, edge: bool) -> None:
    """Query groups are hatched over the context tint, so overlap stays visible."""
    if edge:
        cls, width = ('s-query', 2) if role == 'query' else ('s-window-edge', 1.25)
        fig.rect(x, y, w, h, cls, stroke_width=width)
    elif role == 'query':
        fig.rect(x, y, w, h, 'hatch', fill='url(#hatch)')
    else:
        fig.rect(x, y, w, h, 'window')


def _sweep(fig: Figure, t: float | None, step: float, slots: int, scale: float,
           x0: float, y0: float, regions: list[tuple[str, float, float, float]], *,
           edge: bool, offsets: list[int] | None = None) -> None:
    """Regions ``(role, dx, dy, size)`` swept over a ``slots`` x ``slots`` raster.

    ``offsets[i]`` gives the drawn offset at raster position ``i`` along each
    axis (default ``i``); both axes share it because the canvases are square.
    """
    offsets = list(range(slots)) if offsets is None else offsets
    raster = [(offsets[x] * scale, offsets[y] * scale) for y in range(slots) for x in range(slots)]
    fig.open_track(Track(raster, step, HOLD), t)
    for role, dx, dy, size in regions:
        _region(fig, x0 + dx * scale, y0 + dy * scale, size * scale, size * scale, role, edge=edge)
    fig.close()


def _canvas_clip(fig: Figure, geo: Geometry, index: int) -> None:
    """Define clip path ``canvas{index}`` covering panel ``index``'s canvas."""
    x0, y0 = _origin(geo, index)
    fig.add_def(f'<clipPath id="canvas{index}"><rect x="{x0:g}" y="{y0:g}" '
                f'width="{geo.grid:g}" height="{geo.grid:g}"/></clipPath>')


def _clipped(fig: Figure, index: int, draw: Callable[[], None]) -> None:
    """Run ``draw`` inside the clip defined by :func:`_canvas_clip`."""
    fig.add(f'<g clip-path="url(#canvas{index})">')
    draw()
    fig.close()


def _sta_window_starts(geo: Geometry, connectivity: torch.Tensor) -> list[int]:
    """Window start (tokens) per query tile along x, checked to be separable."""
    boxes: dict[tuple[int, int], Box] = {}
    for ty in range(geo.n_tiles):
        for tx in range(geo.n_tiles):
            query = ty * geo.tile * geo.canvas + tx * geo.tile
            boxes[tx, ty] = bounding_box(connectivity[query].view(geo.canvas, geo.canvas))
    starts = [boxes[tx, 0].x0 for tx in range(geo.n_tiles)]
    if any(box.x0 != starts[tx] or box.y0 != starts[ty] for (tx, ty), box in boxes.items()):
        raise AssertionError('STA windows are not separable per axis')
    return starts


def window_sweep(*, t: float | None = None, dark: bool | None = None, oblique: Oblique | None = None) -> str:
    """How four layer types see one canvas: query groups and the context they read.

    Pass ``t`` (seconds) to freeze a frame, ``dark`` to force a theme, and
    ``oblique`` to draw each canvas as a floor in that projection.
    """
    geo = SWEEP
    pitch = geo.row_pitch if oblique is None else oblique.footprint(geo.grid)[1] + ROW_GAP
    rows = -(-4 // geo.cols)
    fig = Figure(FIG_W, TOP + rows * pitch - ROW_GAP + 66, 'How four layer types see one canvas',
                 f'One layer each of dense attention, sliding tile attention, token-grid convolution '
                 f'and pixel convolution on the same {geo.canvas}x{geo.canvas} token canvas. Hatched '
                 'regions are query groups computed together; tinted regions are the context they read. '
                 'For dense attention the two coincide. Sizes are illustrative examples.')
    fig.add_def('<pattern id="hatch" width="4" height="4" patternUnits="userSpaceOnUse" '
                'patternTransform="rotate(45)"><rect width="4" height="4" class="window"/>'
                '<rect width="2" height="4" class="query"/></pattern>')
    _heading(fig, 'How four layer types see one canvas',
             f'An example layer of each type over the same {geo.canvas}×{geo.canvas}-token canvas. '
             'Hatched query groups are computed together and read the tinted context.')
    fig.text(PAD_X + 4, 63, 'Canvas, tile, window, kernel and pixel sizes are illustrative, '
             'not recommended configurations.', cls='muted', size=12, anchor='start')

    connectivity = sta_connectivity((geo.canvas,) * 2, (geo.tile,) * 2, (geo.window_tiles,) * 2)
    starts = _sta_window_starts(geo, connectivity)
    half = geo.kernel // 2
    _canvas_clip(fig, geo, 2)
    _canvas_clip(fig, geo, 3)
    sweeps = (
        None,
        # Windows clamp inward at the canvas edge, so they track the query tile only in the interior.
        lambda edge: (
            _sweep(fig, t, STA_STEP, geo.n_tiles, geo.cell, *_origin(geo, 1),
                   [('context', 0, 0, geo.window_tiles * geo.tile)], edge=edge, offsets=starts),
            _sweep(fig, t, STA_STEP, geo.n_tiles, geo.cell * geo.tile, *_origin(geo, 1),
                   [('query', 0, 0, 1)], edge=edge),
        ),
        # Zero-padded convolutions run past the canvas edge instead of clamping; clip the padding.
        lambda edge: _clipped(fig, 2, lambda: _sweep(
            fig, t, TOKEN_STEP, geo.canvas, geo.cell, *_origin(geo, 2),
            [('context', -half, -half, geo.kernel), ('query', 0, 0, 1)], edge=edge)),
        lambda edge: _clipped(fig, 3, lambda: _sweep(
            fig, t, PIXEL_STEP, geo.n_pixels, geo.cell / geo.px_per_token, *_origin(geo, 3),
            [('context', -half, -half, geo.kernel), ('query', 0, 0, 1)], edge=edge)),
    )

    for index, sweep in enumerate(sweeps):
        x0, y0 = _origin(geo, index)
        top = TOP + (index // geo.cols) * pitch
        _panel_title(fig, geo, index, top)
        if oblique is not None:
            oblique.open(fig, (x0, y0), (oblique.anchor_for_center(_center(geo, index), geo.grid), top))
        _panel_base(fig, geo, index, pixels=index == 3, title=False)
        if sweep is None:
            _region(fig, x0, y0, geo.grid, geo.grid, 'query', edge=False)
        else:
            sweep(False)
        _panel_lines(fig, geo, index, tiles=index == 1, tokens=index != 3)
        if sweep is None:
            _region(fig, x0, y0, geo.grid, geo.grid, 'query', edge=True)
        else:
            sweep(True)
        if oblique is not None:
            fig.close()

    _legend(fig, [('hatch', 'query group'), ('window', 'context read')],
                  tile_label=f'STA tile ({geo.tile}×{geo.tile} tokens)')
    return fig.to_svg(dark=dark)


def receptive_field_growth(*, layers: int = 6, dark: bool | None = None) -> str:
    """Static map of when each input first reaches one query, layer by layer."""
    if not 1 <= layers <= len(RAMP):
        raise ValueError(f'layers must be in [1, {len(RAMP)}]')
    geo = GROWTH
    fig = Figure(FIG_W, geo.height(4, 80), 'Receptive field growth with depth',
                 f'Inputs reaching one query after 1 to {layers} stacked layers of dense attention, '
                 'sliding tile attention, token-grid convolution and pixel convolution on the same '
                 f'{geo.canvas}x{geo.canvas} token canvas, shaded by the first layer that reaches them.')
    _heading(fig, 'Receptive field growth with depth',
             'Shade: the first layer at which an input can influence the marked query.')

    qx, qy = 13, 14  # query token, inside tile (3, 3)
    sta = sta_connectivity((geo.canvas,) * 2, (geo.tile,) * 2, (geo.window_tiles,) * 2)
    dense = torch.ones(geo.canvas ** 2, geo.canvas ** 2, dtype=torch.bool)
    pixel_query = (qx * geo.px_per_token + 1, qy * geo.px_per_token + 2)
    query_index = qy * geo.canvas + qx
    fields = [
        [f.view(geo.canvas, geo.canvas) for f in attention_receptive_fields(dense, query_index, layers)],
        [f.view(geo.canvas, geo.canvas) for f in attention_receptive_fields(sta, query_index, layers)],
        conv_receptive_fields((geo.canvas,) * 2, (qx, qy), geo.kernel, layers),
        conv_receptive_fields((geo.n_pixels,) * 2, pixel_query, geo.kernel, layers),
    ]

    for index, stack in enumerate(fields):
        _panel_base(fig, geo, index)
        x0, y0 = _origin(geo, index)
        scale = geo.cell / geo.px_per_token if index == 3 else geo.cell
        for layer in reversed(range(layers)):
            fig.path(cells_to_path(stack[layer].tolist(), x0, y0, scale), f'ramp{layer}')
        query = pixel_query if index == 3 else (qx, qy)
        fig.rect(x0 + query[0] * scale, y0 + query[1] * scale, scale, scale, 'ink')
        _panel_lines(fig, geo, index, tiles=index == 1)
        fig.text(_center(geo, index), y0 + geo.grid + 26, _coverage(geo, stack, index), size=11.5)

    _legend(fig, [(f'ramp{i}', f'{i + 1}') for i in range(layers)], prefix='layer',
            tile_label=f'STA tile ({geo.tile}×{geo.tile} tokens)')
    return fig.to_svg(dark=dark)


def _coverage(geo: Geometry, stack: list[torch.Tensor], index: int) -> str:
    full = [bool(f.all()) for f in stack]
    if any(full):
        first = full.index(True) + 1
        return f'whole grid after {first} layer{"s" if first > 1 else ""}'
    box = bounding_box(stack[-1], exact=False)
    if index == 3:
        return f'{box.width}×{box.height} px ({box.width / geo.px_per_token:.1f} tokens) after {len(stack)} layers'
    return f'{box.width}×{box.height} tokens after {len(stack)} layers'


def _legend(fig: Figure, entries: list[tuple[str, str]], *, prefix: str = '', tile_label: str = '') -> None:
    y = fig.height - 20
    x = PAD_X + 4
    if prefix:
        fig.text(x, y + 4, prefix, cls='muted', size=11, anchor='start')
        x += 38
    for cls, label in entries:
        if cls == 'hatch':
            fig.rect(x, y - 6, 12, 12, cls, fill='url(#hatch)')
            fig.rect(x, y - 6, 12, 12, 's-query', stroke_width=1.5)
        else:
            fig.rect(x, y - 6, 12, 12, cls, rx=2)
        fig.text(x + 17, y + 4, label, cls='muted', size=11, anchor='start')
        x += 26 + 6.2 * len(label)
    if tile_label:
        x += 10
        fig.rect(x, y - 6, 12, 12, 's-tile', stroke_width=1.5)
        fig.text(x + 17, y + 4, tile_label, cls='muted', size=11, anchor='start')
