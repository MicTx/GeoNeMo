# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared pieces of the animated architecture figures: fades, captions, chip moves, the head.

Each animation owns its timeline as module constants; these helpers take the
period and the relevant times explicitly so the figures stay independent.
"""

from collections.abc import Callable, Sequence

from .figures import FIG_W, PAD_X
from .projection import Oblique
from .svg import Figure, Motion


__all__ = ['HEAD_X', 'visible', 'drop_keys', 'add_defs', 'captions', 'chip_offset', 'cls_chip',
           'layer_strip', 'classifier_head', 'sweep', 'prism', 'masked_marks']

HEAD_X = PAD_X + 0.46 * FIG_W  # left edge of the classifier head
_HEAD_W, _HEAD_H = 150.0, 58.0


def visible(period: float, *spans: tuple[float, float], fade: float = 0.3) -> Motion:
    """Opacity 0 outside ``spans``, fading in and out over ``fade`` seconds."""
    keys: list[tuple[float, dict[str, float]]] = [(0.0, {'o': 0.0})]
    for on, off in spans:
        keys += [(on, {'o': 0.0}), (on + fade, {'o': 1.0}), (off, {'o': 1.0}), (off + fade, {'o': 0.0})]
    return Motion(period, tuple(keys))


def drop_keys(drop: tuple[float, float], restore: tuple[float, float],
              opacity: float = 1.0) -> tuple[tuple[float, dict[str, float]], ...]:
    """Motion keys: fall away from ``opacity`` during ``drop``; snap back hidden, fade in during ``restore``."""
    return ((drop[0], {'o': opacity, 'y': 0.0}), (drop[1], {'o': 0.0, 'y': 70.0}),
            (restore[0], {'o': 0.0, 'y': 70.0}), (restore[0] + 0.05, {'y': 0.0}), (restore[1], {'o': 1.0}))


def add_defs(fig: Figure) -> None:
    """Hatch pattern for query groups and an arrowhead marker."""
    fig.add_def('<pattern id="hatch" width="4" height="4" patternUnits="userSpaceOnUse" '
                'patternTransform="rotate(45)"><rect width="4" height="4" class="window"/>'
                '<rect width="2" height="4" class="query"/></pattern>')
    fig.add_def('<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                'markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" class="muted"/></marker>')


def captions(fig: Figure, t: float | None, period: float, title: str,
             beats: Sequence[tuple[float, float, str]]) -> None:
    """Fixed title with one caption per beat, crossfading at beat boundaries."""
    fig.text(PAD_X + 4, 26, title, size=16, anchor='start', weight=600)
    for start, end, caption in beats:
        fig.open_motion(visible(period, (start, end - 0.3)), t)
        fig.text(PAD_X + 4, 46, caption, cls='muted', size=12.5, anchor='start')
        fig.close()


def chip_offset(oblique: Oblique, sheet: tuple[float, float], screen: tuple[float, float],
                box: tuple[float, float, float], middle: float) -> tuple[float, float, list[tuple[float, float]]]:
    """Screen move bringing a floor chip ``(x0, y0, size)`` beside the head at height ``middle``.

    Returns ``(dx, dy, corners)``, with the chip's projected corners before the move.
    """
    x0, y0, size = box
    corners = [oblique.project(p, sheet, screen)
               for p in ((x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size))]
    right = max(x for x, _ in corners)
    centre_y = sum(y for _, y in corners) / 4
    return HEAD_X - 40 - right, middle - centre_y, corners


def cls_chip(fig: Figure, t: float | None, period: float, oblique: Oblique, sheet: tuple[float, float],
             screen: tuple[float, float], box: tuple[float, float, float], middle: float, *,
             enter: tuple[float, float], colours: Sequence[tuple[float, str]],
             engaged: Sequence[tuple[float, float]], head: float, reset: tuple[float, float],
             dim: Sequence[tuple[float, float]] = ()) -> None:
    """A CLS token on a floor: slides in, updates, joins query groups, then moves to the head.

    ``colours`` are ``(time, class)`` layers that fade in and hold until ``reset``;
    ``engaged`` spans hatch the chip as part of a query group; ``dim`` spans fade
    it back while it sits out a layer. The chip reaches the head about 1.7 s
    after ``head``, matching :func:`classifier_head`.
    """
    x0, y0, size = box
    dx, dy, corners = chip_offset(oblique, sheet, screen, box, middle)
    fig.open_motion(Motion(period, ((0.0, {'x': 0.0, 'y': 0.0}), (head + 0.1, {'x': 0.0, 'y': 0.0}),
                                    (head + 1.7, {'x': dx, 'y': dy}), (reset[1], {'x': dx, 'y': dy}),
                                    (reset[1] + 0.1, {'x': 0.0, 'y': 0.0}))), t)
    oblique.open(fig, sheet, screen)
    fig.open_motion(Motion(period, ((0.0, {'x': -2 * size}), (enter[0], {'x': -2 * size}),
                                    (enter[1], {'x': 0.0}), (reset[1], {'x': 0.0}),
                                    (reset[1] + 0.1, {'x': -2 * size}))), t)
    if dim:
        keys: list[tuple[float, dict[str, float]]] = [(0.0, {'o': 1.0})]
        for on, off in dim:
            keys += [(on, {'o': 1.0}), (on + 0.3, {'o': 0.35}), (off, {'o': 0.35}), (off + 0.3, {'o': 1.0})]
        fig.open_motion(Motion(period, tuple(keys)), t)
    for on, cls in colours:
        fig.open_motion(visible(period, (on, reset[0])), t)
        fig.rect(x0, y0, size, size, cls)
        fig.rect(x0, y0, size, size, 's-tile', stroke_width=1.25)
        fig.close()
    for span in engaged:
        fig.open_motion(visible(period, span), t)
        fig.rect(x0, y0, size, size, 'hatch', fill='url(#hatch)')
        fig.rect(x0, y0, size, size, 's-query', stroke_width=2)
        fig.close()
    if dim:
        fig.close()
    fig.close()  # entry slide
    fig.close()  # floor
    fig.open_motion(visible(period, (enter[1], reset[0])), t)
    fig.text((corners[2][0] + corners[3][0]) / 2, corners[2][1] + 16, 'CLS token', cls='muted', size=10.5)
    fig.close()
    fig.close()  # move to head


def layer_strip(fig: Figure, t: float | None, period: float, x: float, y: float,
                layers: Sequence[tuple[str, tuple[float, float]]], caption: str) -> None:
    """A row of layer boxes, each highlighted while its ``(start, end)`` span runs."""
    w, h, gap = 44.0, 22.0, 6.0
    for i, (label, span) in enumerate(layers):
        bx = x + i * (w + gap)
        fig.rect(bx, y, w, h, 'panel', rx=4)
        fig.open_motion(visible(period, span, fade=0.15), t)
        fig.rect(bx, y, w, h, 'window', rx=4)
        fig.rect(bx, y, w, h, 's-query', stroke_width=2, rx=4)
        fig.close()
        fig.rect(bx, y, w, h, 's-tile', stroke_width=1, rx=4)
        fig.text(bx + w / 2, y + 15, label, size=10.5, weight=600)
    fig.text(x + len(layers) * (w + gap) + 2, y + 15, '…', cls='muted', size=13, anchor='start')
    fig.text(x, y + h + 15, caption, cls='muted', size=10.5, anchor='start')


def classifier_head(fig: Figure, t: float | None, period: float, start: float, end: float, cy: float) -> None:
    """Head box, arrows, a highlight flash, then class logits; visible from ``start`` to ``end``.

    Times are relative to ``start``, matching a chip that arrives about 1.7 s in.
    """
    head_y = cy - _HEAD_H / 2
    fig.open_motion(visible(period, (start, end)), t)
    fig.rect(HEAD_X, head_y, _HEAD_W, _HEAD_H, 'panel', rx=10)
    fig.rect(HEAD_X, head_y, _HEAD_W, _HEAD_H, 's-tile', stroke_width=1.25, rx=10)
    fig.text(HEAD_X + _HEAD_W / 2, cy - 2, 'classifier head', size=13, weight=600)
    fig.text(HEAD_X + _HEAD_W / 2, cy + 15, 'linear', cls='muted', size=10.5)
    fig.close()
    fig.open_motion(visible(period, (start + 1.6, end)), t)
    fig.add(f'<line x1="{HEAD_X - 34:g}" y1="{cy:g}" x2="{HEAD_X - 4:g}" y2="{cy:g}" class="s-muted" '
            'stroke-width="1.5" marker-end="url(#arrow)"/>')
    fig.close()
    fig.open_motion(visible(period, (start + 2.0, start + 3.0)), t)
    fig.rect(HEAD_X, head_y, _HEAD_W, _HEAD_H, 's-query', stroke_width=2.5, rx=10)
    fig.close()

    bars_x, baseline = HEAD_X + _HEAD_W + 46, cy + 30
    fig.open_motion(visible(period, (start + 2.7, end)), t)
    fig.add(f'<line x1="{HEAD_X + _HEAD_W + 4:g}" y1="{cy:g}" x2="{bars_x - 8:g}" y2="{cy:g}" '
            'class="s-muted" stroke-width="1.5" marker-end="url(#arrow)"/>')
    fig.line(bars_x - 4, baseline, bars_x + 6 * 18, baseline, 'tile', width=1)
    fig.text(bars_x + 3 * 18 - 4, baseline + 16, 'class logits', cls='muted', size=10.5)
    fig.close()
    heights = (16, 28, 54, 22, 10, 34)
    for i, height in enumerate(heights):
        fig.open_motion(visible(period, (start + 3.0 + 0.12 * i, end)), t)
        fig.rect(bars_x + i * 18, baseline - height, 12, height,
                 'readout2' if height == max(heights) else 'tile')
        fig.close()


def sweep(fig: Figure, t: float | None, period: float, span: tuple[float, float], step: float,
          slots: Sequence[tuple[float, float]], draw: Callable[[], None]) -> None:
    """Run ``draw`` (at sheet origin) stepping through offsets ``slots``, visible during ``span``."""
    fig.open_motion(visible(period, span, fade=0.1), t)
    fig.open_motion(Motion(period, tuple((span[0] + i * step, {'x': x, 'y': y})
                                         for i, (x, y) in enumerate(slots)), discrete=True), t)
    draw()
    fig.close()
    fig.close()


def prism(fig: Figure, x0: float, y0: float, x1: float, y1: float, lift: tuple[float, float]) -> None:
    """An STA window rising through stacked w slices: tinted side faces and corner edges."""
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for a, b in ((3, 0), (1, 2), (2, 3)):  # left, right, front faces
        p, q = corners[a], corners[b]
        points = [p, q, (q[0] + lift[0], q[1] + lift[1]), (p[0] + lift[0], p[1] + lift[1])]
        fig.path('M' + 'L'.join(f'{x:g} {y:g}' for x, y in points) + 'Z', 'window', opacity=0.2)
    fig.rect(x0, y0, x1 - x0, y1 - y0, 's-window-edge', stroke_width=1.5)
    for x, y in corners:
        fig.line(x, y, x + lift[0], y + lift[1], 'window-edge', width=1.25)


def masked_marks(fig: Figure, cells: Sequence[tuple[int, int]], cell: float) -> None:
    """An x on each ``(x, y)`` cell: zero padding inside a window, masked out of attention."""
    r = 0.22 * cell
    d = ''.join(f'M{(x + 0.5) * cell - r:g} {(y + 0.5) * cell - r:g}l{2 * r:g} {2 * r:g}'
                f'M{(x + 0.5) * cell + r:g} {(y + 0.5) * cell - r:g}l{-2 * r:g} {2 * r:g}' for x, y in cells)
    fig.path(d, 's-ink', stroke_width=1.25, opacity=0.6)
