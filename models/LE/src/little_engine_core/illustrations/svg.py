# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal SVG authoring: themed stylesheet, flipbook tracks, and PNG export.

Figures are plain strings so assets stay small, diffable, and dependency-free.
Animation uses CSS keyframes, which browsers run inside ``<img>``-embedded SVGs
(as in rendered READMEs); scripts would not run there. Every animated element
can instead be frozen at a time ``t``, which is how PNG previews and frames are
produced, since rasterizers ignore CSS animation.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape


__all__ = ['THEMES', 'Track', 'Motion', 'Figure', 'cells_to_path', 'render_png']


# Class -> (light, dark) fill/stroke colours. Visual clarity first; NVIDIA green
# marks the operation under discussion.
THEMES: dict[str, tuple[str, str]] = {
    'bg': ('#ffffff', '#161616'),
    'ink': ('#1a1a1a', '#ececec'),
    'muted': ('#6b6b6b', '#9a9a9a'),
    'canvas': ('#f1f1ef', '#232323'),
    'grid': ('#d4d4d0', '#3a3a3a'),
    'tile': ('#8c8c88', '#7a7a7a'),
    'query': ('#76b900', '#76b900'),
    'window': ('#c9e59a', '#3d5c08'),
    'window-edge': ('#4b7600', '#9bd62e'),
    'panel': ('#ecece8', '#2a2a2a'),
    'readout': ('#5d6872', '#a3afba'),
    'readout1': ('#3d6f96', '#78acd6'),
    'readout2': ('#1d5c9e', '#4fa3ec'),
    'zero': ('#a6a6a2', '#5e5e5e'),
}

# Sequential ramp for "first reached at layer i": salient early, receding later.
RAMP: tuple[tuple[str, str], ...] = (
    ('#3d6300', '#b5e655'),
    ('#5c8f00', '#8cc21c'),
    ('#82b81f', '#6a9a0e'),
    ('#a8cf5e', '#4f7608'),
    ('#c8e19b', '#3a5707'),
    ('#e2efcb', '#2b3f08'),
)


def _stylesheet(dark: bool | None) -> str:
    """CSS for all theme classes; ``dark=None`` follows the viewer's preference."""
    entries = dict(THEMES)
    entries.update({f'ramp{i}': colours for i, colours in enumerate(RAMP)})

    def rules(index: int) -> str:
        out = []
        for name, colours in entries.items():
            out.append(f'.{name}{{fill:{colours[index]}}}')
            out.append(f'.s-{name}{{stroke:{colours[index]};fill:none}}')
        return ''.join(out)

    # Strokes inside projected sheets keep their on-screen width.
    common = '.floor *{vector-effect:non-scaling-stroke}'
    if dark is None:
        return (common + rules(0) + '@media (prefers-color-scheme:dark){' + rules(1) + '}'
                + '@media (prefers-reduced-motion:reduce){*{animation-play-state:paused!important}}')
    return common + rules(1 if dark else 0)


@dataclass(frozen=True)
class Track:
    """A discrete translation flipbook: ``offsets[i]`` holds for one ``step``.

    The first offset holds for ``hold`` extra seconds, so each cycle opens on
    a pause long enough to read the starting state before the sweep begins.
    """

    offsets: Sequence[tuple[float, float]]
    step: float
    hold: float = 0.0

    @property
    def period(self) -> float:
        return self.hold + self.step * len(self.offsets)

    def start(self, slot: int) -> float:
        """Start time of ``slot`` within a cycle, in seconds."""
        return 0.0 if slot == 0 else self.hold + self.step * slot

    def at(self, t: float) -> tuple[float, float]:
        elapsed = (t % self.period) - self.hold
        slot = max(0, int(elapsed // self.step))
        return self.offsets[min(slot, len(self.offsets) - 1)]


# Motion keyframe defaults: translation, scale about the local origin, opacity, and
# for animated floor projections, horizontal skew (degrees) and a vertical scale factor.
_MOTION_DEFAULTS = {'x': 0.0, 'y': 0.0, 's': 1.0, 'o': 1.0, 'k': 0.0, 'v': 1.0}
_EASE = 'cubic-bezier(.45,0,.55,1)'


@dataclass(frozen=True)
class Motion:
    """Eased keyframes of ``x``, ``y``, ``s`` (scale), and ``o`` (opacity) on a loop.

    ``k`` (skewX, degrees) and ``v`` (extra vertical scale) express an oblique
    floor projection as ``translate skewX scale``; CSS interpolates each term
    linearly, exactly as :meth:`at` does, so a floor can un-skew to top-down.

    Each key is ``(time, values)``; unspecified values carry forward from the
    previous key (or the defaults), and values before the first key equal it.
    Segments ease in and out, so a repeated value holds; ``discrete`` motions
    instead jump at each key and hold. Scaling is about the local origin: draw
    scalable content at ``(0, 0)`` and place it with ``x``/``y``.
    """

    period: float
    keys: tuple[tuple[float, dict[str, float]], ...]
    discrete: bool = False

    def frames(self) -> list[tuple[float, dict[str, float]]]:
        state, frames = dict(_MOTION_DEFAULTS), []
        for time, values in sorted(self.keys, key=lambda key: key[0]):
            if not 0 <= time <= self.period:
                raise ValueError(f'key time {time} outside [0, {self.period}]')
            state = {**state, **values}
            frames.append((time, state))
        if frames[0][0] > 0:
            frames.insert(0, (0.0, frames[0][1]))
        return frames

    def at(self, t: float) -> dict[str, float]:
        frames, t = self.frames(), t % self.period
        for (t0, a), (t1, b) in zip(frames, frames[1:]):
            if t < t1:
                if self.discrete:
                    return a
                u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                u = u * u * (3 - 2 * u)  # close to the CSS easing curve
                return {key: a[key] + (b[key] - a[key]) * u for key in a}
        return frames[-1][1]


def _motion_transform(state: dict[str, float], unit: str = '', projected: bool = False) -> str:
    """SVG attribute syntax without ``unit``; CSS property syntax with ``unit='px'``."""
    sep = ',' if unit else ' '
    out = f'translate({state["x"]:g}{unit}{sep}{state["y"]:g}{unit})'
    if projected:
        return out + f' skewX({state["k"]:g}{"deg" if unit else ""}) scale({state["s"]:g}{sep}{state["s"] * state["v"]:g})'
    return out + f' scale({state["s"]:g})'


@dataclass
class Figure:
    """Accumulates SVG elements and the keyframes their tracks need."""

    width: float
    height: float
    title: str
    description: str = ''
    _body: list[str] = field(default_factory=list)
    _keyframes: list[str] = field(default_factory=list)
    _defs: list[str] = field(default_factory=list)

    def add_def(self, element: str) -> None:
        """Add a ``<defs>`` entry, such as a pattern referenced by ``url(#id)``."""
        self._defs.append(element)

    def add(self, element: str) -> None:
        self._body.append(element)

    def rect(self, x: float, y: float, w: float, h: float, cls: str, **attrs: object) -> None:
        self.add(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"{_attrs(attrs)}/>')

    def line(self, x1: float, y1: float, x2: float, y2: float, cls: str, width: float = 1) -> None:
        self.add(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" class="s-{cls}" stroke-width="{width:g}"/>')

    def path(self, d: str, cls: str, **attrs: object) -> None:
        self.add(f'<path d="{d}" class="{cls}"{_attrs(attrs)}/>')

    def text(self, x: float, y: float, content: str, cls: str = 'ink', size: float = 13,
             anchor: str = 'middle', weight: int = 400) -> None:
        self.add(f'<text x="{x:g}" y="{y:g}" class="{cls}" font-size="{size:g}" '
                 f'text-anchor="{anchor}" font-weight="{weight}">{escape(content)}</text>')

    def open_track(self, track: Track, t: float | None) -> None:
        """Open a ``<g>`` that follows ``track``; frozen at ``t`` when given."""
        if t is not None:
            dx, dy = track.at(t)
            self.add(f'<g transform="translate({dx:g} {dy:g})">')
            return
        name = f'k{len(self._keyframes)}'
        frames = ''.join(
            f'{100 * track.start(i) / track.period:.4f}%{{transform:translate({dx:g}px,{dy:g}px)}}'
            for i, (dx, dy) in enumerate(track.offsets)
        )
        last = track.offsets[-1]
        frames += f'100%{{transform:translate({last[0]:g}px,{last[1]:g}px)}}'
        self._keyframes.append(f'@keyframes {name}{{{frames}}}'
                               f'.{name}{{animation:{name} {track.period:g}s step-end infinite}}')
        self.add(f'<g class="{name}">')

    def open_motion(self, motion: Motion, t: float | None) -> None:
        """Open a ``<g>`` that follows ``motion``; frozen at ``t`` when given."""
        frames = motion.frames()
        projected = any(state['k'] != 0 or state['v'] != 1 for _, state in frames)
        if t is not None:
            state = motion.at(t)
            self.add(f'<g transform="{_motion_transform(state, projected=projected)}" '
                     f'opacity="{state["o"]:.4g}">')
            return
        name = f'k{len(self._keyframes)}'
        if frames[-1][0] < motion.period:
            frames.append((motion.period, frames[-1][1]))
        steps = ''.join(
            f'{100 * time / motion.period:.4f}%{{transform:{_motion_transform(state, "px", projected)};'
            f'opacity:{state["o"]:.4g};animation-timing-function:{"step-end" if motion.discrete else _EASE}}}'
            for time, state in frames
        )
        self._keyframes.append(f'@keyframes {name}{{{steps}}}'
                               f'.{name}{{animation:{name} {motion.period:g}s linear infinite}}')
        self.add(f'<g class="{name}">')

    def close(self) -> None:
        self.add('</g>')

    def to_svg(self, *, dark: bool | None = None) -> str:
        style = _stylesheet(dark) + ''.join(self._keyframes)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width:g}" height="{self.height:g}" '
            f'viewBox="0 0 {self.width:g} {self.height:g}" role="img" '
            f'font-family="Inter, Helvetica, Arial, sans-serif">'
            f'<title>{escape(self.title)}</title><desc>{escape(self.description)}</desc>'
            f'<style>{style}</style><defs>{"".join(self._defs)}</defs>'
            f'<rect width="100%" height="100%" rx="10" class="bg"/>'
            + ''.join(self._body) + '</svg>\n'
        )


def _attrs(attrs: dict[str, object]) -> str:
    return ''.join(f' {key.replace("_", "-")}="{value}"' for key, value in attrs.items())


def cells_to_path(mask: Sequence[Sequence[bool]], x0: float, y0: float, cell: float) -> str:
    """Path covering the true cells of a row-major ``[y][x]`` mask, as row runs."""
    parts = []
    for row, values in enumerate(mask):
        col = 0
        while col < len(values):
            if not values[col]:
                col += 1
                continue
            start = col
            while col < len(values) and values[col]:
                col += 1
            parts.append(f'M{x0 + start * cell:g} {y0 + row * cell:g}'
                         f'h{(col - start) * cell:g}v{cell:g}h{-(col - start) * cell:g}z')
    return ''.join(parts)


def render_png(
    svg: str, *, zoom: float = 2.0, font_dirs: Sequence[str] | None = None,
    sans_serif: str | None = None,
) -> bytes:
    """Rasterize a (frozen) SVG with resvg; requires the ``illustrations`` extra.

    resvg ignores CSS animation and media queries; render a figure frozen at a
    time with an explicit theme. Text needs system fonts or ``font_dirs``;
    ``sans_serif`` names the fallback family when Inter/Helvetica/Arial are absent.
    """
    try:
        import resvg_py
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError('PNG export needs: pip install "little-engine-core[illustrations]"') from error
    return bytes(resvg_py.svg_to_bytes(
        svg_string=svg, zoom=zoom, font_dirs=list(font_dirs) if font_dirs else None,
        sans_serif_family=sans_serif,
    ))
