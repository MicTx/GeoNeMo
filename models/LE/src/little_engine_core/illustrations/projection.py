# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Oblique "floor" projection: flat token sheets drawn as stacked horizontal floors.

A floor is an affine image of a flat sheet: ``x`` stays horizontal, ``y``
recedes, and ``w`` slices stack vertically. Anything drawn in flat sheet
coordinates (grids, hatching, clips, animated tracks) can be wrapped in
:meth:`Oblique.open` unchanged. Strokes keep their screen width via the
stylesheet's ``.floor`` rule.
"""

from dataclasses import dataclass
import math

from .svg import Figure


__all__ = ['Oblique']


@dataclass(frozen=True)
class Oblique:
    """Sheet-to-screen map: ``scale`` overall, ``shear`` and ``depth`` per unit of ``y``.

    Negative ``shear`` shifts nearer rows left, so the receding axis points up
    and to the right.
    """

    scale: float = 1.0
    shear: float = -0.5
    depth: float = 0.42

    def footprint(self, size: float) -> tuple[float, float]:
        """Screen width and height of a ``size`` square sheet."""
        return self.scale * size * (1 + abs(self.shear)), self.scale * size * self.depth

    def anchor_for_center(self, center_x: float, size: float) -> float:
        """Screen x of the sheet's back-left corner that centres its footprint."""
        return center_x - self.scale * size * (1 + self.shear) / 2

    def open(self, fig: Figure, sheet: tuple[float, float], screen: tuple[float, float]) -> None:
        """Open a floor group mapping sheet point ``sheet`` to screen point ``screen``."""
        s, (x0, y0), (sx, sy) = self.scale, sheet, screen
        a, c, d = s, s * self.shear, s * self.depth
        fig.add(f'<g class="floor" transform="matrix({a:g} 0 {c:g} {d:g} '
                f'{sx - a * x0 - c * y0:g} {sy - d * y0:g})">')

    def project(self, point: tuple[float, float], sheet: tuple[float, float],
                screen: tuple[float, float]) -> tuple[float, float]:
        """Screen position of sheet ``point`` for a floor opened with ``sheet`` -> ``screen``."""
        u, v = point[0] - sheet[0], point[1] - sheet[1]
        return (screen[0] + self.scale * (u + self.shear * v), screen[1] + self.scale * self.depth * v)

    def state(self, screen: tuple[float, float]) -> dict[str, float]:
        """Motion values placing sheet origin ``(0, 0)`` at ``screen`` in this projection."""
        return {'x': screen[0], 'y': screen[1], 'k': math.degrees(math.atan(self.shear / self.depth)),
                's': self.scale, 'v': self.depth}

    def lift(self, height: float) -> tuple[float, float]:
        """Sheet-space vector that appears as a straight rise of ``height`` on screen."""
        dv = -height / (self.scale * self.depth)
        return -self.shear * dv, dv
