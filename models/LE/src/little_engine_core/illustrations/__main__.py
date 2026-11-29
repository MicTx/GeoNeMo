# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write illustration assets: ``python -m little_engine_core.illustrations [--png] [--frames N]``."""

import argparse
import inspect
from pathlib import Path

from . import FIGURES
from .svg import render_png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('docs/figures'), help='asset directory')
    parser.add_argument('--png', action='store_true', help='also write light/dark PNG previews')
    parser.add_argument('--frames', type=int, default=0, help='PNG frames per animated figure (preview only)')
    parser.add_argument('--font-dir', action='append', default=None, help='font directory for PNG text')
    parser.add_argument('--sans-serif', default=None, help='fallback sans-serif family for PNG text')
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name, figure in FIGURES.items():
        path = args.out / f'{name}.svg'
        path.write_text(figure(), encoding='utf-8')
        print(path)
        animated = 't' in inspect.signature(figure).parameters
        if args.png:
            for dark in (False, True):
                kwargs = {'t': 1.37} if animated else {}
                png = args.out / 'preview' / f'{name}.{"dark" if dark else "light"}.png'
                png.parent.mkdir(exist_ok=True)
                png.write_bytes(render_png(figure(dark=dark, **kwargs), font_dirs=args.font_dir, sans_serif=args.sans_serif))
                print(png)
        if animated and args.frames:
            frames = args.out / 'preview' / name
            frames.mkdir(parents=True, exist_ok=True)
            for i in range(args.frames):
                # Golden-ratio sampling avoids aliasing against the nested track periods.
                svg = figure(dark=False, t=60 * ((i * 0.6180339887) % 1))
                (frames / f'{i:03d}.png').write_bytes(render_png(svg, zoom=1, font_dirs=args.font_dir, sans_serif=args.sans_serif))


if __name__ == '__main__':
    main()
