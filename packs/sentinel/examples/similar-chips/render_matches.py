# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the query chip and its matches as one picture. Runs inside the pipeline image.

    python render_matches.py MATCHES.json SCENES_DIR OUT.png

show-matches.sh runs it. cuGeo decodes the chips' windows of the red, green and blue bands
on the GPU, at the stored pixel positions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cupy as cp
import numpy as np
from cugeo.raster import open as open_raster
from cugeo.raster.windows import Window
from PIL import Image, ImageDraw

SHOWN = 192  # pixels per drawn chip
LABEL = 28
COLUMNS = 5


def true_color(metadata: Path, windows: list[tuple[int, int, int]]) -> list[np.ndarray]:
    """Each window (row, column, size) of one scene as an 8-bit red, green and blue image."""
    bands = []
    # A windowed read needs its own CUDA stream.
    with open_raster(metadata) as product, cp.cuda.Stream(non_blocking=True) as stream:
        for band in ("B04", "B03", "B02"):
            with product.open_band(band, resolution_metres=10) as reader:
                chips = []
                for row, col, size in windows:
                    pixels = cp.empty((size, size), dtype="uint16")
                    reader.read(
                        1,
                        window=Window(col, row, size, size),
                        out=pixels,
                        backend="nvjpeg2k",
                        overview_policy="base",
                        stream=stream,
                    )
                    chips.append(pixels)
                bands.append(chips)
        stream.synchronize()
    pictures = []
    for red, green, blue in zip(*bands, strict=True):
        # L2A stores reflectance times 10000 plus 1000; stretch 0 to 0.25 for display.
        raw = cp.stack((red, green, blue), -1).astype("float32")
        scaled = cp.clip((raw - 1000) / 2500, 0, 1) ** 0.6
        pictures.append(cp.asnumpy((scaled * 255).astype("uint8")))
    return pictures


def main() -> None:
    matches_file, scenes_dir, out_file = (Path(arg) for arg in sys.argv[1:4])
    document = json.loads(matches_file.read_text(encoding="utf-8"))
    chips = [{**document["query"], "title": "query"}] + [
        {**match, "title": f"{place}"} for place, match in enumerate(document["matches"], start=1)
    ]
    # Decode only the chips' windows, one scene at a time.
    by_scene: dict[str, list[int]] = {}
    for index, chip in enumerate(chips):
        by_scene.setdefault(chip["product_name"], []).append(index)
    pictures: dict[int, np.ndarray] = {}
    for product, indexes in by_scene.items():
        windows = [
            (chips[i]["chip_row"], chips[i]["chip_col"], chips[i].get("chip_size", 128))
            for i in indexes
        ]
        decoded = true_color(scenes_dir / product / "MTD_MSIL2A.xml", windows)
        pictures.update(zip(indexes, decoded, strict=True))
    rows = -(-len(chips) // COLUMNS)
    sheet = Image.new("RGB", (COLUMNS * (SHOWN + 4), rows * (SHOWN + LABEL)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, chip in enumerate(chips):
        picture = Image.fromarray(pictures[index])
        x, y = (index % COLUMNS) * (SHOWN + 4), (index // COLUMNS) * (SHOWN + LABEL)
        sheet.paste(picture.resize((SHOWN, SHOWN), Image.NEAREST), (x, y + LABEL))
        day = chip.get("sensing_time", "")[:10]
        draw.text((x + 2, y + 2), f"{chip['title']}  {day}", fill="black")
        draw.text(
            (x + 2, y + 14), f"{chip['center_lat']:.4f}, {chip['center_lon']:.4f}", fill="black"
        )
    sheet.save(out_file)
    print(f"{len(chips)} chips drawn")


if __name__ == "__main__":
    main()
