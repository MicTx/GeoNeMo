# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cut a Sentinel-2 true-colour tile into georeferenced PNG chips.

A 10 m tile is 10980x10980 pixels, which no embedding model will accept whole.
Chipping produces retrieval-sized images while preserving the geographic extent
of each one, so a vector hit can be traced back to a place on the ground.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from cugeo.pipeline.geo import bbox_wkt
from cugeo.pipeline.safe import SafeProduct

logger = logging.getLogger(__name__)

MANIFEST_NAME = "chips.jsonl"
NODATA_VALUE = 0


@dataclass(frozen=True)
class ChipSpec:
    """Chipping configuration."""

    size: int = 512
    stride: int | None = None
    max_nodata_fraction: float = 0.10
    limit: int | None = None
    stretch: bool = True
    stretch_percentiles: tuple[float, float] = (2.0, 98.0)

    def __post_init__(self):
        if self.size < 1 or (self.stride is not None and not 1 <= self.stride <= self.size):
            raise ValueError("Chip size must be positive and stride between 1 and size")
        if not 0 <= self.max_nodata_fraction <= 1:
            raise ValueError("max_nodata_fraction must be between 0 and 1")
        if self.limit is not None and self.limit < 1:
            raise ValueError("Chip limit must be positive")
        low, high = self.stretch_percentiles
        if not 0 <= low < high <= 100:
            raise ValueError("Stretch percentiles must be ordered between 0 and 100")

    @property
    def effective_stride(self) -> int:
        return self.stride or self.size


@dataclass(frozen=True)
class Chip:
    """One chip plus everything needed to locate and filter it later."""

    chip_id: str
    chip_file: str
    tile_id: str
    mgrs_tile: str
    sensing_time: str
    sensing_date: str
    spacecraft: str
    epsg: str
    resolution_m: int
    pixel_row: int
    pixel_col: int
    pixel_size: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    west: float
    south: float
    east: float
    north: float
    center_lon: float
    center_lat: float
    bbox_wkt: str
    ground_width_m: float
    nodata_fraction: float
    mean_brightness: float
    cloud_cover_pct: float

    def as_record(self) -> dict[str, object]:
        return asdict(self)


def iter_chips(product: SafeProduct, spec: ChipSpec | None = None) -> Iterator[tuple[Chip, np.ndarray]]:
    """Yield native cugeo-raster TCI windows and their chip records."""
    from cugeo.pipeline.rasterize import iter_raster_chips

    for chip, array, _extra in iter_raster_chips(product, spec):
        yield chip, array


def chip_product(
    product: SafeProduct,
    out_dir: str | Path,
    spec: ChipSpec | None = None,
) -> list[Chip]:
    """Write PNG chips of *product*'s TCI image into *out_dir*.

    Returns the accepted chips and writes a JSON Lines manifest alongside them.
    """
    from cugeo.pipeline.session_log import attach_session_log

    attach_session_log()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    chips: list[Chip] = []
    for chip, array in iter_chips(product, spec):
        Image.fromarray(array).save(out_dir / chip.chip_file, format="PNG", optimize=False)
        chips.append(chip)

    _write_manifest(out_dir / MANIFEST_NAME, chips)
    logger.info("Wrote %d chips to %s", len(chips), out_dir)
    return chips


def _apply_stretch(array: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Rescale each channel so its [low, high] range spans the full 8-bit range."""
    scaled = (array.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _windows(nrows: int, ncols: int, spec: ChipSpec) -> Iterator[tuple[int, int]]:
    """Yield top-left pixel coordinates of every fully-contained window.

    Partial edge windows are dropped so every chip has identical dimensions.
    """
    stride = spec.effective_stride
    for row in range(0, nrows - spec.size + 1, stride):
        for col in range(0, ncols - spec.size + 1, stride):
            yield row, col


def _describe_chip(
    product: SafeProduct,
    transform,
    crs: str,
    row: int,
    col: int,
    size: int,
    nodata_fraction: float,
    mean_brightness: float,
    location,
) -> Chip:
    xs, ys, lons, lats = location
    min_x, min_y, max_x, max_y = float(min(xs[:4])), float(min(ys[:4])), float(max(xs[:4])), float(max(ys[:4]))
    west, south, east, north = map(float, (min(lons[:4]), min(lats[:4]), max(lons[:4]), max(lats[:4])))
    center_lon, center_lat = float(lons[4]), float(lats[4])
    chip_id = f"{product.discriminator}_r{row:05d}_c{col:05d}_s{size}"
    return Chip(
        chip_id=chip_id,
        chip_file=f"{chip_id}.png",
        tile_id=product.tile_id,
        mgrs_tile=product.mgrs_tile,
        sensing_time=product.sensing_time,
        sensing_date=product.sensing_date,
        spacecraft=product.spacecraft,
        epsg=crs,
        resolution_m=10,
        pixel_row=row,
        pixel_col=col,
        pixel_size=size,
        min_x=min_x,
        min_y=min_y,
        max_x=max_x,
        max_y=max_y,
        west=west,
        south=south,
        east=east,
        north=north,
        center_lon=center_lon,
        center_lat=center_lat,
        bbox_wkt=bbox_wkt(west, south, east, north),
        ground_width_m=size * (transform.a**2 + transform.d**2) ** 0.5,
        nodata_fraction=round(nodata_fraction, 6),
        mean_brightness=round(mean_brightness, 3),
        cloud_cover_pct=product.cloud_cover_pct,
    )


def _write_manifest(path: Path, chips: list[Chip]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for chip in chips:
            handle.write(json.dumps(chip.as_record()) + "\n")


def read_manifest(chips_dir: str | Path) -> list[dict[str, object]]:
    """Load the chip manifest written by :func:`chip_product`."""
    path = Path(chips_dir).expanduser().resolve() / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"No chip manifest at {path}; run the chip step first.")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
