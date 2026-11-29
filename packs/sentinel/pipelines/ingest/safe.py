# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SAFE identity, sensing and cloud metadata; raster metadata belongs to cugeo.raster."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

PRODUCT_METADATA_FILES = ("MTD_MSIL1C.xml", "MTD_MSIL2A.xml")
GRANULE_METADATA_FILE = "MTD_TL.xml"


class SafeProductError(RuntimeError):
    """Invalid product input, classified by ``code`` without inspecting its message."""

    code = "invalid_product"


class ProductCapabilityError(SafeProductError):
    """Unsupported product meaning; no verified geometry or native path exists."""

    code = "unsupported_product"
    refusal_class = "unsupported_meaning"


def read_xml(path: Path) -> ET.Element:
    try:
        return ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise SafeProductError(f"Cannot read product metadata {path}: {exc}") from exc


def required_text(element: ET.Element, name: str) -> str:
    nodes = element.findall(f".//{{*}}{name}")
    if len(nodes) != 1 or not nodes[0].text or not nodes[0].text.strip():
        raise SafeProductError(f"Expected one nonempty metadata element {name}")
    return nodes[0].text.strip()


def sensing_timestamp(value: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if timestamp.utcoffset() is None:
            raise ValueError("sensing time requires a UTC offset")
        return timestamp
    except ValueError as exc:
        raise SafeProductError(f"Invalid SENSING_TIME {value!r}") from exc


def product_discriminator(*identity: str) -> str:
    """Stable identity across paths, preserving acquisition, processing and granule identity."""
    return hashlib.sha256(json.dumps(identity, ensure_ascii=True).encode()).hexdigest()


@dataclass(frozen=True)
class SafeProduct:
    root: Path
    metadata_path: Path
    granule_dir: Path
    product_uri: str
    product_type: str
    processing_baseline: str
    spacecraft: str
    generation_time: str
    sensing_time: str
    tile_id: str
    mgrs_tile: str
    cloud_cover_pct: float

    @property
    def sensing_date(self) -> str:
        return self.sensing_time[:10]

    @property
    def discriminator(self) -> str:
        return product_discriminator(
            self.product_uri,
            self.processing_baseline,
            self.generation_time,
            self.tile_id,
            self.granule_dir.name,
            self.sensing_time,
        )

    def open_catalog(self):
        """Open the native SAFE catalog; its typed capability/device errors propagate."""
        from cugeo.raster import open as open_raster

        return open_raster(self.metadata_path)

    @property
    def epsg(self) -> str:
        with self.open_catalog() as catalog:
            return str(catalog.crs)

    @property
    def image_files(self) -> dict[str, Path]:
        with self.open_catalog() as catalog:
            return {f"{band.name}_{band.resolution_metres}m": self.root / band.path for band in catalog.bands}

    @property
    def tci_path(self) -> Path:
        """Select the sole 10 m TCI asset; the native catalog exposes spectral assets only."""
        images = self.granule_dir / "IMG_DATA"
        candidates = sorted(set(images.glob("*_TCI.jp2")) | set((images / "R10m").glob("*_TCI_10m.jp2")))
        if len(candidates) != 1 or not candidates[0].resolve().is_relative_to(self.root):
            raise SafeProductError(f"Expected one local 10 m TCI image under {images}")
        return candidates[0]

    def to_dict(self) -> dict[str, object]:
        return {
            "product_uri": self.product_uri,
            "product_type": self.product_type,
            "processing_baseline": self.processing_baseline,
            "spacecraft": self.spacecraft,
            "sensing_time": self.sensing_time,
            "sensing_date": self.sensing_date,
            "tile_id": self.tile_id,
            "mgrs_tile": self.mgrs_tile,
            "epsg": self.epsg,
            "cloud_cover_pct": self.cloud_cover_pct,
        }

    @classmethod
    def from_dir(cls, path: str | Path) -> SafeProduct:
        root, metadata = _resolve_root(Path(path))
        product = read_xml(metadata)
        granules = sorted((root / "GRANULE").glob(f"*/{GRANULE_METADATA_FILE}"))
        if len(granules) != 1:
            raise SafeProductError(f"Expected one granule metadata file under {root / 'GRANULE'}")
        granule_path = granules[0]
        if not granule_path.resolve().is_relative_to(root):
            raise SafeProductError(f"Granule metadata escapes product {root}")
        granule = read_xml(granule_path)
        sensing_time = required_text(granule, "SENSING_TIME")
        sensing_timestamp(sensing_time)
        tile_id = required_text(granule, "TILE_ID")
        tiles = [part for part in tile_id.split("_") if len(part) == 6 and part[0] == "T" and part[1:3].isdigit()]
        if len(tiles) != 1:
            raise SafeProductError(f"Expected one MGRS tile in TILE_ID {tile_id!r}")
        try:
            cloud = float(required_text(granule, "CLOUDY_PIXEL_PERCENTAGE"))
            if not math.isfinite(cloud) or not 0 <= cloud <= 100:
                raise ValueError("cloud percentage must be finite and between 0 and 100")
        except ValueError as exc:
            raise SafeProductError(f"Invalid cloud percentage in {granule_path}") from exc
        return cls(
            root=root,
            metadata_path=metadata,
            granule_dir=granule_path.parent,
            product_uri=required_text(product, "PRODUCT_URI"),
            product_type=required_text(product, "PRODUCT_TYPE"),
            processing_baseline=required_text(product, "PROCESSING_BASELINE"),
            spacecraft=required_text(product, "SPACECRAFT_NAME"),
            generation_time=required_text(product, "GENERATION_TIME"),
            sensing_time=sensing_time,
            tile_id=tile_id,
            mgrs_tile=tiles[0],
            cloud_cover_pct=cloud,
        )


def _resolve_root(path: Path) -> tuple[Path, Path]:
    path = path.expanduser().resolve()
    if path.is_file() and path.name in PRODUCT_METADATA_FILES:
        return path.parent, path
    candidates = [path / name for name in PRODUCT_METADATA_FILES if (path / name).is_file()]
    if not candidates:
        candidates = sorted(p for p in path.glob("*.SAFE/MTD_MSI*.xml") if p.name in PRODUCT_METADATA_FILES)
    if len(candidates) != 1:
        raise SafeProductError(f"Expected one L1C or L2A SAFE product in {path}")
    return candidates[0].parent, candidates[0]
