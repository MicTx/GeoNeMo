# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sentinel-2 L2A chips from checksum-verified Services worker manifests.

The Sentinel pack's ``sentinel2`` input type, registered in ``part.py``. A model pack looks
it up in the part registry and supplies its ``ChipRecipe``: the bands it reads, the chip
size, and how it encodes acquisition time and location.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from geonemo.knowledge.embedding_inputs import ChipGrid, ChipRecipe, PreparedChip

_BAND_IDS = {
    band: index
    for index, band in enumerate(
        ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
    )
}


def _xml(path: Path) -> list[ET.Element]:
    # SAFE support metadata is small; do not accept arbitrary oversized XML.
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("SAFE metadata exceeds the supported size")
    return list(ET.parse(path).getroot().iter())


def _text(nodes: list[ET.Element], name: str) -> str:
    values = [node.text for node in nodes if node.tag.rsplit("}", 1)[-1] == name]
    if len(values) != 1 or not values[0]:
        raise ValueError(f"SAFE metadata requires exactly one {name}")
    return values[0]


def center_grid(manifest: Any, size: int) -> ChipGrid:
    """One native-grid center chip; never a resized full scene."""
    candidates = [
        a
        for a in manifest.assets
        if a.spectral_band == "B02" and a.semantic_role == "measurement" and a.resolution_m == 10
    ]
    if len(candidates) != 1:
        raise ValueError("requires one native B02 asset to locate the center chip")
    with rasterio.open(candidates[0].path) as dataset:
        if dataset.width < size or dataset.height < size or dataset.crs is None:
            raise ValueError("source is too small or ungeoreferenced")
        column = (dataset.width - size) // 2
        row = (dataset.height - size) // 2
        return ChipGrid(
            dataset.crs.to_string(), dataset.transform * Affine.translation(column, row)
        )


def prepare_chip(manifest: Any, grid: ChipGrid, recipe: ChipRecipe) -> PreparedChip:
    """Read one L2A window. Caller resolves/verifies the manifest through Services."""
    size, bands = recipe.size, recipe.bands
    if "MSIL2A" not in manifest.canonical_product_name.upper():
        raise ValueError("chip preparation requires a Sentinel-2 L2A SAFE product")
    assets = manifest.assets
    product = [a for a in assets if a.relative_path.casefold() == "mtd_msil2a.xml"]
    tile = [a for a in assets if Path(a.relative_path).name.casefold() == "mtd_tl.xml"]
    if len(product) != 1 or len(tile) != 1:
        raise ValueError("chip preparation requires one product and one tile metadata asset")
    nodes = _xml(product[0].path)
    quantification = float(_text(nodes, "BOA_QUANTIFICATION_VALUE"))
    if not math.isfinite(quantification) or quantification <= 0:
        raise ValueError("invalid BOA quantification value")
    baseline = float(_text(nodes, "PROCESSING_BASELINE"))
    if not math.isfinite(baseline) or baseline < 0:
        raise ValueError("invalid processing baseline")
    offsets = {}
    for node in nodes:
        if node.tag.rsplit("}", 1)[-1] == "BOA_ADD_OFFSET":
            index = int(node.attrib["band_id"])
            if index in offsets:
                raise ValueError("duplicate BOA band offset")
            offsets[index] = float(node.text or "nan")
            if not math.isfinite(offsets[index]):
                raise ValueError("invalid BOA band offset")
    if baseline >= 4 and any(_BAND_IDS[band] not in offsets for band in bands):
        raise ValueError("baseline 04.00+ requires declared BOA offsets")
    acquired = datetime.fromisoformat(
        _text(_xml(tile[0].path), "SENSING_TIME").replace("Z", "+00:00")
    )
    time = recipe.encode_time(acquired)
    planes = []
    source_assets = []
    for band in bands:
        resolution = 10 if band in {"B02", "B03", "B04", "B08"} else 20
        candidates = [
            a
            for a in assets
            if a.spectral_band == band
            and a.semantic_role == "measurement"
            and a.resolution_m == resolution
        ]
        if len(candidates) != 1:
            raise ValueError(f"requires exactly one native {band} asset")
        asset = candidates[0]
        with rasterio.open(asset.path) as dataset:
            if dataset.count != 1 or dataset.dtypes != ("uint16",) or dataset.crs is None:
                raise ValueError(f"{band} must be a georeferenced uint16 band")
            if dataset.transform.b != 0 or dataset.transform.d != 0:
                raise ValueError(f"{band} must be north-up")
            if not np.allclose(dataset.res, (resolution, resolution), atol=0.25):
                raise ValueError(f"{band} has an unexpected native grid")
            with WarpedVRT(
                dataset,
                crs=grid.crs,
                transform=grid.transform,
                width=size,
                height=size,
                resampling=Resampling.nearest,
                src_nodata=0,
                nodata=0,
            ) as view:
                values = view.read(1, masked=True)
                if np.ma.getmaskarray(values).any() or (values.data == 0).any():
                    raise ValueError(f"{band} chip contains nodata or lies outside coverage")
                corrected = values.data.astype(np.float32) + offsets.get(_BAND_IDS[band], 0)
                planes.append(corrected * np.float32(10000 / quantification))
        source_assets.append({"asset_id": asset.id, "sha256": asset.sha256, "band": band})
    # Footprint identity remains fixed across time; no acquisition timestamp in its hash.
    center_x, center_y = grid.transform * (size / 2, size / 2)
    to_wgs84 = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    lon, lat = to_wgs84.transform(center_x, center_y)
    corners = [
        to_wgs84.transform(*(grid.transform * point))
        for point in ((0, 0), (size, 0), (size, size), (0, size), (0, 0))
    ]
    provenance = {
        "collection": manifest.source.collection,
        "record_id": manifest.source.record_id,
        "product_name": manifest.canonical_product_name,
        "inventory_sha256": manifest.inventory_sha256,
        "tree_sha256": manifest.tree_sha256,
        "source_assets": source_assets,
        "acquisition_time": acquired.isoformat(),
        "grid": {"crs": grid.crs, "transform": list(grid.transform)[:6], "size": size},
        "footprint": {"type": "Polygon", "coordinates": [corners]},
        "space_id": recipe.space_id,
    }
    scl = [
        a
        for a in assets
        if a.spectral_band == "SCL" and a.semantic_role == "classification" and a.resolution_m == 20
    ]
    if len(scl) != 1:
        raise ValueError("L2A requires one SCL classification asset")
    with (
        rasterio.open(scl[0].path) as dataset,
        WarpedVRT(
            dataset,
            crs=grid.crs,
            transform=grid.transform,
            width=size,
            height=size,
            resampling=Resampling.nearest,
            src_nodata=0,
            nodata=0,
        ) as view,
    ):
        labels = view.read(1)
        if (labels == 0).any():
            raise ValueError("SCL chip contains nodata")
        provenance["cloud_fraction"] = float(np.isin(labels, [3, 8, 9, 10]).mean())
    return PreparedChip(np.stack(planes), time, recipe.encode_location(lat, lon), provenance)


class Sentinel2Chips:
    """The ``sentinel2`` input type: chip grids and chips from one L2A product."""

    center_grid = staticmethod(center_grid)
    prepare_chip = staticmethod(prepare_chip)
