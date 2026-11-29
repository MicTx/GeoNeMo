# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geospatial ingestion for NVIDIA NeMo Retriever.

Turns Sentinel-2 SAFE products into georeferenced image chips, embeds them with
Clay v1.5 (https://huggingface.co/made-with-clay/Clay), and stores them in cuVS
for GPU search using stored chip vectors. A separate TCI graph produces NIM
image embeddings. Hits resolve back to a location on the ground.
"""

from __future__ import annotations

from cugeo.pipeline.chipper import Chip, ChipSpec, chip_product, read_manifest
from cugeo.pipeline.geo_ingestor import GeoIngestor, create_geo_ingestor
from cugeo.pipeline.safe import SafeProduct, SafeProductError
from cugeo.pipeline.sentinel_ingestor import (
    SentinelIngestor,
    create_sentinel_ingestor,
)

__all__ = [
    "Chip",
    "ChipSpec",
    "GeoIngestor",
    "SafeProduct",
    "SafeProductError",
    "SentinelIngestor",
    "chip_product",
    "create_geo_ingestor",
    "create_sentinel_ingestor",
    "read_manifest",
]

__version__ = "0.1.0"
