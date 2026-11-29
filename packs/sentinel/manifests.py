# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verified Sentinel product manifests that the collection resolver produces.

The vessel workers, retrieval's SAFE source and chip preparation read products through
these records; the paths stay private to the server.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from geonemo.client._models import CollectionRecordRef
from geonemo.packs.sentinel.client.sentinel import VesselSensor


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WorkerAsset(_ManifestModel):
    id: str
    path: Path
    relative_path: str
    semantic_role: str
    media_type: str
    byte_size: int = Field(ge=0)
    sha256: str
    polarization: str | None = None
    spectral_band: str | None = None
    resolution_m: float | None = None


class WorkerManifest(_ManifestModel):
    sensor: VesselSensor
    source: CollectionRecordRef
    canonical_product_name: str
    product_type: str
    inventory_sha256: str
    tree_sha256: str
    assets: tuple[WorkerAsset, ...]


__all__ = ["WorkerAsset", "WorkerManifest"]
