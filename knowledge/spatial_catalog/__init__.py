# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative PostGIS spatial catalog factory."""

from __future__ import annotations

from geonemo.core.config import AppConfig, Settings, get_config, get_settings

from .base import SpatialCatalog, SpatialPatch, SpatialQuery, SpatialRecord
from .memory import MemorySpatialCatalog
from .snapshot import SnapshotManifest, SnapshotProvenance, SnapshotRequest, SnapshotWorkspace

__all__ = [
    "MemorySpatialCatalog",
    "SpatialCatalog",
    "SpatialPatch",
    "SpatialQuery",
    "SpatialRecord",
    "SnapshotManifest",
    "SnapshotProvenance",
    "SnapshotRequest",
    "SnapshotWorkspace",
    "build_spatial_catalog",
]


def build_spatial_catalog(
    config: AppConfig | None = None,
    settings: Settings | None = None,
) -> SpatialCatalog:
    config = config or get_config()
    settings = settings or get_settings()
    from .postgres import PostgresSpatialCatalog

    catalog = PostgresSpatialCatalog(
        settings.resolve_catalog_database_url(),
        collection=settings.catalog_collection,
    )
    if not catalog.ping():
        raise ConnectionError("PostGIS catalog is unreachable or not migrated")
    return catalog
