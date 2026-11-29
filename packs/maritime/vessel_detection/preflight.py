# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only acceptance preflight for representative production vessel products."""

from __future__ import annotations

from typing import Any

from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef, VesselSensor
from geonemo.packs.sentinel.resolver import (
    CollectionProductResolver,
    CollectionResolutionError,
    ManifestCollectionResolver,
)

from .runtime_contract import RuntimeContractError
from .runtime_s1_calibration import validate_s1_inputs


def preflight_representative_products(
    runtime: Any,
    *,
    sentinel1: CollectionRecordRef | None = None,
    sentinel2: CollectionRecordRef | None = None,
    resolver: CollectionProductResolver | None = None,
) -> dict[str, object]:
    """Resolve and checksum-check one complete SAFE per sensor without starting runs."""
    source_resolver = resolver or ManifestCollectionResolver(runtime)
    requested = tuple(
        (sensor, source)
        for sensor, source in (
            (VesselSensor.SENTINEL_1, sentinel1),
            (VesselSensor.SENTINEL_2, sentinel2),
        )
        if source is not None
    )
    if not requested:
        raise ValueError("at least one representative vessel product is required")
    checks = []
    for sensor, source in requested:
        manifest = source_resolver.resolve(sensor, source)
        if manifest.sensor is not sensor or not manifest.assets:
            raise RuntimeError(f"representative {sensor.value} product is not a complete SAFE")
        if sensor is VesselSensor.SENTINEL_1:
            validate_s1_manifest(manifest)
        checks.append(
            {
                "sensor": sensor.value,
                "collection": manifest.source.collection,
                "record_id": manifest.source.record_id,
                "canonical_product_name": manifest.canonical_product_name,
                "product_type": manifest.product_type,
                "asset_count": len(manifest.assets),
                "inventory_sha256": manifest.inventory_sha256,
                "tree_sha256": manifest.tree_sha256,
                "status": "complete-safe",
            }
        )
    return {"status": "ready", "checks": checks, "mutations": 0, "jobs_submitted": 0}


__all__ = ["preflight_representative_products"]


def validate_s1_manifest(manifest) -> dict[str, Any]:
    """Select exact catalog roles and normalize source rejection before dispatch."""
    selected = {}
    try:
        for pol in ("VV", "VH"):
            for role in ("measurement", "annotation", "calibration", "noise"):
                matches = [
                    asset
                    for asset in manifest.assets
                    if asset.polarization == pol and asset.semantic_role == role
                ]
                if len(matches) != 1:
                    raise RuntimeContractError(f"S1 requires one {pol} {role} asset")
                selected[f"{role}_{pol.lower()}"] = matches[0].path
        manifests = [asset for asset in manifest.assets if asset.semantic_role == "manifest"]
        if len(manifests) != 1 or manifests[0].relative_path != "manifest.safe":
            raise RuntimeContractError("S1 requires exactly one SAFE manifest")
        selected["manifest"] = manifests[0].path
        return validate_s1_inputs(selected)
    except RuntimeContractError as exc:
        raise CollectionResolutionError("INCOMPLETE_PRODUCT", str(exc)) from exc
