# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve authoritative catalog records into private immutable worker manifests."""

from __future__ import annotations

import hashlib
from typing import Any, Protocol

from geonemo.client._models import CollectionRecordRef
from geonemo.core.record_ids import record_path_candidates
from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD
from geonemo.knowledge.manifest_media import (
    ManifestMediaError,
    _validated_manifest,
    resolve_manifest_asset,
)
from geonemo.packs.sentinel.client.sentinel import VesselSensor
from geonemo.packs.sentinel.manifests import WorkerAsset, WorkerManifest


class CollectionResolutionError(RuntimeError):
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class CollectionProductResolver(Protocol):
    def resolve(self, sensor: VesselSensor, source: CollectionRecordRef) -> WorkerManifest: ...


class ManifestCollectionResolver:
    """Resolve checksum-bound SAFE members under configured collection roots."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def resolve(self, sensor: VesselSensor, source: CollectionRecordRef) -> WorkerManifest:
        if not self.runtime.settings.media_gateway_enabled:
            raise CollectionResolutionError("MEDIA_DISABLED", "collection media is unavailable")
        try:
            candidates = record_path_candidates(source.record_id)
        except ValueError as exc:
            raise CollectionResolutionError("INVALID_SOURCE", str(exc)) from exc
        try:
            rows = self.runtime.catalog_for_collection(source.collection).get_records(
                list(candidates)
            )
        except Exception as exc:  # noqa: BLE001 - backend errors are normalized
            raise CollectionResolutionError(
                "CATALOG_UNAVAILABLE", "catalog is unavailable", retryable=True
            ) from exc
        if not rows:
            raise CollectionResolutionError("SOURCE_NOT_FOUND", "collection record was not found")
        if len(rows) != 1:
            raise CollectionResolutionError("AMBIGUOUS_SOURCE", "record identifier is ambiguous")
        raw = dict(rows[0].payload).get(MEDIA_ASSETS_FIELD)
        if raw is None:
            raise CollectionResolutionError(
                "INCOMPLETE_PRODUCT", "complete collection product manifest is unavailable"
            )
        try:
            manifest = _validated_manifest(raw)
        except ManifestMediaError as exc:
            raise CollectionResolutionError("INCOMPLETE_PRODUCT", exc.detail) from exc
        if manifest.completeness != "complete-safe":
            raise CollectionResolutionError(
                "INCOMPLETE_PRODUCT", "collection record is not a complete SAFE product"
            )
        actual_sensor = _manifest_sensor(
            manifest.product_type or "", manifest.canonical_safe_name or ""
        )
        if actual_sensor is None:
            raise CollectionResolutionError(
                "UNSUPPORTED_SENSOR", "collection product sensor is unsupported"
            )
        if actual_sensor is not sensor:
            raise CollectionResolutionError(
                "SENSOR_MISMATCH",
                f"collection product is {actual_sensor.value}, not {sensor.value}",
            )

        assets: list[WorkerAsset] = []
        try:
            for asset in manifest.assets:
                # Download resolution validates the declared byte size and checksum while
                # retaining the private path in the internal manifest only.
                resolved = resolve_manifest_asset(
                    manifest,
                    self.runtime.settings,
                    asset_id=asset.id,
                    operation="download",
                )
                assets.append(
                    WorkerAsset(
                        id=asset.id,
                        path=resolved.path,
                        relative_path=asset.relative_path,
                        semantic_role=asset.semantic_role or "support",
                        media_type=asset.media_type,
                        byte_size=asset.byte_size,
                        sha256=asset.sha256 or "",
                        polarization=asset.polarization,
                        spectral_band=asset.spectral_band,
                        resolution_m=asset.resolution_m,
                    )
                )
        except ManifestMediaError as exc:
            code = "SOURCE_CHANGED" if exc.status_code == 409 else "INCOMPLETE_PRODUCT"
            raise CollectionResolutionError(code, exc.detail) from exc
        return WorkerManifest(
            sensor=sensor,
            source=CollectionRecordRef(
                collection=source.collection,
                record_id=str(rows[0].id),
            ),
            canonical_product_name=manifest.canonical_safe_name or "unknown.safe",
            product_type=manifest.product_type or "unknown",
            inventory_sha256=manifest.inventory_sha256 or "",
            tree_sha256=manifest.tree_sha256 or "",
            assets=tuple(assets),
        )


class StaticCollectionResolver:
    """Safe no-I/O resolver used by the deterministic hosted development worker."""

    def resolve(self, sensor: VesselSensor, source: CollectionRecordRef) -> WorkerManifest:
        normalized = source.record_id.casefold()
        if "incomplete" in normalized:
            raise CollectionResolutionError(
                "INCOMPLETE_PRODUCT", "development fixture is an incomplete product"
            )
        actual_sensor: VesselSensor | None = None
        if "s1" in normalized or "sentinel-1" in normalized:
            actual_sensor = VesselSensor.SENTINEL_1
        elif "s2" in normalized or "sentinel-2" in normalized:
            actual_sensor = VesselSensor.SENTINEL_2
        if actual_sensor is not None and actual_sensor is not sensor:
            raise CollectionResolutionError(
                "SENSOR_MISMATCH",
                f"development fixture is {actual_sensor.value}, not {sensor.value}",
            )
        identity = hashlib.sha256(
            f"{sensor.value}\0{source.collection}\0{source.record_id}".encode()
        ).hexdigest()
        product_type = "Sentinel-1 IW GRDH" if sensor is VesselSensor.SENTINEL_1 else "S2MSI2A"
        return WorkerManifest(
            sensor=sensor,
            source=source,
            canonical_product_name=f"{source.record_id}.SAFE",
            product_type=product_type,
            inventory_sha256=identity,
            tree_sha256=hashlib.sha256(f"tree:{identity}".encode()).hexdigest(),
            assets=(),
        )


def _manifest_sensor(product_type: str, canonical_product_name: str = "") -> VesselSensor | None:
    normalized = product_type.casefold()
    if "sentinel-1" in normalized or "grd" in normalized:
        return VesselSensor.SENTINEL_1
    compact = "".join(character for character in normalized if character.isalnum())
    explicit_s2 = {
        "s2msi1c",
        "s2msil1c",
        "s2msi2a",
        "s2msil2a",
    }
    if "sentinel2" in compact or compact in explicit_s2:
        return VesselSensor.SENTINEL_2
    # Some catalog producers emit only the processing level. Accept that abbreviated
    # type only when the authoritative SAFE identity independently proves S2 and the
    # same level, so a generic or other-sensor L1C label is never misrouted.
    level_only = {
        "l1c": "MSIL1C",
        "msi1c": "MSIL1C",
        "msil1c": "MSIL1C",
        "l2a": "MSIL2A",
        "msi2a": "MSIL2A",
        "msil2a": "MSIL2A",
    }
    expected_name_token = level_only.get(compact)
    canonical = canonical_product_name.upper()
    if (
        expected_name_token is not None
        and canonical.startswith(("S2A_", "S2B_", "S2C_"))
        and f"_{expected_name_token}_" in canonical
        and canonical.endswith(".SAFE")
    ):
        return VesselSensor.SENTINEL_2
    return None


__all__ = [
    "CollectionProductResolver",
    "CollectionResolutionError",
    "ManifestCollectionResolver",
    "StaticCollectionResolver",
]
