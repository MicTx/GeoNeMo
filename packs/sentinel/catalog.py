# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sanitized product-level catalog projection for managed Sentinel SAFE revisions."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from geonemo.client.catalog import (
    CatalogBrowseRequest,
    CatalogIngestRequest,
    CatalogMediaAssetDraft,
    CatalogMediaManifestDraft,
    CatalogRecordDraft,
)
from geonemo.knowledge.spatial_catalog.base import SpatialRecord

from .georeferencing import Sentinel1GeoreferencingError, associate_s1_measurements
from .operations import SentinelOperations
from .state import (
    CONTROL_DIRECTORY,
    PRODUCT_RECEIPT_SCHEMA,
    StateError,
    StateStore,
    read_json,
    resolve_destination,
    safe_relative_path,
)

_PRIVATE_KEY_PARTS = {
    "authorization",
    "bucket",
    "credential",
    "external_path",
    "headers",
    "href",
    "key",
    "password",
    "raw",
    "secret",
    "session_token",
    "token",
    "url",
}

_MEDIA_LIFECYCLES = {"published", "adopted", "provider_missing", "superseded"}
_S1_POLARIZATION = re.compile(r"(?:^|[-_])(vv|vh|hh|hv)(?:[-_.]|$)", re.IGNORECASE)
_S2_IMAGE = re.compile(
    r"^GRANULE/[^/]+/IMG_DATA/R(10m|20m|60m)/[^/]+_"
    r"(AOT|SCL|TCI|WVP|B(?:0[1-9]|1[0-2]|8A))_(10m|20m|60m)\.jp2$",
    re.IGNORECASE,
)
_S2_L1C_IMAGE = re.compile(
    r"^GRANULE/[^/]+/IMG_DATA/[^/]+_(TCI|B(?:0[1-9]|1[0-2]|8A))\.jp2$",
    re.IGNORECASE,
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PRODUCT_MEDIA_CONTRACT_VERSION = "2.1"
_MAX_CATALOG_BATCH_RECORDS = 500
_MAX_CATALOG_BATCH_BYTES = 6 * 1024 * 1024
_PROVENANCE_ONLY_LIFECYCLES = {"source_evicted", "verification_failed"}


def sentinel_locator(
    provider_collection: str,
    provider_item_id: str,
    inventory_sha256: str,
) -> str:
    """Return a credential-free provider identity, never a transport URL."""

    return (
        "sentinel://cdse/"
        f"{quote(provider_collection, safe='')}/"
        f"{quote(provider_item_id, safe='')}/"
        f"{quote(inventory_sha256, safe='')}"
    )


def _safe_metadata(value: Any, *, key: str = "") -> Any:
    lowered = key.casefold()
    if any(part in lowered for part in _PRIVATE_KEY_PARTS):
        return None
    if isinstance(value, Mapping):
        return {
            str(child_key): cleaned
            for child_key, child in value.items()
            if (cleaned := _safe_metadata(child, key=str(child_key))) is not None
        }
    if isinstance(value, (list, tuple)):
        return [
            cleaned for child in value if (cleaned := _safe_metadata(child, key=key)) is not None
        ]
    if isinstance(value, str):
        parsed = urlsplit(value)
        if value.startswith(("/", "\\")) or parsed.scheme.casefold() in {
            "file",
            "http",
            "https",
            "s3",
        }:
            return None
    return value


def _acquired(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _relative_path(receipt: Mapping[str, Any]) -> str | None:
    value = receipt.get("relative_path")
    if not isinstance(value, str):
        return None
    try:
        return safe_relative_path(value).as_posix()
    except Exception:  # state verification reports the malformed receipt separately
        return None


def _asset_id(semantic_id: str, relative_path: str) -> str:
    digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:12]
    return f"{semantic_id}-{digest}"


def _receipt_files(receipt: Mapping[str, Any]) -> list[tuple[str, int, str]]:
    files = receipt.get("files")
    if not isinstance(files, list):
        return []
    prepared: list[tuple[str, int, str]] = []
    seen: set[str] = set()
    for entry in files:
        if not isinstance(entry, Mapping):
            return []
        path = entry.get("path")
        byte_size = entry.get("bytes")
        sha256 = entry.get("sha256")
        if (
            not isinstance(path, str)
            or not isinstance(byte_size, int)
            or isinstance(byte_size, bool)
            or byte_size < 0
            or not isinstance(sha256, str)
            or _SHA256.fullmatch(sha256) is None
        ):
            return []
        try:
            relative = safe_relative_path(path).as_posix()
        except Exception:
            return []
        if relative in seen:
            return []
        seen.add(relative)
        prepared.append((relative, byte_size, sha256))
    return sorted(prepared, key=lambda item: (item[0].casefold(), item[0]))


def _legacy_receipt_files(receipt: Mapping[str, Any]) -> list[tuple[str, int]]:
    files = receipt.get("files")
    if not isinstance(files, list):
        return []
    prepared: list[tuple[str, int]] = []
    for entry in files:
        if not isinstance(entry, Mapping):
            continue
        path, byte_size = entry.get("path"), entry.get("bytes")
        if (
            not isinstance(path, str)
            or not isinstance(byte_size, int)
            or isinstance(byte_size, bool)
            or byte_size < 0
        ):
            continue
        try:
            prepared.append((safe_relative_path(path).as_posix(), byte_size))
        except Exception:
            continue
    return sorted(prepared, key=lambda item: (item[0].casefold(), item[0]))


def _media_type(path: str) -> str:
    suffix = Path(path).suffix.casefold()
    known = {
        ".jp2": "image/jp2",
        ".j2k": "image/jp2",
        ".safe": "application/xml",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".xml": "application/xml",
        ".xsl": "application/xml",
    }
    return known.get(suffix) or mimetypes.guess_type(path)[0] or "application/octet-stream"


def _semantic_file(
    path: str,
    provider_collection: str,
) -> tuple[str, str | None, str | None, float | None]:
    """Return semantic role, polarization, band, and resolution for one SAFE member."""

    lowered = path.casefold()
    name = Path(path).name
    polarization_match = _S1_POLARIZATION.search(name)
    polarization = polarization_match.group(1).upper() if polarization_match else None
    if lowered == "manifest.safe":
        return "manifest", None, None, None
    if provider_collection.casefold().startswith("sentinel-1"):
        if lowered.startswith("measurement/") and lowered.endswith((".tif", ".tiff")):
            return "measurement", polarization, None, None
        if lowered.startswith("annotation/calibration/") and lowered.endswith(".xml"):
            role = "noise" if name.casefold().startswith("noise-") else "calibration"
            return role, polarization, None, None
        if lowered.startswith("annotation/rfi/") and lowered.endswith(".xml"):
            return "support", polarization, None, None
        if lowered.startswith("annotation/") and lowered.endswith(".xml"):
            return "annotation", polarization, None, None
        if lowered.startswith("preview/"):
            return "preview", polarization, None, None
        return "support", polarization, None, None
    if provider_collection.casefold().startswith("sentinel-2"):
        match = _S2_IMAGE.fullmatch(path)
        if match is not None and match.group(1).casefold() == match.group(3).casefold():
            resolution = float(int(match.group(1)[:-1]))
            kind = match.group(2).upper()
            if kind == "SCL":
                return "classification", None, kind, resolution
            if kind in {"AOT", "WVP"}:
                return "quality", None, kind, resolution
            return "measurement", None, None if kind == "TCI" else kind, resolution
        l1c_match = _S2_L1C_IMAGE.fullmatch(path)
        if "l1c" in provider_collection.casefold() and l1c_match is not None:
            kind = l1c_match.group(1).upper()
            native_resolution = {
                **{band: 10.0 for band in ("B02", "B03", "B04", "B08", "TCI")},
                **{band: 20.0 for band in ("B05", "B06", "B07", "B8A", "B11", "B12")},
                **{band: 60.0 for band in ("B01", "B09", "B10")},
            }[kind]
            return "measurement", None, None if kind == "TCI" else kind, native_resolution
        if lowered.endswith(".xml"):
            return "metadata", None, None, None
        if "/qi_data/" in f"/{lowered}" or lowered.startswith("qi_data/"):
            return "quality", None, None, None
        if lowered.endswith((".jpg", ".jpeg", ".png")):
            return "preview", None, None, None
    return "support", None, None, None


def _has_required_product_closure(
    files: list[tuple[str, int, str]],
    provider_collection: str,
) -> bool:
    classified = [(_semantic_file(path, provider_collection), path) for path, _size, _sha in files]
    if provider_collection.casefold().startswith("sentinel-1"):
        roles_by_polarization: dict[str, set[str]] = {}
        for (role, polarization, _band, _resolution), _path in classified:
            if polarization is not None:
                roles_by_polarization.setdefault(polarization, set()).add(role)
        return all(
            {"measurement", "annotation", "calibration", "noise"}
            <= roles_by_polarization.get(polarization, set())
            for polarization in ("VV", "VH")
        )
    if provider_collection.casefold().startswith("sentinel-2"):
        available_bands = {
            (band, resolution)
            for (role, _polarization, band, resolution), _path in classified
            if role == "measurement" and band is not None and resolution is not None
        }
        required_bands = {
            **{band: 10.0 for band in ("B02", "B03", "B04", "B08")},
            **{band: 20.0 for band in ("B05", "B06", "B07", "B11", "B12")},
        }
        has_scl = any(
            role == "classification" and band == "SCL" for (role, _p, band, _r), _ in classified
        )
        metadata_paths = {
            path.casefold()
            for (role, _polarization, _band, _resolution), path in classified
            if role == "metadata"
        }
        has_bands = all(
            (band, resolution) in available_bands for band, resolution in required_bands.items()
        )
        has_tile_metadata = any(path.endswith("/mtd_tl.xml") for path in metadata_paths)
        collection = provider_collection.casefold()
        if "l1c" in collection:
            return has_bands and "mtd_msil1c.xml" in metadata_paths and has_tile_metadata
        if "l2a" in collection:
            return (
                has_bands and has_scl and "mtd_msil2a.xml" in metadata_paths and has_tile_metadata
            )
        return False
    return False


def _legacy_media_assets(
    receipt: Mapping[str, Any],
    *,
    destination_path: Path,
    safe_relative: str,
    product_root: str,
    provider_collection: str,
) -> CatalogMediaManifestDraft | None:
    """Retain the v2.0 raster-only projection for receipts predating file hashes."""

    files = _legacy_receipt_files(receipt)
    assets: list[CatalogMediaAssetDraft] = []
    inspection: list[CatalogMediaAssetDraft] = []
    preview_id: str | None = None
    annotations: dict[str, str] = {}
    if provider_collection.casefold().startswith("sentinel-1"):
        measurements = [
            path
            for path, _size in files
            if path.casefold().startswith("measurement/")
            and path.casefold().endswith((".tif", ".tiff"))
        ]
        if measurements:
            annotations = {
                item.measurement_path: item.annotation_path
                for item in associate_s1_measurements(
                    resolve_destination(destination_path, safe_relative), measurements
                )
            }
        for path, size in files:
            role, polarization, _band, _resolution = _semantic_file(path, provider_collection)
            if (
                role == "preview"
                and path.casefold() in {"preview/quick-look.png", "preview/thumbnail.png"}
                and preview_id is None
            ):
                preview_id = _asset_id("quicklook", path)
                assets.append(
                    CatalogMediaAssetDraft(
                        id=preview_id,
                        label="Quicklook",
                        roles=("preview",),
                        relative_path=path,
                        media_type=_media_type(path),
                        byte_size=size,
                    )
                )
            elif role == "measurement":
                asset = CatalogMediaAssetDraft(
                    id=_asset_id(polarization.casefold() if polarization else "measurement", path),
                    label=f"{polarization} polarization" if polarization else Path(path).name,
                    roles=("inspection",),
                    relative_path=path,
                    media_type="image/tiff",
                    byte_size=size,
                    polarization=polarization,
                    georeferencing_required=True,
                    georeferencing_annotation_path=annotations.get(path),
                )
                inspection.append(asset)
        priority = {"VV": 0, "HH": 1, "VH": 2, "HV": 3, None: 4}
        inspection.sort(key=lambda item: (priority.get(item.polarization, 4), item.relative_path))
    elif provider_collection.casefold().startswith("sentinel-2"):
        safe_name = receipt.get("safe_name")
        quicklook = (
            f"{safe_name[:-5]}-ql.jpg"
            if isinstance(safe_name, str) and safe_name.endswith(".SAFE")
            else None
        )
        for path, size in files:
            if quicklook is not None and path.casefold() == quicklook.casefold():
                preview_id = _asset_id("quicklook", path)
                assets.append(
                    CatalogMediaAssetDraft(
                        id=preview_id,
                        label="Quicklook",
                        roles=("preview",),
                        relative_path=path,
                        media_type="image/jpeg",
                        byte_size=size,
                    )
                )
            role, _polarization, band, resolution = _semantic_file(path, provider_collection)
            if role != "measurement" or resolution is None:
                continue
            asset = CatalogMediaAssetDraft(
                id=_asset_id(f"{band.casefold() if band else 'tci'}-{resolution:g}m", path),
                label=(
                    f"True color {resolution:g} m" if band is None else f"{band} {resolution:g} m"
                ),
                roles=("inspection",),
                relative_path=path,
                media_type="image/jp2",
                byte_size=size,
                spectral_band=band,
                resolution_m=float(resolution),
            )
            inspection.append(asset)
        inspection.sort(
            key=lambda item: (
                0 if item.spectral_band is None and item.resolution_m == 20 else 1,
                item.relative_path,
            )
        )
    default_id = None
    if provider_collection.casefold().startswith("sentinel-1") and inspection:
        default_id = inspection[0].id
    elif provider_collection.casefold().startswith("sentinel-2"):
        default_id = next(
            (item.id for item in inspection if item.spectral_band is None),
            None,
        )
    if preview_id is None and default_id is None:
        return None
    return CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root=product_root,
        assets=tuple((*assets, *inspection)),
        preview_asset_id=preview_id,
        default_inspection_asset_id=default_id,
    )


def media_manifest_from_receipt(
    receipt: Mapping[str, Any],
    *,
    destination: str | Path,
    media_root: str | Path,
) -> CatalogMediaManifestDraft | None:
    """Index a complete checksum-bound SAFE without copying or transforming it."""

    if receipt.get("verified") is not True or receipt.get("status") not in _MEDIA_LIFECYCLES:
        return None
    safe_relative = _relative_path(receipt)
    provider_collection = receipt.get("provider_collection")
    safe_name = receipt.get("safe_name")
    inventory_sha256 = receipt.get("inventory_sha256")
    tree_sha256 = receipt.get("tree_sha256")
    total_byte_size = receipt.get("bytes")
    catalog = receipt.get("catalog")
    catalog = catalog if isinstance(catalog, Mapping) else {}
    metadata = catalog.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    product_type = metadata.get("product:type") or provider_collection
    if safe_relative is None or not isinstance(provider_collection, str):
        return None
    destination_path = Path(destination).resolve(strict=True)
    root_path = Path(media_root).resolve(strict=True)
    try:
        destination_relative = destination_path.relative_to(root_path)
    except ValueError as exc:
        raise ValueError("Sentinel destination must be within the media root") from exc
    product_root = (destination_relative / safe_relative_path(safe_relative)).as_posix()
    if product_root in {"", "."}:
        raise ValueError("Sentinel SAFE product root cannot equal the media root")

    complete_provenance = (
        isinstance(safe_name, str)
        and Path(safe_name).name == safe_name
        and safe_name.casefold().endswith(".safe")
        and isinstance(product_type, str)
        and bool(product_type)
        and isinstance(inventory_sha256, str)
        and _SHA256.fullmatch(inventory_sha256) is not None
        and isinstance(tree_sha256, str)
        and _SHA256.fullmatch(tree_sha256) is not None
        and isinstance(total_byte_size, int)
        and not isinstance(total_byte_size, bool)
        and total_byte_size >= 0
    )
    files = _receipt_files(receipt) if complete_provenance else []
    complete_inventory = (
        not files
        or not any(path.casefold() == "manifest.safe" for path, _size, _sha in files)
        or total_byte_size != sum(size for _path, size, _sha in files)
        or not _has_required_product_closure(files, provider_collection)
    )
    if complete_inventory:
        return _legacy_media_assets(
            receipt,
            destination_path=destination_path,
            safe_relative=safe_relative,
            product_root=product_root,
            provider_collection=provider_collection,
        )
    assert isinstance(safe_name, str)
    assert isinstance(product_type, str)
    assert isinstance(inventory_sha256, str)
    assert isinstance(tree_sha256, str)
    assert isinstance(total_byte_size, int)
    assets: list[CatalogMediaAssetDraft] = []
    preview_id: str | None = None
    inspection_assets: list[CatalogMediaAssetDraft] = []

    annotation_by_measurement: dict[str, str] = {}
    if provider_collection.casefold().startswith("sentinel-1"):
        measurement_files = [
            path
            for path, _size, _sha in files
            if path.casefold().startswith("measurement/")
            and path.casefold().endswith((".tif", ".tiff"))
        ]
        safe_path = resolve_destination(destination_path, safe_relative)
        if measurement_files:
            annotation_by_measurement = {
                association.measurement_path: association.annotation_path
                for association in associate_s1_measurements(safe_path, measurement_files)
            }
            if set(measurement_files) != set(annotation_by_measurement):
                raise Sentinel1GeoreferencingError(
                    "every Sentinel-1 measurement requires one manifest-linked annotation"
                )

    for path, size, sha256 in files:
        semantic_role, polarization, spectral_band, resolution_m = _semantic_file(
            path, provider_collection
        )
        roles: tuple[str, ...] = ("download",)
        lowered = path.casefold()
        if semantic_role == "measurement" and lowered.endswith((".tif", ".tiff", ".jp2", ".j2k")):
            roles = ("inspection", "download")
        elif semantic_role == "preview" and lowered.endswith((".jpg", ".jpeg", ".png")):
            roles = ("preview", "download")
        semantic = (
            polarization.casefold()
            if semantic_role == "measurement" and polarization
            else f"{spectral_band.casefold()}-{int(resolution_m)}m"
            if semantic_role == "measurement" and spectral_band and resolution_m is not None
            else f"tci-{int(resolution_m)}m"
            if semantic_role == "measurement" and spectral_band is None and resolution_m is not None
            else semantic_role
        )
        asset = CatalogMediaAssetDraft(
            id=_asset_id(semantic, path),
            label=(
                f"{polarization} polarization"
                if semantic_role == "measurement" and polarization
                else f"{spectral_band} {int(resolution_m)} m"
                if spectral_band and resolution_m is not None
                else Path(path).name
            ),
            roles=roles,
            relative_path=path,
            media_type=_media_type(path),
            byte_size=size,
            sha256=sha256,
            semantic_role=semantic_role,
            polarization=polarization,
            spectral_band=spectral_band,
            resolution_m=resolution_m,
            georeferencing_required=(
                provider_collection.casefold().startswith("sentinel-1")
                and semantic_role == "measurement"
            ),
            georeferencing_annotation_path=annotation_by_measurement.get(path),
        )
        assets.append(asset)
        if "inspection" in roles:
            inspection_assets.append(asset)
        if preview_id is None and "preview" in roles:
            preview_id = asset.id

    if provider_collection.casefold().startswith("sentinel-1"):
        by_path = {asset.relative_path.casefold(): asset for asset in assets}
        preview_id = next(
            (
                by_path[candidate].id
                for candidate in ("preview/quick-look.png", "preview/thumbnail.png")
                if candidate in by_path and "preview" in by_path[candidate].roles
            ),
            None,
        )
        priority = {"VV": 0, "HH": 1, "VH": 2, "HV": 3, None: 4}
        inspection_assets.sort(
            key=lambda asset: (priority.get(asset.polarization, 4), asset.relative_path)
        )
    elif provider_collection.casefold().startswith("sentinel-2"):
        quicklook_name = f"{safe_name[:-5]}-ql.jpg"
        preview_id = next(
            (
                asset.id
                for asset in assets
                if asset.relative_path.casefold() == quicklook_name.casefold()
                and "preview" in asset.roles
            ),
            None,
        )

        def s2_priority(asset: CatalogMediaAssetDraft) -> tuple[int, str]:
            is_tci = asset.spectral_band is None
            preferred = {
                (True, 20.0): 0,
                (True, 10.0): 1,
                (True, 60.0): 2,
            }
            rank = (
                3
                if asset.spectral_band == "B04" and asset.resolution_m == 10
                else preferred.get((is_tci, asset.resolution_m), 5)
            )
            return rank, asset.relative_path

        inspection_assets.sort(key=s2_priority)
    default_inspection_id = None
    if provider_collection.casefold().startswith("sentinel-1") and inspection_assets:
        default_inspection_id = inspection_assets[0].id
    elif provider_collection.casefold().startswith("sentinel-2"):
        default_inspection_id = next(
            (asset.id for asset in inspection_assets if asset.spectral_band is None),
            None,
        )
    if default_inspection_id is None and preview_id is None:
        return None
    return CatalogMediaManifestDraft(
        contract_version=_PRODUCT_MEDIA_CONTRACT_VERSION,
        product_root=product_root,
        assets=tuple(
            sorted(
                assets,
                key=lambda asset: (asset.relative_path.casefold(), asset.relative_path),
            )
        ),
        preview_asset_id=preview_id,
        default_inspection_asset_id=default_inspection_id,
        canonical_safe_name=safe_name,
        product_type=product_type,
        completeness="complete-safe",
        inventory_sha256=inventory_sha256,
        tree_sha256=tree_sha256,
        total_byte_size=total_byte_size,
    )


def spatial_record_from_receipt(
    receipt: Mapping[str, Any],
    *,
    collection: str,
) -> SpatialRecord:
    """Map one verified SAFE revision to a path-safe factual catalog record."""

    provider_collection = receipt.get("provider_collection")
    provider_item_id = receipt.get("provider_item_id")
    inventory_sha256 = receipt.get("inventory_sha256")
    if not all(
        isinstance(value, str) and value
        for value in (
            provider_collection,
            provider_item_id,
            inventory_sha256,
        )
    ):
        raise ValueError("Sentinel receipt is missing provider identity")
    assert isinstance(provider_collection, str)
    assert isinstance(provider_item_id, str)
    assert isinstance(inventory_sha256, str)
    source_id = f"sentinel:{provider_collection}:{provider_item_id}:{inventory_sha256}"
    locator = sentinel_locator(provider_collection, provider_item_id, inventory_sha256)
    catalog = receipt.get("catalog")
    catalog = catalog if isinstance(catalog, Mapping) else {}
    raw_metadata = catalog.get("metadata")
    safe_provider_metadata = _safe_metadata(
        raw_metadata if isinstance(raw_metadata, Mapping) else {}
    )
    if not isinstance(safe_provider_metadata, dict):
        safe_provider_metadata = {}
    lifecycle_state = str(receipt.get("status") or "unknown")
    relative = (
        _relative_path(receipt)
        if lifecycle_state
        in {
            "published",
            "adopted",
            "provider_missing",
            "superseded",
        }
        else None
    )
    acquired_start = _acquired(receipt.get("acquisition_start") or receipt.get("acquired_at"))
    acquired_end = (
        _acquired(receipt.get("acquisition_end") or receipt.get("acquisition_start"))
        or acquired_start
    )
    platform = safe_provider_metadata.get("platform") or safe_provider_metadata.get("constellation")
    instruments = safe_provider_metadata.get("instruments")
    if isinstance(instruments, list):
        sensor = ",".join(str(item) for item in instruments)
    else:
        sensor = str(instruments) if isinstance(instruments, str) else None
    modality = "sar" if provider_collection.startswith("sentinel-1") else "multispectral"
    product_type = safe_provider_metadata.get("product:type") or provider_collection
    payload: dict[str, Any] = {
        "source_id": source_id,
        "source_uri": locator,
        "source_locator": locator,
        "source_checksum": receipt.get("tree_sha256"),
        "scene_id": provider_item_id,
        "provider": "copernicus-dataspace",
        "provider_collection": provider_collection,
        "provider_item_id": provider_item_id,
        "inventory_sha256": inventory_sha256,
        "relative_path": relative,
        "filename": receipt.get("safe_name"),
        "storage_kind": receipt.get("storage_kind"),
        "bytes": receipt.get("bytes"),
        "lifecycle_state": lifecycle_state,
        "ownership": receipt.get("ownership") or receipt.get("storage_kind"),
        "acquired_start": acquired_start.isoformat() if acquired_start else None,
        "acquired_end": acquired_end.isoformat() if acquired_end else None,
        "platform": platform,
        "sensor": sensor,
        "modality": modality,
        "product": product_type,
        "provider_metadata": safe_provider_metadata,
    }
    payload = {key: value for key, value in payload.items() if value is not None}
    geometry = catalog.get("geometry")
    footprint = dict(geometry) if isinstance(geometry, Mapping) else None
    checksum = receipt.get("tree_sha256")
    return SpatialRecord(
        source_id=source_id,
        collection=collection,
        payload=payload,
        footprint=footprint,
        geometry_basis="provider_footprint" if footprint else "missing",
        source_locator=locator,
        source_checksum=checksum if isinstance(checksum, str) else None,
        acquired_start=acquired_start,
        acquired_end=acquired_end,
        scene_id=provider_item_id,
        platform=str(platform) if platform is not None else None,
        sensor=sensor,
        modality=modality,
        product=str(product_type),
        quality_flags=("external_storage",) if receipt.get("storage_kind") == "external" else (),
    )


def _prepared_records(
    destination: str | Path,
    *,
    collection: str,
) -> tuple[dict[str, Any], list[SpatialRecord], int]:
    """Verify managed state and prepare deterministic sanitized records."""
    state = StateStore(destination)
    verification = SentinelOperations(destination, state).verify(full=False)
    records, skipped = _records_from_receipts(
        list(state.iter_product_receipts()),
        collection=collection,
    )
    return verification, records, skipped


def _records_from_receipts(
    receipts: list[Mapping[str, Any]],
    *,
    collection: str,
) -> tuple[list[SpatialRecord], int]:
    """Prepare deterministic records from already-loaded product receipts."""

    records: list[SpatialRecord] = []
    skipped = 0
    for receipt in receipts:
        lifecycle_state = receipt.get("status")
        live_verified = lifecycle_state in _MEDIA_LIFECYCLES and receipt.get("verified") is True
        provenance_only = lifecycle_state in _PROVENANCE_ONLY_LIFECYCLES
        if not live_verified and not provenance_only:
            skipped += 1
            continue
        records.append(spatial_record_from_receipt(receipt, collection=collection))
    records.sort(key=lambda record: record.source_id)
    return records, skipped


def _read_product_receipts(destination: str | Path) -> list[dict[str, Any]]:
    """Read durable product receipts without verifying or rewriting collector state."""

    requested = Path(destination)
    if requested.is_symlink():
        raise StateError("Sentinel destination may not be a symbolic link")
    resolved = requested.resolve(strict=True)
    items = resolved / CONTROL_DIRECTORY / "items"
    if items.is_symlink() or not items.is_dir():
        raise StateError("Sentinel product receipt directory is missing or unsafe")
    receipts: list[dict[str, Any]] = []
    for path in sorted(items.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            raise StateError("Sentinel product receipt is missing or unsafe")
        value = read_json(path)
        if value.get("schema") != PRODUCT_RECEIPT_SCHEMA:
            raise StateError(f"unexpected Sentinel product receipt: {path.name}")
        receipts.append(value)
    return receipts


def publish_catalog(destination: str | Path, catalog: Any) -> dict[str, int]:
    """Project verified product provenance into the authoritative spatial catalog."""

    target_collection = getattr(catalog, "collection", None)
    if not isinstance(target_collection, str) or not target_collection:
        raise ValueError("catalog must expose a non-empty collection name")
    verification, records, skipped = _prepared_records(
        destination,
        collection=target_collection,
    )
    persisted = 0
    for start in range(0, len(records), 500):
        batch = records[start : start + 500]
        persisted += int(catalog.upsert_many(batch))
    return {
        "verified": int(verification["verified"]),
        "records": len(records),
        "persisted": persisted,
        "skipped": skipped,
    }


def catalog_draft_from_spatial_record(
    record: SpatialRecord,
    *,
    media: CatalogMediaManifestDraft | None = None,
) -> CatalogRecordDraft:
    """Translate sanitized Sentinel provenance into the public catalog wire model."""

    metadata = dict(record.payload)
    for private_key in ("collection", "source_id", "source_locator", "source_uri"):
        metadata.pop(private_key, None)
    if record.source_checksum is not None:
        metadata["source_checksum"] = record.source_checksum
    if record.acquired_end is not None:
        metadata["acquired_end"] = record.acquired_end.isoformat()
    metadata["geometry_basis"] = record.geometry_basis
    return CatalogRecordDraft(
        id=record.source_id,
        source_uri=record.source_locator,
        metadata=metadata,
        geometry=record.footprint,
        acquired_at=record.acquired_start,
        media=media,
    )


def _idempotency_key(request: CatalogIngestRequest) -> str:
    payload = request.model_dump(mode="json", exclude_none=True)
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"sentinel-catalog:{fingerprint}"


def _record_identity(receipt: Mapping[str, Any]) -> str | None:
    values = (
        receipt.get("provider_collection"),
        receipt.get("provider_item_id"),
        receipt.get("inventory_sha256"),
    )
    if not all(isinstance(value, str) and value for value in values):
        return None
    return f"sentinel:{values[0]}:{values[1]}:{values[2]}"


def _catalog_batches(
    drafts: list[CatalogRecordDraft],
    *,
    collection: str,
) -> list[CatalogIngestRequest]:
    """Pack deterministic requests under both public count and encoded-size limits."""

    batches: list[CatalogIngestRequest] = []
    pending: list[CatalogRecordDraft] = []
    envelope_size = len(
        json.dumps(
            {
                "collection": collection,
                "records": [],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    pending_size = envelope_size
    for draft in drafts:
        encoded_size = len(
            json.dumps(
                draft.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        if envelope_size + encoded_size > _MAX_CATALOG_BATCH_BYTES:
            raise ValueError(
                f"Sentinel catalog record {draft.id!r} exceeds the ingest request limit"
            )
        candidate_size = pending_size + encoded_size + int(bool(pending))
        if len(pending) < _MAX_CATALOG_BATCH_RECORDS and candidate_size <= _MAX_CATALOG_BATCH_BYTES:
            pending.append(draft)
            pending_size = candidate_size
            continue
        if not pending:
            raise AssertionError("validated Sentinel catalog record could not be packed")
        batches.append(
            CatalogIngestRequest(
                collection=collection,
                records=tuple(pending),
            )
        )
        pending = [draft]
        pending_size = envelope_size + encoded_size
    if pending:
        batches.append(
            CatalogIngestRequest(
                collection=collection,
                records=tuple(pending),
            )
        )
    return batches


def _selected_records(
    records: list[SpatialRecord],
    record_ids: tuple[str, ...],
) -> list[SpatialRecord]:
    requested = {value for value in record_ids if value}
    if len(requested) != len(set(record_ids)) or len(requested) != len(record_ids):
        raise ValueError("Sentinel --record-id values must be non-empty and unique")
    if not requested:
        return records
    by_id = {record.source_id: record for record in records}
    missing = sorted(requested - set(by_id))
    if missing:
        preview = ", ".join(repr(value) for value in missing[:3])
        suffix = "" if len(missing) <= 3 else f" and {len(missing) - 3} more"
        raise ValueError(f"Sentinel record selection was not found: {preview}{suffix}")
    return [record for record in records if record.source_id in requested]


def _receipts_by_id(receipts: list[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    prepared: dict[str, Mapping[str, Any]] = {}
    for receipt in receipts:
        identity = _record_identity(receipt)
        if identity is not None:
            prepared[identity] = receipt
    return prepared


def _publication_drafts(
    destination: str | Path,
    records: list[SpatialRecord],
    receipts_by_id: Mapping[str, Mapping[str, Any]],
    *,
    media_root: str | Path,
) -> tuple[list[CatalogRecordDraft], Counter[str]]:
    """Preflight verified media and retain provenance-only lifecycle records."""

    drafts: list[CatalogRecordDraft] = []
    asset_counts: Counter[str] = Counter()
    missing_manifests: list[str] = []
    for record in records:
        lifecycle = record.payload.get("lifecycle_state")
        if lifecycle in _PROVENANCE_ONLY_LIFECYCLES:
            drafts.append(catalog_draft_from_spatial_record(record))
            continue
        if lifecycle not in _MEDIA_LIFECYCLES:
            raise ValueError(
                f"Sentinel record {record.source_id!r} has unsupported lifecycle state"
            )
        receipt = receipts_by_id.get(record.source_id)
        media = (
            media_manifest_from_receipt(
                receipt,
                destination=destination,
                media_root=media_root,
            )
            if receipt is not None
            else None
        )
        if media is None:
            missing_manifests.append(record.source_id)
            continue
        selected_id = media.default_inspection_asset_id or media.preview_asset_id
        selected = next(asset for asset in media.assets if asset.id == selected_id)
        role = "inspection" if media.default_inspection_asset_id is not None else "preview"
        asset_counts[role] += 1
        asset_counts[selected.media_type] += 1
        draft = catalog_draft_from_spatial_record(record, media=media)
        drafts.append(draft)
    if missing_manifests:
        raise ValueError(
            "Sentinel live verified records require a recognized media manifest "
            f"({len(missing_manifests)} record(s) failed preflight)"
        )
    return drafts, asset_counts


def _browse_remote_records(catalog_client: Any, *, collection: str) -> dict[str, Any]:
    """Read all public records deterministically for a read-only publication plan."""

    records: dict[str, Any] = {}
    cursor: str | None = None
    seen_cursors: set[str] = set()
    while True:
        response = catalog_client.browse(
            CatalogBrowseRequest(
                collection=collection,
                cursor=cursor,
                limit=_MAX_CATALOG_BATCH_RECORDS,
                sort_by="source_id",
                sort_order="asc",
            )
        )
        for record in response.items:
            if record.id in records:
                raise RuntimeError("catalog browse returned a duplicate record ID")
            records[record.id] = record
        next_cursor = response.next_cursor
        if next_cursor is None:
            return records
        if next_cursor in seen_cursors:
            raise RuntimeError("catalog browse returned a repeated cursor")
        seen_cursors.add(next_cursor)
        cursor = next_cursor


def _id_set_sha256(values: set[str]) -> str:
    encoded = json.dumps(sorted(values), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def plan_catalog_via_api(
    destination: str | Path,
    catalog_client: Any,
    *,
    collection: str,
    media_root: str | Path,
    record_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Compare verified metadata publication with public state without writing."""

    receipts = _read_product_receipts(destination)
    records, skipped = _records_from_receipts(receipts, collection=collection)
    selected = _selected_records(records, record_ids)
    drafts, asset_counts = _publication_drafts(
        destination, selected, _receipts_by_id(receipts), media_root=media_root
    )
    remote = _browse_remote_records(catalog_client, collection=collection)
    local_ids = {record.source_id for record in selected}
    remote_collection_ids = set(remote)
    remote_target_ids = remote_collection_ids & local_ids
    remote_comparison_ids = remote_target_ids if record_ids else remote_collection_ids
    local_lifecycles = Counter(str(record.payload["lifecycle_state"]) for record in selected)
    return {
        "dry_run": True,
        "verified": sum(receipt.get("verified") is True for receipt in receipts),
        "available_records": len(records),
        "records": len(selected),
        "skipped": skipped,
        "batches": len(_catalog_batches(drafts, collection=collection)),
        "planned_assets": dict(sorted(asset_counts.items())),
        "local_statuses": dict(sorted(local_lifecycles.items())),
        "local_id_sha256": _id_set_sha256(local_ids),
        "remote_id_sha256": _id_set_sha256(remote_comparison_ids),
        "matching_id_sha256": _id_set_sha256(remote_target_ids),
        "remote_collection_id_sha256": _id_set_sha256(remote_collection_ids),
        "remote_collection_records": len(remote_collection_ids),
        "matching_records": len(local_ids & remote_collection_ids),
        "prospective_new_records": len(local_ids - remote_collection_ids),
        "prospective_removed_records": (
            len(remote_collection_ids - local_ids) if not record_ids else 0
        ),
        "remote_only_records": len(remote_collection_ids - local_ids) if not record_ids else 0,
    }


def publish_catalog_via_api(
    destination: str | Path,
    catalog_client: Any,
    *,
    collection: str,
    media_root: str | Path,
    record_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Publish verified source metadata; maintained retrieval owns embedding work."""

    verification, records, skipped = _prepared_records(destination, collection=collection)
    selected = _selected_records(records, record_ids)
    receipts = list(StateStore(destination).iter_product_receipts())
    drafts, _asset_counts = _publication_drafts(
        destination, selected, _receipts_by_id(receipts), media_root=media_root
    )
    accepted = persisted = batches = completed_batches = duplicate_batches = warnings = 0
    requests = _catalog_batches(drafts, collection=collection)
    for index, request in enumerate(requests):
        try:
            receipt = catalog_client.ingest(request, idempotency_key=_idempotency_key(request))
        except Exception as exc:
            remaining = sum(len(candidate.records) for candidate in requests[index:])
            raise RuntimeError(
                f"Sentinel metadata publication failed in batch {index + 1}/"
                f"{len(requests)} after {batches} successful batch(es); "
                f"accepted={accepted} persisted={persisted} "
                f"pending={remaining} failed={len(request.records)}"
            ) from exc
        batches += 1
        accepted += int(receipt.accepted)
        persisted += int(receipt.persisted)
        duplicate_batches += int(bool(receipt.duplicate))
        completed_batches += int(not receipt.duplicate)
        warnings += len(receipt.warnings)
    return {
        "verified": int(verification["verified"]),
        "available_records": len(records),
        "records": len(selected),
        "accepted": accepted,
        "persisted": persisted,
        "skipped": skipped,
        "batches": batches,
        "completed_batches": completed_batches,
        "duplicate_batches": duplicate_batches,
        "warnings": warnings,
        "pending": 0,
        "failed": 0,
    }


__all__ = [
    "catalog_draft_from_spatial_record",
    "media_manifest_from_receipt",
    "plan_catalog_via_api",
    "publish_catalog",
    "publish_catalog_via_api",
    "sentinel_locator",
    "spatial_record_from_receipt",
]
