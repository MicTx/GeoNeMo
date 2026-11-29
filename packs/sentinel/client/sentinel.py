# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Sentinel pack's client area: its sensors and its complete SAFE products.

The vessel detection API and the resolvers share the sensors. A catalog media manifest or
product manifest that declares a complete SAFE product (``completeness`` ``complete-safe``)
is checked here; this module registers the checks with the
``geonemo.client.complete_products`` entry point.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from geonemo.client.media import CompleteProductChecks

if TYPE_CHECKING:
    from geonemo.client.catalog import CatalogMediaManifestDraft


# A Sentinel mission. The vessel detection API named it first, so it keeps the name. (No
# docstring: it would become the schema's description in the OpenAPI document.)
class VesselSensor(StrEnum):
    SENTINEL_1 = "sentinel-1"
    SENTINEL_2 = "sentinel-2"


_S2_VESSEL_BAND_RESOLUTIONS = {
    **{band: 10.0 for band in ("B02", "B03", "B04", "B08")},
    **{band: 20.0 for band in ("B05", "B06", "B07", "B11", "B12")},
}


def _sentinel_product_class(product_type: str, safe_name: str) -> str | None:
    normalized = product_type.casefold()
    compact = "".join(character for character in normalized if character.isalnum())
    if "sentinel1" in compact or "grd" in compact:
        return "s1"
    canonical = safe_name.upper()
    if compact in {"s2msi1c", "s2msil1c"} or (
        "sentinel2" in compact and ("l1c" in compact or "msi1c" in compact)
    ):
        return "s2-l1c"
    if compact in {"s2msi2a", "s2msil2a"} or (
        "sentinel2" in compact and ("l2a" in compact or "msi2a" in compact)
    ):
        return "s2-l2a"
    if "sentinel2" in compact and "_MSIL1C_" in canonical:
        return "s2-l1c"
    if "sentinel2" in compact and "_MSIL2A_" in canonical:
        return "s2-l2a"
    return None


def check_complete_safe_manifest(manifest: CatalogMediaManifestDraft) -> None:
    """Check that a catalog media manifest is a complete Sentinel SAFE product.

    It needs checksummed download assets, a root ``manifest.safe``, a supported Sentinel
    product type and, for that product type, the members its models read.
    """
    if int(manifest.contract_version.split(".", 1)[1]) < 1:
        raise ValueError("complete SAFE manifests require media contract 2.1 or newer")
    if any(
        asset.sha256 is None or asset.semantic_role is None or "download" not in asset.roles
        for asset in manifest.assets
    ):
        raise ValueError("a complete SAFE manifest requires classified checksummed download assets")
    if any(
        not asset.relative_path.isascii()
        or any(not 32 <= ord(character) <= 126 for character in asset.relative_path)
        for asset in manifest.assets
    ):
        raise ValueError("complete SAFE paths must use printable ASCII")
    if manifest.total_byte_size != sum(asset.byte_size for asset in manifest.assets):
        raise ValueError("product media total_byte_size does not match its assets")
    if not any(asset.relative_path.casefold() == "manifest.safe" for asset in manifest.assets):
        raise ValueError("a complete SAFE manifest requires root manifest.safe")
    product_class = _sentinel_product_class(
        manifest.product_type or "", manifest.canonical_safe_name or ""
    )
    if product_class is None:
        raise ValueError(
            "complete SAFE manifests require an unambiguous supported Sentinel product type"
        )
    safe_name = manifest.canonical_safe_name or ""
    if (
        not safe_name.isascii()
        or any(not 32 <= ord(character) <= 126 for character in safe_name)
        or safe_name in {".", ".."}
        or "/" in safe_name
        or "\\" in safe_name
        or not safe_name.casefold().endswith(".safe")
    ):
        raise ValueError("canonical_safe_name must be a printable ASCII SAFE name")
    if product_class == "s1":
        roles_by_polarization: dict[str, set[str]] = {}
        for asset in manifest.assets:
            if asset.polarization is not None and asset.semantic_role is not None:
                roles_by_polarization.setdefault(asset.polarization.upper(), set()).add(
                    asset.semantic_role
                )
        required = {"measurement", "annotation", "calibration", "noise"}
        if any(
            not required <= roles_by_polarization.get(polarization, set())
            for polarization in ("VV", "VH")
        ):
            raise ValueError("complete Sentinel-1 SAFE requires VV/VH support closure")
        measurements = [asset for asset in manifest.assets if asset.semantic_role == "measurement"]
        if any(
            asset.polarization not in {"VV", "VH"}
            or not asset.relative_path.casefold().endswith((".tif", ".tiff"))
            or asset.media_type.casefold() != "image/tiff"
            for asset in measurements
        ):
            raise ValueError("complete Sentinel-1 SAFE measurements must be VV/VH TIFF files")
    if product_class in {"s2-l1c", "s2-l2a"}:
        available_bands = {
            (asset.spectral_band, asset.resolution_m)
            for asset in manifest.assets
            if asset.semantic_role == "measurement" and asset.spectral_band is not None
        }
        missing_bands = {
            band
            for band, resolution in _S2_VESSEL_BAND_RESOLUTIONS.items()
            if (band, resolution) not in available_bands
        }
        has_scl = any(
            asset.semantic_role == "classification" and asset.spectral_band == "SCL"
            for asset in manifest.assets
        )
        metadata_paths = {
            asset.relative_path.casefold()
            for asset in manifest.assets
            if asset.semantic_role == "metadata"
        }
        expected_product_metadata = (
            "mtd_msil1c.xml" if product_class == "s2-l1c" else "mtd_msil2a.xml"
        )
        has_tile_metadata = any(path.endswith("/mtd_tl.xml") for path in metadata_paths)
        if (
            missing_bands
            or expected_product_metadata not in metadata_paths
            or not has_tile_metadata
        ):
            level = "L1C" if product_class == "s2-l1c" else "L2A"
            raise ValueError(f"complete Sentinel-2 {level} SAFE requires model input closure")
        if product_class == "s2-l2a" and not has_scl:
            raise ValueError("complete Sentinel-2 L2A SAFE requires model input closure")


def check_safe_name(value: str) -> str:
    """A product manifest's canonical SAFE name: one portable name ending ``.SAFE``."""
    if (
        not value.isascii()
        or any(not 32 <= ord(character) <= 126 for character in value)
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or not value.casefold().endswith(".safe")
    ):
        raise ValueError("canonical_safe_name must be a single portable name")
    return value


# The ``complete-safe`` entry point of ``geonemo.client.complete_products``.
COMPLETE_SAFE = CompleteProductChecks(
    check_manifest=check_complete_safe_manifest, check_name=check_safe_name
)

__all__ = [
    "COMPLETE_SAFE",
    "VesselSensor",
    "check_complete_safe_manifest",
    "check_safe_name",
]
