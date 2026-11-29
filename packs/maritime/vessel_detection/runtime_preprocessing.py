# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded preprocessing used by the detector workers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .runtime_contract import RuntimeContractError, VesselWorkerInput
from .runtime_profiles import S2_BANDS, S2_NATIVE_RESOLUTION

NODATA_DB = -32768.0


@dataclass(frozen=True)
class S2BandGrid:
    width: int
    height: int
    crs: Any
    transform: Any
    driver: str
    nodata: float | None
    mask_flags: tuple[Any, ...]


def validated_s2_grids(request: VesselWorkerInput, paths: dict[str, Path]):
    """Share native input validation between CPU and GPU execution paths."""
    import rasterio

    validate_s2_product_support(request)
    selected = select_s2_assets(request, paths)
    grids = {}
    for band, path in selected.items():
        with rasterio.open(path) as dataset:
            if dataset.count != 1 or dataset.dtypes != ("uint16",) or dataset.crs is None:
                raise RuntimeContractError(f"{band} must be one georeferenced uint16 band")
            if (
                dataset.transform.is_identity
                or dataset.transform.a <= 0
                or dataset.transform.e >= 0
            ):
                raise RuntimeContractError(f"{band} must have a north-up affine grid")
            expected = S2_NATIVE_RESOLUTION[band]
            resolution = (abs(float(dataset.transform.a)), abs(float(dataset.transform.e)))
            if not all(math.isclose(v, expected, abs_tol=0.25) for v in resolution):
                raise RuntimeContractError(f"{band} has an unexpected native resolution")
            grids[band] = S2BandGrid(
                dataset.width,
                dataset.height,
                dataset.crs,
                dataset.transform,
                dataset.driver,
                dataset.nodata,
                tuple(dataset.mask_flag_enums[0]),
            )
    return selected, grids


def s2_add_offset(level: str, baseline: int) -> int:
    """Map ESA baseline 04.00+ unsigned encoding to the model's reflectance scale."""
    if level not in {"L1C", "L2A"}:
        raise RuntimeContractError("S2 processing level must be L1C or L2A")
    return -1000 if baseline >= 400 else 0


def s2_scale_dn(values: Any, *, level: str, baseline: int):
    import numpy as np

    # Validated native DN is uint16: signed integer correction is exact and avoids
    # a second full-block allocation. Retain the prior float behavior otherwise.
    dtype = "int32" if values.dtype == np.dtype("uint16") else "float32"
    corrected = values.astype(dtype)
    corrected += s2_add_offset(level, baseline)
    np.clip(corrected, 0, 10000, out=corrected)
    return corrected.astype("uint16")


def select_s2_assets(request: VesselWorkerInput, paths: dict[str, Path]) -> dict[str, Path]:
    selected: dict[str, Path] = {}
    for band in S2_BANDS:
        expected = S2_NATIVE_RESOLUTION[band]
        candidates = [
            item
            for item in request.assets
            if (item.spectral_band or "").upper() == band
            and item.semantic_role == "measurement"
            and item.resolution_m is not None
            and math.isclose(item.resolution_m, expected, abs_tol=0.25)
        ]
        if len(candidates) != 1:
            raise RuntimeContractError(f"S2 requires exactly one {band} asset at {expected:g} m")
        selected[band] = paths[candidates[0].id]
    return selected


def validate_s2_product_support(request: VesselWorkerInput) -> None:
    """Require level-specific SAFE metadata without adding it to model inputs."""
    expected_product_metadata = (
        "mtd_msil1c.xml" if request.processing_level == "L1C" else "mtd_msil2a.xml"
    )
    product_metadata = [
        item
        for item in request.assets
        if item.semantic_role == "metadata"
        and item.relative_path.casefold() == expected_product_metadata
    ]
    tile_metadata = [
        item
        for item in request.assets
        if item.semantic_role == "metadata"
        and PurePosixPath(item.relative_path).name.casefold() == "mtd_tl.xml"
    ]
    if len(product_metadata) != 1 or not tile_metadata:
        raise RuntimeContractError(
            f"S2 {request.processing_level} requires correctly classified product and tile metadata"
        )
    if request.processing_level == "L2A" and not any(
        item.semantic_role == "classification" and (item.spectral_band or "").upper() == "SCL"
        for item in request.assets
    ):
        raise RuntimeContractError("S2 L2A requires an SCL classification asset")


def prepare_s2_inputs(
    request: VesselWorkerInput,
    paths: dict[str, Path],
    output_root: Path,
    *,
    band_workers: int = 4,
    check_cancel=None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Validate grids and align all nine bands to B02 using nearest-neighbor sampling."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    if not 1 <= band_workers <= 4:
        raise RuntimeContractError("S2 band preparation exceeds its fixed CPU budget")
    selected, _ = validated_s2_grids(request, paths)
    output_root.mkdir(parents=True, exist_ok=False)
    reference_path = selected["B02"]
    with rasterio.open(reference_path) as reference:
        reference_grid = (reference.width, reference.height, reference.crs, reference.transform)
        reference_profile = reference.profile.copy()
    width, height, crs, transform = reference_grid

    def prepare_band(band: str) -> tuple[str, Path]:
        destination = output_root / f"{band}.tif"
        profile = reference_profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint16",
            nodata=0,
            compress="none",
            tiled=True,
            blockxsize=1024,
            blockysize=1024,
        )
        # Each thread owns all of its GDAL handles. Cap decoder threads as well
        # as the band pool, rather than multiplying host-wide OpenJPEG defaults.
        with rasterio.Env(GDAL_NUM_THREADS="1"):
            with (
                rasterio.open(selected[band]) as source,
                WarpedVRT(
                    source,
                    crs=crs,
                    transform=transform,
                    width=width,
                    height=height,
                    resampling=Resampling.nearest,
                    nodata=0,
                ) as aligned,
                rasterio.open(destination, "w", **profile) as output,
            ):
                for _, window in output.block_windows(1):
                    if check_cancel is not None:
                        check_cancel()
                    values = aligned.read(1, window=window, masked=True)
                    scaled = s2_scale_dn(
                        values.filled(0),
                        level=request.processing_level,
                        baseline=request.processing_baseline or 0,
                    )
                    scaled[np.ma.getmaskarray(values)] = 0
                    output.write(scaled, 1, window=window)
        return band, destination

    with ThreadPoolExecutor(max_workers=band_workers, thread_name_prefix="s2-band") as pool:
        outputs = dict(pool.map(prepare_band, S2_BANDS))
    return outputs, {
        "reference_grid": reference_grid,
        "input_domain": request.processing_level,
        "baseline": request.processing_baseline,
        "band_order": list(S2_BANDS),
        "resampling": "nearest",
        "encoded_dn_add_offset": s2_add_offset(
            request.processing_level, request.processing_baseline or 0
        ),
    }


def select_s1_assets(request: VesselWorkerInput, paths: dict[str, Path]) -> dict[str, Path]:
    selected: dict[str, Path] = {}
    for polarization in ("VV", "VH"):
        for role in ("measurement", "annotation", "calibration", "noise"):
            matches = [
                item
                for item in request.assets
                if (item.polarization or "").upper() == polarization and item.semantic_role == role
            ]
            if len(matches) != 1:
                raise RuntimeContractError(
                    f"S1 GRD requires exactly one {polarization} {role} asset"
                )
            selected[f"{role}_{polarization.lower()}"] = paths[matches[0].id]
    manifests = [item for item in request.assets if item.semantic_role == "manifest"]
    if len(manifests) != 1:
        raise RuntimeContractError("S1 GRD requires exactly one manifest")
    selected["manifest"] = paths[manifests[0].id]
    return selected
