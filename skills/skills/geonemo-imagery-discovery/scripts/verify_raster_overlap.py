#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy==2.3.2",
#   "rasterio==1.4.3",
# ]
# ///
"""Verify genuine valid-pixel overlap on a bounded equal-area grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject, transform_bounds

MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_SOURCE_PIXELS = 50_000_000
MAX_RASTER_BANDS = 16
MAX_SOURCE_SAMPLES = 50_000_000
MAX_INPUT_BYTES = 1024 * 1024
MAX_OUTPUT_BYTES = 2 * 1024 * 1024
RASTER_DRIVERS = {
    ".tif": "GTiff",
    ".tiff": "GTiff",
    ".jp2": "JP2OpenJPEG",
    ".j2k": "JP2OpenJPEG",
}
MEDIA_TYPES = {".tif": "image/tiff", ".tiff": "image/tiff", ".jp2": "image/jp2", ".j2k": "image/jp2"}
MEDIA_CONTRACT = re.compile(r"^2\.[0-9]+$")
SAFE_ASSET = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
GEOREFERENCING_METHODS = {"affine_crs", "embedded_gcps", "safe_annotation_gcps"}


class InputError(ValueError):
    pass


def raster_env() -> rasterio.Env:
    return rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_SKIP="VRT WMS WCS HTTP",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="",
        GDAL_GEOREF_SOURCES="INTERNAL",
        GDAL_PAM_ENABLED="NO",
        GDAL_VRT_ENABLE_RAWRASTERBAND="NO",
    )


def expected_driver(path: Path, label: str) -> str:
    try:
        return RASTER_DRIVERS[path.suffix.casefold()]
    except KeyError as exc:
        raise InputError(f"{label} must be a staged GeoTIFF or JPEG 2000 filename") from exc


def require_self_contained(dataset: Any, path: Path, label: str) -> None:
    driver = expected_driver(path, label)
    if dataset.driver != driver:
        raise InputError(f"{label} extension requires the self-contained {driver} driver")
    expected = path.resolve(strict=True)
    files = dataset.files
    if len(files) != 1 or any(item.startswith("/vsi") or "://" in item or Path(item).resolve() != expected for item in files):
        raise InputError(f"{label} must not depend on sidecar or external raster files")


def reject_sidecars(path: Path, label: str) -> None:
    candidates = (path.with_name(path.name + ".aux.xml"), path.with_name(path.name + ".ovr"),
                  path.with_name(path.name + ".msk"), path.with_suffix(".tfw"),
                  path.with_suffix(".tifw"), path.with_suffix(".j2w"),
                  path.with_suffix(".jp2w"), path.with_suffix(".wld"))
    for candidate in candidates:
        try:
            candidate.lstat()
        except FileNotFoundError:
            continue
        raise InputError(f"{label} must not have an external raster sidecar")


def strict_keys(value: dict[str, Any], allowed: set[str], label: str) -> None:
    extras = sorted(set(value) - allowed)
    if extras:
        raise InputError(f"{label} contains unknown fields: {', '.join(extras)}")


def safe_file(staging: Path, value: Any, label: str) -> tuple[Path, str]:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise InputError(f"{label} must be a bounded relative filename")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix.casefold() not in RASTER_DRIVERS:
        raise InputError(f"{label} must be a staged GeoTIFF or JPEG 2000 filename")
    candidate = staging.joinpath(relative)
    try:
        info = candidate.lstat()
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise InputError(f"{label} is not a readable staged file") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or not resolved.is_relative_to(staging):
        raise InputError(f"{label} must be a regular non-symlink staged file")
    if info.st_size > MAX_FILE_BYTES:
        raise InputError(f"{label} exceeds the 256 MiB file limit")
    reject_sidecars(resolved, label)
    return resolved, relative.as_posix()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def positive_int(value: Any, label: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise InputError(f"{label} must be an integer from {low} through {high}")
    return value


def parse(staging: Path) -> tuple[list[dict[str, Any]], int]:
    raw_input = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw_input) > MAX_INPUT_BYTES:
        raise InputError("input exceeds the 1 MiB safety limit")
    try:
        payload = json.loads(raw_input)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError("stdin must contain one JSON object") from exc
    if not isinstance(payload, dict):
        raise InputError("input must be a JSON object")
    strict_keys(payload, {"rasters", "max_pixels"}, "input")
    raw = payload.get("rasters")
    if not isinstance(raw, list) or not 2 <= len(raw) <= 12:
        raise InputError("rasters must contain two through twelve entries")
    rows = []
    seen: set[tuple[str, str, str]] = set()
    for index, value in enumerate(raw):
        if not isinstance(value, dict):
            raise InputError(f"rasters[{index}] must be an object")
        label = f"rasters[{index}]"
        strict_keys(
            value,
            {
                "collection", "record_id", "file", "asset_id", "media_contract_version",
                "media_type", "media_role", "georeferencing_method",
            },
            label,
        )
        collection, record_id, asset_id = (
            value.get("collection"), value.get("record_id"), value.get("asset_id")
        )
        if not isinstance(collection, str) or not collection.strip() or len(collection) > 128:
            raise InputError(f"rasters[{index}].collection is invalid")
        if not isinstance(record_id, str) or not record_id.strip() or len(record_id) > 256:
            raise InputError(f"rasters[{index}].record_id is invalid")
        if not isinstance(asset_id, str) or not SAFE_ASSET.fullmatch(asset_id):
            raise InputError(f"{label}.asset_id is invalid")
        contract = value.get("media_contract_version")
        if not isinstance(contract, str) or not MEDIA_CONTRACT.fullmatch(contract):
            raise InputError(f"{label}.media_contract_version must be a compatible 2.x version")
        media_role = value.get("media_role")
        if media_role not in {"source", "manifest"}:
            raise InputError(f"{label}.media_role must be source or manifest")
        georeferencing = value.get("georeferencing_method")
        if georeferencing not in GEOREFERENCING_METHODS:
            raise InputError(f"{label}.georeferencing_method is unsupported")
        key = collection.strip(), record_id.strip(), asset_id
        if key in seen:
            raise InputError("raster media identities must be unique")
        seen.add(key)
        path, relative = safe_file(staging, value.get("file"), f"{label}.file")
        media_type = value.get("media_type")
        if media_type != MEDIA_TYPES[path.suffix.casefold()]:
            raise InputError(f"{label}.media_type does not match the staged raster")
        rows.append({
            "collection": key[0], "record_id": key[1], "asset_id": key[2],
            "media_contract_version": contract, "media_type": media_type,
            "media_role": media_role, "georeferencing_method": georeferencing,
            "file": relative, "path": path,
        })
    max_pixels = positive_int(payload.get("max_pixels", 10_000_000), "max_pixels", 10_000, 50_000_000)
    return rows, max_pixels


def inspect_raster(row: dict[str, Any]) -> dict[str, Any]:
    try:
        with raster_env():
            with rasterio.open(
                row["path"], driver=expected_driver(row["path"], row["file"]), sharing=False
            ) as dataset:
                require_self_contained(dataset, row["path"], row["file"])
                if dataset.crs is None or dataset.transform is None:
                    raise InputError(f"{row['file']} lacks georeferencing")
                if (dataset.width * dataset.height > MAX_SOURCE_PIXELS
                        or dataset.count > MAX_RASTER_BANDS
                        or dataset.width * dataset.height * dataset.count > MAX_SOURCE_SAMPLES):
                    raise InputError(f"{row['file']} exceeds the decoded raster bounds")
                if dataset.width <= 0 or dataset.height <= 0 or dataset.count <= 0:
                    raise InputError(f"{row['file']} is not a usable raster")
                bounds = transform_bounds(dataset.crs, "EPSG:6933", *dataset.bounds, densify_pts=21)
                resolution = max((bounds[2] - bounds[0]) / dataset.width,
                                 (bounds[3] - bounds[1]) / dataset.height)
                return {**row, "crs": dataset.crs, "transform": dataset.transform, "bounds": bounds,
                        "width": dataset.width, "height": dataset.height, "resolution": resolution,
                        "sha256": digest(row["path"])}
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"{row['file']} could not be opened as a raster") from exc


def bounded_shape(width: int, height: int, maximum: int) -> tuple[int, int, bool]:
    coarsened = width * height > maximum
    if not coarsened:
        return width, height, False
    scale = math.sqrt((width * height) / maximum)
    width = max(1, math.floor(width / scale))
    height = max(1, math.floor(height / scale))
    if width * height > maximum:
        if width >= height:
            width = max(1, maximum // height)
        else:
            height = max(1, maximum // width)
    if width * height > maximum:
        raise AssertionError("bounded raster grid exceeds max_pixels")
    return width, height, True


def grid(rows: list[dict[str, Any]], maximum: int) -> tuple[Affine, int, int, list[float], bool]:
    overlap_west = max(row["bounds"][0] for row in rows)
    overlap_south = max(row["bounds"][1] for row in rows)
    overlap_east = min(row["bounds"][2] for row in rows)
    overlap_north = min(row["bounds"][3] for row in rows)
    if not overlap_west < overlap_east or not overlap_south < overlap_north:
        raise InputError("authoritative raster extents do not overlap")
    west = min(row["bounds"][0] for row in rows)
    south = min(row["bounds"][1] for row in rows)
    east = max(row["bounds"][2] for row in rows)
    north = max(row["bounds"][3] for row in rows)
    nominal = max(row["resolution"] for row in rows)
    width = max(1, math.ceil((east - west) / nominal))
    height = max(1, math.ceil((north - south) / nominal))
    width, height, coarsened = bounded_shape(width, height, maximum)
    x_resolution = (east - west) / width
    y_resolution = (north - south) / height
    return Affine(x_resolution, 0, west, 0, -y_resolution, north), width, height, [west, south, east, north], coarsened


def valid_mask(row: dict[str, Any], transform: Affine, width: int, height: int) -> np.ndarray:
    with raster_env():
        with rasterio.open(
            row["path"], driver=expected_driver(row["path"], row["file"]), sharing=False
        ) as dataset:
            require_self_contained(dataset, row["path"], row["file"])
            source = dataset.dataset_mask()
            target = np.zeros((height, width), dtype=np.uint8)
            reproject(source=source, destination=target, src_transform=dataset.transform, src_crs=dataset.crs,
                      dst_transform=transform, dst_crs="EPSG:6933", resampling=Resampling.nearest,
                      src_nodata=0, dst_nodata=0, init_dest_nodata=True)
            return target > 0


def verify(rows: list[dict[str, Any]], maximum: int) -> tuple[str, dict[str, Any], list[str]]:
    inspected = [inspect_raster(row) for row in rows]
    transform, width, height, bounds, coarsened = grid(inspected, maximum)
    overlap = np.ones((height, width), dtype=bool)
    union = np.zeros((height, width), dtype=bool)
    valid_counts: list[int] = []
    for row in inspected:
        mask = valid_mask(row, transform, width, height)
        valid_counts.append(int(mask.sum()))
        overlap &= mask
        union |= mask
    overlap_count = int(overlap.sum())
    union_count = int(union.sum())
    pixel_area_m2 = abs(transform.a * transform.e)
    coverage = [overlap_count / count if count else 0.0 for count in valid_counts]
    status = "complete" if all(valid_counts) else "unusable"
    warnings = ["analysis grid was coarsened to honor max_pixels"] if coarsened else []
    refs = [{"collection": row["collection"], "record_id": row["record_id"],
             "asset_id": row["asset_id"], "media_contract_version": row["media_contract_version"],
             "media_type": row["media_type"], "media_role": row["media_role"],
             "georeferencing_method": row["georeferencing_method"], "file": row["file"],
             "sha256": row["sha256"], "valid_pixels_in_analysis_grid": count,
             "overlap_coverage": value}
            for row, count, value in zip(inspected, valid_counts, coverage)]
    data = {"rasters": refs, "target_crs": "EPSG:6933", "analysis_bounds": bounds,
            "grid": {"width": width, "height": height,
                     "pixel_area_m2": pixel_area_m2, "coarsened": coarsened},
            "valid_overlap_pixels": overlap_count, "valid_union_pixels": union_count,
            "valid_overlap_area_km2": overlap_count * pixel_area_m2 / 1_000_000,
            "valid_union_area_km2": union_count * pixel_area_m2 / 1_000_000,
            "valid_mask_iou": overlap_count / union_count if union_count else 0.0,
            "minimum_valid_coverage": min(coverage), "geometry_basis": "reprojected_dataset_valid_masks",
            "extent_basis": "union_of_authoritative_raster_extents",
            "exactness": "coarsened_valid_mask_grid" if coarsened else "native_or_coarser_valid_mask_grid",
            "limitations": ["Mask overlap does not prove registration, cloud-free content, or semantic similarity."]}
    return status, data, warnings


def emit_error(message: str, code: str = "invalid_input") -> None:
    print(json.dumps({"ok": False, "status": "error", "data": None, "warnings": [], "truncated": False,
                      "error": {"code": code, "message": message},
                      "provenance": {"implementation": "verify_raster_overlap.py/3.0.0"}},
                     sort_keys=True, separators=(",", ":")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify",))
    parser.add_argument("--staging-dir", required=True)
    args = parser.parse_args()
    try:
        staging = Path(args.staging_dir).resolve(strict=True)
        if not staging.is_dir():
            raise InputError("staging directory must be an existing directory")
        rows, maximum = parse(staging)
        status, data, warnings = verify(rows, maximum)
        output = {"ok": True, "status": status, "data": data, "warnings": warnings,
                  "truncated": False, "provenance": {"implementation": "verify_raster_overlap.py/3.0.0"}}
        encoded = json.dumps(output, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if len(encoded.encode()) > MAX_OUTPUT_BYTES:
            raise InputError("output exceeds the 2 MiB safety limit")
        print(encoded)
    except (InputError, OSError) as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        emit_error(str(exc))
        raise SystemExit(2)
    except Exception as exc:
        print(f"verification failed safely ({type(exc).__name__})", file=sys.stderr)
        emit_error("raster verification failed safely", "execution_failed")
        raise SystemExit(3)


if __name__ == "__main__":
    main()
