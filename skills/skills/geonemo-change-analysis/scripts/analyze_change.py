#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy==2.3.2",
#   "pillow==13.0.0",
#   "rasterio==1.4.3",
# ]
# ///
"""Perform bounded, deterministic optical-raster change measurement."""

from __future__ import annotations

import argparse
import heapq
import hashlib
import json
import math
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.features import rasterize, shapes
from rasterio.warp import Resampling, reproject, transform_bounds

MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_SOURCE_PIXELS = 50_000_000
MAX_RASTER_BANDS = 16
MAX_SOURCE_SAMPLES = 50_000_000
MAX_INPUT_BYTES = 1024 * 1024
MAX_OUTPUT_BYTES = 4 * 1024 * 1024
MAX_COMPONENTS_SCANNED = 10_000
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


def safe_relative_file(staging: Path, value: Any, label: str) -> tuple[Path, str]:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise InputError(f"{label} must be a bounded relative filename")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix.casefold() not in RASTER_DRIVERS:
        raise InputError(f"{label} must be a staged GeoTIFF or JPEG 2000 filename")
    candidate = staging / relative
    try:
        info = candidate.lstat()
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise InputError(f"{label} is not a readable staged file") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or not resolved.is_relative_to(staging):
        raise InputError(f"{label} must be a regular non-symlink staged file")
    if info.st_size > MAX_FILE_BYTES:
        raise InputError(f"{label} exceeds the 256 MiB limit")
    reject_sidecars(resolved, label)
    return resolved, relative.as_posix()


def safe_output(staging: Path, value: str) -> tuple[Path, str]:
    relative = Path(value)
    if (relative.is_absolute() or ".." in relative.parts or not relative.parts
            or len(value) > 512):
        raise InputError("output directory must be a bounded path beneath staging")
    try:
        candidate = staging
        for part in relative.parts:
            candidate /= part
            info = candidate.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise InputError("output directory must be a real directory beneath staging")
        candidate = candidate.resolve(strict=True)
    except OSError as exc:
        raise InputError("output directory must already exist") from exc
    if not candidate.is_dir() or not candidate.is_relative_to(staging):
        raise InputError("output directory must be beneath staging")
    if any(candidate.iterdir()):
        raise InputError("output directory must be empty")
    return candidate, relative.as_posix().rstrip("/")


def number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise InputError(f"{label} must be a finite number")
    return float(value)


def integer(value: Any, label: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise InputError(f"{label} must be an integer from {low} through {high}")
    return value


def raster_ref(staging: Path, value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object")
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
        raise InputError(f"{label}.collection is invalid")
    if not isinstance(record_id, str) or not record_id.strip() or len(record_id) > 256:
        raise InputError(f"{label}.record_id is invalid")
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
    path, relative = safe_relative_file(staging, value.get("file"), f"{label}.file")
    media_type = value.get("media_type")
    if media_type != MEDIA_TYPES[path.suffix.casefold()]:
        raise InputError(f"{label}.media_type does not match the staged raster")
    return {
        "collection": collection.strip(), "record_id": record_id.strip(), "asset_id": asset_id,
        "media_contract_version": contract, "media_type": media_type, "media_role": media_role,
        "georeferencing_method": georeferencing, "file": relative, "path": path,
    }


def read_input(staging: Path) -> dict[str, Any]:
    raw_input = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw_input) > MAX_INPUT_BYTES:
        raise InputError("input exceeds the 1 MiB safety limit")
    try:
        payload = json.loads(raw_input)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError("stdin must contain one JSON object") from exc
    if not isinstance(payload, dict):
        raise InputError("input must be a JSON object")
    strict_keys(payload, {"before", "after", "threshold", "minimum_region_pixels", "region_limit", "max_pixels"}, "input")
    before, after = raster_ref(staging, payload.get("before"), "before"), raster_ref(staging, payload.get("after"), "after")
    if (before["collection"], before["record_id"]) == (after["collection"], after["record_id"]):
        raise InputError("before and after references must be different")
    threshold = number(payload.get("threshold", 0.2), "threshold")
    if not 0 < threshold <= 1:
        raise InputError("threshold must be greater than zero and at most one")
    return {"before": before, "after": after, "threshold": threshold,
            "minimum_region_pixels": integer(payload.get("minimum_region_pixels", 9), "minimum_region_pixels", 1, 1_000_000),
            "region_limit": integer(payload.get("region_limit", 50), "region_limit", 1, 200),
            "max_pixels": integer(payload.get("max_pixels", 2_000_000), "max_pixels", 10_000, 10_000_000)}


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def inspect(row: dict[str, Any]) -> dict[str, Any]:
    try:
        with raster_env():
            with rasterio.open(
                row["path"], driver=expected_driver(row["path"], row["file"]), sharing=False
            ) as dataset:
                require_self_contained(dataset, row["path"], row["file"])
                if dataset.crs is None:
                    raise InputError(f"{row['file']} lacks a CRS")
                if (dataset.width * dataset.height > MAX_SOURCE_PIXELS
                        or not 1 <= dataset.count <= MAX_RASTER_BANDS
                        or dataset.width * dataset.height * dataset.count > MAX_SOURCE_SAMPLES):
                    raise InputError(f"{row['file']} exceeds raster bounds or has no bands")
                bounds = transform_bounds(dataset.crs, "EPSG:6933", *dataset.bounds, densify_pts=21)
                resolution = max((bounds[2] - bounds[0]) / dataset.width,
                                 (bounds[3] - bounds[1]) / dataset.height)
                return {**row, "bounds": bounds, "resolution": resolution, "crs": dataset.crs,
                        "transform": dataset.transform, "width": dataset.width, "height": dataset.height,
                        "bands": min(dataset.count, 3), "sha256": sha256(row["path"])}
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"{row['file']} could not be opened as a georeferenced raster") from exc


def bounded_shape(width: int, height: int, maximum: int) -> tuple[int, int, bool]:
    coarsened = width * height > maximum
    if not coarsened:
        return width, height, False
    scale = math.sqrt(width * height / maximum)
    width = max(1, math.floor(width / scale))
    height = max(1, math.floor(height / scale))
    if width * height > maximum:
        if width >= height:
            width = max(1, maximum // height)
        else:
            height = max(1, maximum // width)
    if width * height > maximum:
        raise AssertionError("bounded change grid exceeds max_pixels")
    return width, height, True


def analysis_grid(rows: list[dict[str, Any]], maximum: int) -> tuple[Affine, int, int, list[float], bool]:
    overlap_west = max(row["bounds"][0] for row in rows)
    overlap_south = max(row["bounds"][1] for row in rows)
    overlap_east = min(row["bounds"][2] for row in rows)
    overlap_north = min(row["bounds"][3] for row in rows)
    if not overlap_west < overlap_east or not overlap_south < overlap_north:
        raise InputError("authoritative raster extents do not overlap")
    west, south = min(row["bounds"][0] for row in rows), min(row["bounds"][1] for row in rows)
    east, north = max(row["bounds"][2] for row in rows), max(row["bounds"][3] for row in rows)
    nominal = max(row["resolution"] for row in rows)
    width, height = max(1, math.ceil((east - west) / nominal)), max(1, math.ceil((north - south) / nominal))
    width, height, coarsened = bounded_shape(width, height, maximum)
    transform = Affine((east - west) / width, 0, west, 0, -(north - south) / height, north)
    return transform, width, height, [west, south, east, north], coarsened


def aligned_scene(row: dict[str, Any], transform: Affine, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    channels: list[np.ndarray] = []
    with raster_env():
        with rasterio.open(
            row["path"], driver=expected_driver(row["path"], row["file"]), sharing=False
        ) as dataset:
            require_self_contained(dataset, row["path"], row["file"])
            source_mask = dataset.dataset_mask()
            mask = np.zeros((height, width), dtype=np.uint8)
            reproject(source=source_mask, destination=mask, src_transform=dataset.transform, src_crs=dataset.crs,
                      dst_transform=transform, dst_crs="EPSG:6933", resampling=Resampling.nearest,
                      src_nodata=0, dst_nodata=0, init_dest_nodata=True)
            valid = mask > 0
            for index in range(1, row["bands"] + 1):
                target = np.full((height, width), np.nan, dtype=np.float32)
                reproject(source=rasterio.band(dataset, index), destination=target,
                          src_transform=dataset.transform, src_crs=dataset.crs,
                          src_nodata=dataset.nodatavals[index - 1], dst_transform=transform,
                          dst_crs="EPSG:6933", dst_nodata=np.nan, resampling=Resampling.bilinear,
                          init_dest_nodata=True)
                band_valid = valid & np.isfinite(target)
                if not band_valid.any():
                    continue
                low, high = np.percentile(target[band_valid], (2, 98))
                if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
                    scaled = np.zeros_like(target)
                else:
                    scaled = np.clip((target - low) / (high - low), 0, 1)
                scaled[~band_valid] = 0
                channels.append(scaled)
                valid &= band_valid
    if not channels:
        return np.zeros((height, width), dtype=np.float32), np.zeros((height, width), dtype=bool)
    return np.mean(np.stack(channels), axis=0, dtype=np.float32), valid


def polygon_area(coordinates: list[Any] | tuple[Any, ...]) -> float:
    def ring_area(ring: list[list[float]] | tuple[tuple[float, float], ...]) -> float:
        return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]))) / 2
    if not coordinates:
        return 0.0
    return max(0.0, ring_area(coordinates[0]) - sum(ring_area(ring) for ring in coordinates[1:]))


def coordinate_bounds(value: Any) -> list[float]:
    points: list[tuple[float, float]] = []
    def visit(item: Any) -> None:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and all(isinstance(x, (int, float)) for x in item[:2]):
            points.append((float(item[0]), float(item[1])))
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
    visit(value)
    return [min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points)]


def regions(mask: np.ndarray, severity: np.ndarray, transform: Affine, minimum: int, limit: int) -> tuple[list[dict[str, Any]], bool]:
    pixel_area = abs(transform.a * transform.e)
    selected: list[tuple[tuple[float, float, tuple[float, ...]], int, dict[str, Any]]] = []
    scanned = 0
    qualifying = 0
    for geometry, value in shapes(mask.astype(np.uint8), mask=mask, transform=transform, connectivity=8):
        scanned += 1
        if scanned > MAX_COMPONENTS_SCANNED:
            raise InputError(
                f"change mask exceeds the {MAX_COMPONENTS_SCANNED}-component safety limit"
            )
        if int(value) != 1:
            continue
        area = polygon_area(geometry["coordinates"])
        pixels = max(1, round(area / pixel_area))
        if pixels < minimum:
            continue
        native_bbox = coordinate_bounds(geometry["coordinates"])
        wgs84 = transform_bounds("EPSG:6933", "EPSG:4326", *native_bbox, densify_pts=21)
        row0 = max(0, math.floor((transform.f - native_bbox[3]) / abs(transform.e)))
        row1 = min(mask.shape[0], math.ceil((transform.f - native_bbox[1]) / abs(transform.e)))
        col0 = max(0, math.floor((native_bbox[0] - transform.c) / transform.a))
        col1 = min(mask.shape[1], math.ceil((native_bbox[2] - transform.c) / transform.a))
        local = severity[row0:row1, col0:col1]
        local_transform = transform * Affine.translation(col0, row0)
        component_mask = rasterize(
            [(geometry, 1)],
            out_shape=local.shape,
            transform=local_transform,
            fill=0,
            all_touched=False,
            dtype=np.uint8,
        ).astype(bool)
        # Intersect defensively with the source mask, but never use the whole
        # bounding-box mask: it can contain disconnected components inside a
        # polygon hole and would corrupt this component's severity statistics.
        component_mask &= mask[row0:row1, col0:col1]
        row = {"bbox_wgs84": list(wgs84), "area_km2": area / 1_000_000,
               "pixel_count": pixels,
               "mean_severity": float(local[component_mask].mean()) if component_mask.any() else 0.0,
               "maximum_severity": float(local[component_mask].max()) if component_mask.any() else 0.0}
        qualifying += 1
        # Keep only the requested top-k rows. Larger area/severity is better;
        # for an exact metric tie, the lexicographically smaller bbox is better.
        rank = (
            row["area_km2"],
            row["mean_severity"],
            tuple(-coordinate for coordinate in row["bbox_wgs84"]),
        )
        entry = (rank, -scanned, row)
        if len(selected) < limit:
            heapq.heappush(selected, entry)
        elif entry[:2] > selected[0][:2]:
            heapq.heapreplace(selected, entry)
    found = [entry[2] for entry in selected]
    found.sort(key=lambda item: (-item["area_km2"], -item["mean_severity"], item["bbox_wgs84"]))
    return found, qualifying > limit


def save_png(array: np.ndarray, path: Path) -> str:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise InputError(f"output file already exists: {path.name}") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            Image.fromarray(array).save(stream, format="PNG", optimize=False, compress_level=9)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return sha256(path)


def analyze(payload: dict[str, Any], output: Path, output_relative: str) -> tuple[str, dict[str, Any], list[str], bool]:
    rows = [inspect(payload["before"]), inspect(payload["after"])]
    transform, width, height, bounds, coarsened = analysis_grid(rows, payload["max_pixels"])
    before, before_valid = aligned_scene(rows[0], transform, width, height)
    after, after_valid = aligned_scene(rows[1], transform, width, height)
    observable = before_valid & after_valid
    observable_count = int(observable.sum())
    observable_fraction = observable_count / (width * height)
    source_valid_counts = [int(before_valid.sum()), int(after_valid.sum())]
    source_observable_coverage = [
        observable_count / count if count else 0.0 for count in source_valid_counts
    ]
    minimum_source_observable_coverage = min(source_observable_coverage)
    severity = np.abs(after - before)
    severity[~observable] = 0
    changed = observable & (severity >= payload["threshold"])
    changed_count = int(changed.sum())
    region_rows, region_truncated = regions(changed, severity, transform,
                                            payload["minimum_region_pixels"], payload["region_limit"])
    pixel_area = abs(transform.a * transform.e)
    if (
        observable_count < 100
        or observable_fraction < 0.01
        or minimum_source_observable_coverage < 0.01
    ):
        status = "indeterminate"
    elif any(item["pixel_count"] >= payload["minimum_region_pixels"] for item in region_rows):
        status = "detected"
    else:
        status = "no_material_change"
    difference_file = output / "difference.png"
    mask_file = output / "change-mask.png"
    difference_hash = save_png(np.round(np.clip(severity, 0, 1) * 255).astype(np.uint8), difference_file)
    try:
        overlay = np.zeros((height, width, 4), dtype=np.uint8)
        overlay[..., 0], overlay[..., 3] = changed.astype(np.uint8) * 255, changed.astype(np.uint8) * 180
        mask_hash = save_png(overlay, mask_file)
    except Exception:
        difference_file.unlink(missing_ok=True)
        raise
    prefix = f"{output_relative}/" if output_relative else ""
    warnings = ["analysis grid was coarsened to honor max_pixels"] if coarsened else []
    source_keys = (
        "collection", "record_id", "asset_id", "media_contract_version", "media_type",
        "media_role", "georeferencing_method", "sha256",
    )
    data = {"schema_version": "geo_change.v3", "status": status,
            "before": {key: rows[0][key] for key in source_keys},
            "after": {key: rows[1][key] for key in source_keys},
            "analysis_bounds_wgs84": list(transform_bounds("EPSG:6933", "EPSG:4326", *bounds, densify_pts=21)),
            "grid": {"crs": "EPSG:6933", "width": width, "height": height,
                     "pixel_area_m2": pixel_area, "coarsened": coarsened,
                     "extent_basis": "union_of_authoritative_raster_extents"},
            "quality": {"alignment": "metadata_aligned", "observable_pixels": observable_count,
                        "observable_fraction": observable_fraction,
                        "source_valid_pixels": {
                            "before": source_valid_counts[0], "after": source_valid_counts[1]
                        },
                        "source_observable_coverage": {
                            "before": source_observable_coverage[0],
                            "after": source_observable_coverage[1],
                        },
                        "minimum_source_observable_coverage": minimum_source_observable_coverage},
            "measurement": {"threshold": payload["threshold"], "normalization": "per_scene_bandwise_p02_p98",
                            "changed_pixels": changed_count, "changed_fraction_of_observable": changed_count / observable_count if observable_count else None,
                            "changed_area_km2": changed_count * pixel_area / 1_000_000},
            "regions": region_rows,
            "evidence": [{"kind": "normalized_absolute_difference", "file": prefix + "difference.png", "sha256": difference_hash},
                         {"kind": "thresholded_change_mask", "file": prefix + "change-mask.png", "sha256": mask_hash}],
            "limitations": ["Metadata alignment is not an independent sub-pixel registration estimate.",
                            "Per-scene percentile normalization can suppress scene-wide brightness change.",
                            "Changed pixels do not establish object identity or cause."]}
    return status, data, warnings, region_truncated


def emit_error(message: str, code: str = "invalid_input") -> None:
    print(json.dumps({"ok": False, "status": "error", "data": None, "warnings": [], "truncated": False,
                      "error": {"code": code, "message": message},
                      "provenance": {"implementation": "analyze_change.py/3.0.0"}},
                     sort_keys=True, separators=(",", ":")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("analyze",))
    parser.add_argument("--staging-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        staging = Path(args.staging_dir).resolve(strict=True)
        if not staging.is_dir():
            raise InputError("staging directory must be an existing directory")
        output, output_relative = safe_output(staging, args.output_dir)
        payload = read_input(staging)
        status, data, warnings, truncated = analyze(payload, output, output_relative)
        result = {"ok": True, "status": status, "data": data, "warnings": warnings,
                  "truncated": truncated, "provenance": {"implementation": "analyze_change.py/3.0.0"}}
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if len(encoded.encode()) > MAX_OUTPUT_BYTES:
            raise InputError("output exceeds the 4 MiB safety limit")
        print(encoded)
    except (InputError, OSError) as exc:
        print(f"change analysis failed: {exc}", file=sys.stderr)
        emit_error(str(exc))
        raise SystemExit(2)
    except Exception as exc:
        print(f"change analysis failed safely ({type(exc).__name__})", file=sys.stderr)
        emit_error("change analysis failed safely", "execution_failed")
        raise SystemExit(3)


if __name__ == "__main__":
    main()
