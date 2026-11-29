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
"""Render an exact Sentinel-2 vessel result over authoritative staged source bands."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from PIL import Image, ImageDraw, ImageFont
from PIL import __version__ as PILLOW_VERSION
from rasterio.enums import Resampling
from rasterio.transform import rowcol
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject, transform
from rasterio.windows import Window

# Import only the trusted bundled helpers from this portable skill package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vessel_report_common import (
    InputError,
    canonical,
    draw_hollow_circle,
    finite_number,
    html_report,
    markdown_report,
    parse_pages,
    require_text,
    sha256_bytes,
    sha256_file,
)

IMPLEMENTATION = "render_vessel_report.py/1.2.0"
MAX_INPUT_BYTES = 32 * 1024 * 1024
MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_SOURCE_PIXELS = 200_000_000
MAX_TOTAL_DETECTIONS = 50_000
MAX_VISUALIZED_CANDIDATES = 200
MAX_OVERVIEW_EDGE = 2048
MAX_OVERVIEW_PIXELS = 4_000_000
CHIP_SOURCE_PIXELS = 128
CHIP_DISPLAY_PIXELS = 256
SHEET_COLUMNS = 5
SHEET_ROWS = 4
SHEET_CAPACITY = SHEET_COLUMNS * SHEET_ROWS
LABEL_HEIGHT = 28
NATIVE_BLOCK_ROWS = 256
MARKER_RADIUS = 20
MARKER_WIDTH = 3
CLEAR_CENTER_RADIUS = 10
MEDIA_CONTRACT = re.compile(r"^2\.[0-9]+$")
SAFE_ASSET = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
RASTER_DRIVERS = {
    ".tif": "GTiff",
    ".tiff": "GTiff",
    ".jp2": "JP2OpenJPEG",
    ".j2k": "JP2OpenJPEG",
}
MEDIA_TYPES = {
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".jp2": "image/jp2",
    ".j2k": "image/jp2",
}
BANDS = ("B04", "B03", "B02")


def strict_keys(value: dict[str, Any], allowed: set[str], label: str) -> None:
    extras = sorted(set(value) - allowed)
    if extras:
        raise InputError(f"{label} contains unknown fields: {', '.join(extras)}")


def raster_env() -> rasterio.Env:
    return rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_SKIP="VRT WMS WCS HTTP",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="",
        GDAL_GEOREF_SOURCES="INTERNAL",
        GDAL_PAM_ENABLED="NO",
        GDAL_VRT_ENABLE_RAWRASTERBAND="NO",
    )


def reject_sidecars(path: Path, label: str) -> None:
    candidates = (
        path.with_name(path.name + ".aux.xml"),
        path.with_name(path.name + ".ovr"),
        path.with_name(path.name + ".msk"),
        path.with_suffix(".tfw"),
        path.with_suffix(".tifw"),
        path.with_suffix(".j2w"),
        path.with_suffix(".jp2w"),
        path.with_suffix(".wld"),
    )
    for candidate in candidates:
        try:
            candidate.lstat()
        except FileNotFoundError:
            continue
        raise InputError(f"{label} must not have an external raster sidecar")


def safe_staged_file(staging: Path, value: Any, label: str) -> tuple[Path, str]:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise InputError(f"{label} must be a bounded relative filename")
    relative = Path(value)
    suffix = relative.suffix.casefold()
    if relative.is_absolute() or ".." in relative.parts or suffix not in RASTER_DRIVERS:
        raise InputError(f"{label} must be a staged GeoTIFF or JPEG 2000 filename")
    candidate = staging / relative
    try:
        info = candidate.lstat()
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise InputError(f"{label} is not a readable staged file") from exc
    if (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISREG(info.st_mode)
        or not resolved.is_relative_to(staging)
    ):
        raise InputError(f"{label} must be a regular non-symlink staged file")
    if info.st_size > MAX_FILE_BYTES:
        raise InputError(f"{label} exceeds 512 MiB")
    reject_sidecars(resolved, label)
    return resolved, relative.as_posix()


def safe_output(staging: Path, value: str) -> tuple[Path, str]:
    relative = Path(value)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not relative.parts
        or len(value) > 512
    ):
        raise InputError("output directory must be a bounded path beneath staging")
    try:
        candidate = staging
        for part in relative.parts:
            candidate /= part
            info = candidate.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise InputError(
                    "output directory must be a real directory beneath staging"
                )
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise InputError("output directory must already exist") from exc
    if not resolved.is_relative_to(staging) or any(resolved.iterdir()):
        raise InputError("output directory must be empty and beneath staging")
    return resolved, relative.as_posix().rstrip("/")


def exclusive_write(path: Path, value: bytes) -> str:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise InputError(f"output file already exists: {path.name}") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return sha256_bytes(value)


def save_png(image: Image.Image, path: Path) -> str:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise InputError(f"output file already exists: {path.name}") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            image.save(stream, format="PNG", optimize=False, compress_level=9)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def validate_candidate(detection: Any, detection_label: str, seen: set[str]) -> None:
    if not isinstance(detection, dict):
        raise InputError(f"{detection_label} must be an object")
    candidate_id = require_text(detection.get("id"), f"{detection_label}.id", 128)
    if candidate_id in seen:
        raise InputError(f"duplicate candidate ID: {candidate_id}")
    seen.add(candidate_id)
    if detection.get("classification") != "vessel_candidate":
        raise InputError(f"{detection_label}.classification is invalid")
    geometry = detection.get("geometry")
    if (
        not isinstance(geometry, dict)
        or set(geometry) != {"type", "coordinates"}
        or geometry.get("type") != "Point"
    ):
        raise InputError(f"{detection_label}.geometry must be a GeoJSON Point")
    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, list) or len(coordinates) != 2:
        raise InputError(f"{detection_label}.geometry.coordinates is invalid")
    longitude = finite_number(coordinates[0], f"{detection_label}.longitude")
    latitude = finite_number(coordinates[1], f"{detection_label}.latitude")
    if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
        raise InputError(f"{detection_label}.geometry is outside WGS84 bounds")
    confidence = finite_number(
        detection.get("confidence"), f"{detection_label}.confidence"
    )
    if not 0 <= confidence <= 1:
        raise InputError(f"{detection_label}.confidence is outside [0, 1]")
    require_text(detection.get("score_type"), f"{detection_label}.score_type", 64)
    if detection.get("calibrated") is not False:
        raise InputError(f"{detection_label}.calibrated must be false")


def parse_artifact(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        "artifact_id",
        "content_hash",
        "metadata",
    }:
        raise InputError(
            "artifact requires identity, content_hash, and validated metadata"
        )
    artifact_id = require_text(value["artifact_id"], "artifact_id", 128)
    if (
        not SAFE_ASSET.fullmatch(artifact_id)
        or not isinstance(value["content_hash"], str)
        or not SHA256.fullmatch(value["content_hash"])
    ):
        raise InputError("artifact identity is invalid")
    metadata = value["metadata"]
    if (
        not isinstance(metadata, dict)
        or metadata.get("artifact_id") != artifact_id
        or metadata.get("gkb_schema") != "1.0"
        or metadata.get("kind") != "observation"
        or metadata.get("document_type") != "finding"
    ):
        raise InputError("artifact must be a standard saved observation finding")
    extensions = metadata.get("extensions", {})
    detection = extensions.get("geonemo.ship-detection/v4")
    required = {
        "service_result_schema",
        "run_id",
        "sensor",
        "source",
        "detections",
        "total",
        "limitations",
        "provenance",
        "completed_at",
        "analysis_digest",
        "page_digests",
    }
    if (
        not isinstance(detection, dict)
        or set(detection) != required
        or detection["service_result_schema"] != "vessel-detection-result/v1"
        or detection["sensor"] != "sentinel-2"
    ):
        raise InputError("artifact requires a validated Sentinel-2 Ship detection v4")
    if (
        not isinstance(detection["total"], int)
        or isinstance(detection["total"], bool)
        or not 0 <= detection["total"] <= MAX_TOTAL_DETECTIONS
    ):
        raise InputError("artifact candidate total is invalid")
    if (
        not isinstance(detection["detections"], list)
        or len(detection["detections"]) != detection["total"]
    ):
        raise InputError("artifact candidate list is incomplete")
    seen: set[str] = set()
    for index, candidate in enumerate(detection["detections"]):
        validate_candidate(candidate, f"artifact.detections[{index}]", seen)
    hashes = detection["page_digests"]
    if (
        not isinstance(hashes, list)
        or not hashes
        or any(
            not isinstance(item, str) or not SHA256.fullmatch(item) for item in hashes
        )
    ):
        raise InputError("artifact original page digests are invalid")
    aggregate = {
        key: detection[key]
        for key in required
        - {"page_digests", "analysis_digest", "service_result_schema"}
    }
    aggregate["schema_version"] = detection["service_result_schema"]
    if sha256_bytes(canonical(aggregate)) != detection["analysis_digest"]:
        raise InputError("artifact analysis digest mismatch")
    observation = extensions.get("geonemo.ship-observation/v4")
    if observation is not None:
        for key in (
            "run_id",
            "sensor",
            "source",
            "detections",
            "limitations",
            "provenance",
            "completed_at",
            "analysis_digest",
            "page_digests",
        ):
            if observation.get(key) != detection[key]:
                raise InputError("artifact Ship extensions disagree")
        if observation.get("count") != detection["total"]:
            raise InputError("artifact Ship counts disagree")
    return {
        **{
            key: detection[key]
            for key in (
                "run_id",
                "source",
                "provenance",
                "limitations",
                "completed_at",
                "detections",
                "total",
            )
        },
        "page_hashes": hashes,
        "artifact": {
            "artifact_id": artifact_id,
            "content_hash": value["content_hash"],
            "analysis_digest": detection["analysis_digest"],
        },
        "quality_measures": metadata.get("measures", {}),
    }


def parse_bands(
    staging: Path, value: Any, source: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    if not isinstance(value, list) or len(value) != 3:
        raise InputError("bands must contain exactly B04, B03, and B02")
    parsed: dict[str, dict[str, Any]] = {}
    allowed = {
        "band",
        "collection",
        "record_id",
        "asset_id",
        "media_contract_version",
        "media_type",
        "media_role",
        "georeferencing_method",
        "file",
        "sha256",
    }
    for index, item in enumerate(value):
        label = f"bands[{index}]"
        if not isinstance(item, dict):
            raise InputError(f"{label} must be an object")
        strict_keys(item, allowed, label)
        band = item.get("band")
        if band not in BANDS or band in parsed:
            raise InputError(
                f"{label}.band must be one unique value from B04, B03, and B02"
            )
        collection = require_text(item.get("collection"), f"{label}.collection")
        record_id = require_text(item.get("record_id"), f"{label}.record_id")
        if (collection, record_id) != (source["collection"], source["record_id"]):
            raise InputError(f"{label} does not match the detection source")
        asset_id = require_text(item.get("asset_id"), f"{label}.asset_id", 256)
        if not SAFE_ASSET.fullmatch(asset_id):
            raise InputError(f"{label}.asset_id is invalid")
        contract = item.get("media_contract_version")
        if not isinstance(contract, str) or not MEDIA_CONTRACT.fullmatch(contract):
            raise InputError(
                f"{label}.media_contract_version must be compatible with 2.x"
            )
        if item.get("media_role") != "source":
            raise InputError(f"{label}.media_role must be source")
        if item.get("georeferencing_method") != "affine_crs":
            raise InputError(f"{label} must be staged with affine_crs georeferencing")
        path, relative = safe_staged_file(staging, item.get("file"), f"{label}.file")
        if item.get("media_type") != MEDIA_TYPES[path.suffix.casefold()]:
            raise InputError(f"{label}.media_type does not match its file")
        expected_hash = item.get("sha256")
        if not isinstance(expected_hash, str) or not SHA256.fullmatch(expected_hash):
            raise InputError(f"{label}.sha256 must be a lowercase SHA-256")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise InputError(f"{label} checksum does not match the staged file")
        parsed[band] = {**item, "file": relative, "path": path, "sha256": actual_hash}
    if set(parsed) != set(BANDS):
        raise InputError("bands must contain exactly B04, B03, and B02")
    return parsed


def read_input(staging: Path) -> dict[str, Any]:
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError("input exceeds 32 MiB")
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise InputError("stdin must contain one JSON object") from exc
    if not isinstance(value, dict):
        raise InputError("input must be an object")
    strict_keys(value, {"result_pages", "artifact", "bands", "media_receipts"}, "input")
    if ("result_pages" in value) == ("artifact" in value):
        raise InputError("supply exactly one result_pages or saved artifact input")
    result = (
        parse_artifact(value["artifact"])
        if "artifact" in value
        else parse_pages(value["result_pages"])
    )
    bands = parse_bands(staging, value.get("bands"), result["source"])
    receipts = value.get("media_receipts")
    if receipts is not None:
        validate_media_receipts(receipts, bands, result["source"])
    if "artifact" in value and receipts is None:
        raise InputError("saved artifact rendering requires verified media receipts")
    return {"result": result, "bands": bands, "media_receipts": receipts}


def validate_media_receipts(
    value: Any, bands: dict[str, Any], source: dict[str, Any]
) -> None:
    if not isinstance(value, dict) or set(value) != {
        "discovery",
        "manifest",
        "inspection",
        "downloads",
    }:
        raise InputError(
            "media receipts require discovery, manifest, inspection, and downloads"
        )
    if value["discovery"].get("media_contract_version") != "2.1":
        raise InputError("media discovery must describe contract 2.1")
    manifest = value["manifest"]
    if manifest.get("source") != source or manifest.get("complete") is not True:
        raise InputError("media manifest receipt does not match the complete source")
    for name in ("inspection", "downloads"):
        rows = value[name]
        if not isinstance(rows, list) or len(rows) != 3:
            raise InputError(
                "media receipts must identify exactly three RGB measurements"
            )
        for band in BANDS:
            matches = [
                row for row in rows if row.get("asset_id") == bands[band]["asset_id"]
            ]
            if len(matches) != 1:
                raise InputError("media receipt asset identity mismatch")
            row = matches[0]
            if (
                row.get("semantic_role") != "measurement"
                or row.get("resolution_m") != 10
                or row.get("spectral_band") != band
            ):
                raise InputError("RGB assets must be unique 10-metre measurements")
            if (
                row.get("sha256") != bands[band]["sha256"]
                or row.get("byte_size") != bands[band]["path"].stat().st_size
            ):
                raise InputError("media receipt checksum or size mismatch")
            if name == "downloads" and row.get("http_role") != "manifest":
                raise InputError("HTTP downloads must have role manifest")


def expected_driver(path: Path) -> str:
    return RASTER_DRIVERS[path.suffix.casefold()]


def require_self_contained(dataset: Any, path: Path, label: str) -> None:
    if dataset.driver != expected_driver(path):
        raise InputError(f"{label} extension does not match its raster driver")
    expected = path.resolve(strict=True)
    files = dataset.files
    if len(files) != 1 or any(
        item.startswith("/vsi") or "://" in item or Path(item).resolve() != expected
        for item in files
    ):
        raise InputError(f"{label} must be a self-contained raster")
    if dataset.crs is None or not dataset.crs.to_wkt() or dataset.transform is None:
        raise InputError(f"{label} lacks valid CRS and affine georeferencing")
    if (
        not 1 <= dataset.count <= 16
        or dataset.width * dataset.height > MAX_SOURCE_PIXELS
    ):
        raise InputError(f"{label} exceeds raster bounds")
    if (
        dataset.width <= 0
        or dataset.height <= 0
        or not all(math.isfinite(number) for number in dataset.transform[:6])
    ):
        raise InputError(f"{label} has invalid dimensions or transform")


def overview_shape(width: int, height: int) -> tuple[int, int]:
    scale = min(
        1.0,
        MAX_OVERVIEW_EDGE / max(width, height),
        math.sqrt(MAX_OVERVIEW_PIXELS / (width * height)),
    )
    return max(1, math.floor(width * scale)), max(1, math.floor(height * scale))


def overview_transform(reference: Any, width: int, height: int) -> Affine:
    return reference.transform * Affine.scale(
        reference.width / width, reference.height / height
    )


def aligned_band(
    dataset: Any, reference: Any, width: int, height: int, transform_out: Affine
) -> tuple[np.ndarray, np.ndarray]:
    data = np.full((height, width), np.nan, dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)
    reproject(
        source=rasterio.band(dataset, 1),
        destination=data,
        src_transform=dataset.transform,
        src_crs=dataset.crs,
        src_nodata=dataset.nodatavals[0],
        dst_transform=transform_out,
        dst_crs=reference.crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
        init_dest_nodata=True,
    )
    reproject(
        source=dataset.dataset_mask(),
        destination=mask,
        src_transform=dataset.transform,
        src_crs=dataset.crs,
        src_nodata=0,
        dst_transform=transform_out,
        dst_crs=reference.crs,
        dst_nodata=0,
        resampling=Resampling.nearest,
        init_dest_nodata=True,
    )
    valid = (mask > 0) & np.isfinite(data)
    return data, valid


def stretch_rgb(
    channels: list[np.ndarray], valid: np.ndarray
) -> tuple[np.ndarray, list[dict[str, float]]]:
    output: list[np.ndarray] = []
    stretches: list[dict[str, float]] = []
    for band, channel in zip(BANDS, channels):
        values = channel[valid]
        if not values.size:
            raise InputError("the staged bands have no common valid pixels")
        low, high = (float(item) for item in np.percentile(values, (2, 98)))
        if not math.isfinite(low) or not math.isfinite(high) or high <= low:
            raise InputError(
                f"{band} cannot be visualized because its percentile range is empty"
            )
        scaled = np.clip((channel - low) / (high - low), 0, 1)
        scaled[~valid] = 0
        output.append(np.round(scaled * 255).astype(np.uint8))
        stretches.append({"band": band, "low": low, "high": high})
    return np.stack(output, axis=-1), stretches


def candidate_pixels(
    detections: list[dict[str, Any]], reference: Any, valid: np.ndarray
) -> tuple[list[dict[str, Any]], list[str]]:
    longitudes = [item["geometry"]["coordinates"][0] for item in detections]
    latitudes = [item["geometry"]["coordinates"][1] for item in detections]
    if longitudes:
        xs, ys = transform("EPSG:4326", reference.crs, longitudes, latitudes)
    else:
        xs, ys = [], []
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    overview_height, overview_width = valid.shape
    for sequence, (detection, x, y) in enumerate(zip(detections, xs, ys), start=1):
        row, column = rowcol(
            reference.transform, x, y, op=lambda pixel: np.floor(pixel + 1e-9)
        )
        inside = 0 <= row < reference.height and 0 <= column < reference.width
        overview_row = (
            min(
                overview_height - 1,
                max(0, math.floor(row * overview_height / reference.height)),
            )
            if inside
            else None
        )
        overview_column = (
            min(
                overview_width - 1,
                max(0, math.floor(column * overview_width / reference.width)),
            )
            if inside
            else None
        )
        observable = bool(inside and valid[overview_row, overview_column])
        status = (
            "renderable" if observable else "nodata" if inside else "outside_raster"
        )
        if status != "renderable":
            warnings.append(f"candidate {detection['id']} was not rendered: {status}")
        rows.append(
            {
                "sequence": sequence,
                "id": detection["id"],
                "detection": detection,
                "source_row": int(row),
                "source_column": int(column),
                "overview_row": overview_row,
                "overview_column": overview_column,
                "status": status,
            }
        )
    return rows, warnings


def render_native_overview(
    vrts: list[Any],
    reference: Any,
    candidates: list[dict[str, Any]],
    stretches: list[dict[str, float]],
    path: Path,
) -> str:
    """Write a native-grid RGB PNG with hollow, center-safe candidate circles."""

    temporary = path.with_name(f".{path.name}.rgb.tmp")
    byte_count = reference.width * reference.height * len(BANDS)
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(temporary, flags, 0o600)
    try:
        os.ftruncate(descriptor, byte_count)
    finally:
        os.close(descriptor)

    rgb: np.memmap[Any, Any] | None = None
    image: Image.Image | None = None
    try:
        rgb = np.memmap(
            temporary,
            mode="r+",
            dtype=np.uint8,
            shape=(reference.height, reference.width, len(BANDS)),
        )
        for row_start in range(0, reference.height, NATIVE_BLOCK_ROWS):
            rows = min(NATIVE_BLOCK_ROWS, reference.height - row_start)
            window = Window(0, row_start, reference.width, rows)
            masks = [
                vrt.read_masks(1, window=window, resampling=Resampling.nearest) > 0
                for vrt in vrts
            ]
            valid = np.logical_and.reduce(masks)
            for channel_index, (vrt, stretch) in enumerate(zip(vrts, stretches)):
                channel = vrt.read(1, window=window).astype(np.float32)
                scaled = np.clip(
                    (channel - stretch["low"]) / (stretch["high"] - stretch["low"]),
                    0,
                    1,
                )
                scaled[~valid] = 0
                rgb[row_start : row_start + rows, :, channel_index] = np.round(
                    scaled * 255
                ).astype(np.uint8)
        rgb.flush()

        center_patches: list[tuple[int, int, np.ndarray]] = []
        for item in candidates:
            if item["status"] != "renderable":
                continue
            column, row = item["source_column"], item["source_row"]
            column0 = max(0, column - CLEAR_CENTER_RADIUS)
            row0 = max(0, row - CLEAR_CENTER_RADIUS)
            column1 = min(reference.width, column + CLEAR_CENTER_RADIUS + 1)
            row1 = min(reference.height, row + CLEAR_CENTER_RADIUS + 1)
            center_patches.append(
                (column0, row0, np.array(rgb[row0:row1, column0:column1], copy=True))
            )

        image = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(image)
        for item in candidates:
            if item["status"] == "renderable":
                draw_hollow_circle(
                    draw,
                    item["source_column"],
                    item["source_row"],
                    MARKER_RADIUS,
                )
        del draw
        for column, row, patch in center_patches:
            image.paste(Image.fromarray(patch, mode="RGB"), (column, row))
        return save_png(image, path)
    finally:
        if image is not None:
            image.close()
        if rgb is not None:
            del rgb
        temporary.unlink(missing_ok=True)


def chip_rgb(
    vrts: list[Any], item: dict[str, Any], stretches: list[dict[str, float]]
) -> Image.Image:
    half = CHIP_SOURCE_PIXELS // 2
    requested_column = item["source_column"] - half
    requested_row = item["source_row"] - half
    source_column0 = max(0, requested_column)
    source_row0 = max(0, requested_row)
    source_column1 = min(vrts[0].width, requested_column + CHIP_SOURCE_PIXELS)
    source_row1 = min(vrts[0].height, requested_row + CHIP_SOURCE_PIXELS)
    scale = CHIP_DISPLAY_PIXELS / CHIP_SOURCE_PIXELS
    target_column0 = round((source_column0 - requested_column) * scale)
    target_row0 = round((source_row0 - requested_row) * scale)
    target_column1 = round((source_column1 - requested_column) * scale)
    target_row1 = round((source_row1 - requested_row) * scale)
    target_width = target_column1 - target_column0
    target_height = target_row1 - target_row0
    window = Window(
        source_column0,
        source_row0,
        source_column1 - source_column0,
        source_row1 - source_row0,
    )
    channels: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for vrt in vrts:
        data = np.zeros((CHIP_DISPLAY_PIXELS, CHIP_DISPLAY_PIXELS), dtype=np.float32)
        mask = np.zeros((CHIP_DISPLAY_PIXELS, CHIP_DISPLAY_PIXELS), dtype=bool)
        if target_width > 0 and target_height > 0:
            data[target_row0:target_row1, target_column0:target_column1] = vrt.read(
                1,
                window=window,
                out_shape=(target_height, target_width),
                resampling=Resampling.bilinear,
            ).astype(np.float32)
            mask[target_row0:target_row1, target_column0:target_column1] = (
                vrt.read_masks(
                    1,
                    window=window,
                    out_shape=(target_height, target_width),
                    resampling=Resampling.nearest,
                )
                > 0
            )
        channels.append(data)
        masks.append(mask)
    valid = np.logical_and.reduce(masks)
    output: list[np.ndarray] = []
    for channel, stretch in zip(channels, stretches):
        scaled = np.clip(
            (channel - stretch["low"]) / (stretch["high"] - stretch["low"]), 0, 1
        )
        scaled[~valid] = 0
        output.append(np.round(scaled * 255).astype(np.uint8))
    image = Image.fromarray(np.stack(output, axis=-1), mode="RGB")
    draw_hollow_circle(
        ImageDraw.Draw(image),
        CHIP_DISPLAY_PIXELS // 2,
        CHIP_DISPLAY_PIXELS // 2,
        20,
        width=3,
    )
    return image


def render_sheets(
    vrts: list[Any],
    candidates: list[dict[str, Any]],
    stretches: list[dict[str, float]],
    output: Path,
    prefix: str,
) -> list[dict[str, Any]]:
    selected = [
        item
        for item in candidates[:MAX_VISUALIZED_CANDIDATES]
        if item["status"] == "renderable"
    ]
    artifacts: list[dict[str, Any]] = []
    font = ImageFont.load_default()
    panel_height = CHIP_DISPLAY_PIXELS + LABEL_HEIGHT
    for sheet_index in range(0, len(selected), SHEET_CAPACITY):
        subset = selected[sheet_index : sheet_index + SHEET_CAPACITY]
        sheet = Image.new(
            "RGB",
            (SHEET_COLUMNS * CHIP_DISPLAY_PIXELS, SHEET_ROWS * panel_height),
            color=(24, 24, 24),
        )
        draw = ImageDraw.Draw(sheet)
        for position, item in enumerate(subset):
            x = (position % SHEET_COLUMNS) * CHIP_DISPLAY_PIXELS
            y = (position // SHEET_COLUMNS) * panel_height
            sheet.paste(chip_rgb(vrts, item, stretches), (x, y))
            score = item["detection"]["confidence"]
            label = f"{item['sequence']}: {item['id']}  score={score:.4f}"
            draw.text(
                (x + 5, y + CHIP_DISPLAY_PIXELS + 7),
                label[:46],
                fill=(255, 255, 255),
                font=font,
            )
        number = sheet_index // SHEET_CAPACITY + 1
        name = f"candidate-sheet-{number:03d}.png"
        path = output / name
        digest = save_png(sheet, path)
        artifacts.append(
            {
                "kind": "candidate_sheet",
                "file": f"{prefix}/{name}",
                "sha256": digest,
                "width": sheet.width,
                "height": sheet.height,
                "candidates": [item["id"] for item in subset],
            }
        )
    return artifacts


def public_band(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in (
            "band",
            "collection",
            "record_id",
            "asset_id",
            "media_contract_version",
            "media_type",
            "media_role",
            "georeferencing_method",
            "file",
            "sha256",
        )
    }


def render(
    payload: dict[str, Any], output: Path, output_relative: str
) -> dict[str, Any]:
    result, bands = payload["result"], payload["bands"]
    with raster_env(), ExitStack() as stack:
        datasets = {
            band: stack.enter_context(
                rasterio.open(
                    bands[band]["path"],
                    driver=expected_driver(bands[band]["path"]),
                    sharing=False,
                )
            )
            for band in BANDS
        }
        for band, dataset in datasets.items():
            require_self_contained(dataset, bands[band]["path"], band)
        reference = datasets["B04"]
        width, height = overview_shape(reference.width, reference.height)
        transform_out = overview_transform(reference, width, height)
        channels: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for band in BANDS:
            channel, mask = aligned_band(
                datasets[band], reference, width, height, transform_out
            )
            channels.append(channel)
            masks.append(mask)
        valid = np.logical_and.reduce(masks)
        sampling_rgb, stretches = stretch_rgb(channels, valid)
        del sampling_rgb, channels, masks
        candidates, candidate_warnings = candidate_pixels(
            result["detections"], reference, valid
        )
        prefix = output_relative + "/" if output_relative else ""
        vrts = [
            stack.enter_context(
                WarpedVRT(
                    datasets[band],
                    crs=reference.crs,
                    transform=reference.transform,
                    width=reference.width,
                    height=reference.height,
                    resampling=Resampling.bilinear,
                )
            )
            for band in BANDS
        ]
        overview_name = "overview.png"
        overview_hash = render_native_overview(
            vrts,
            reference,
            candidates,
            stretches,
            output / overview_name,
        )
        artifacts: list[dict[str, Any]] = [
            {
                "kind": "overview",
                "file": prefix + overview_name,
                "sha256": overview_hash,
                "width": reference.width,
                "height": reference.height,
            }
        ]
        artifacts.extend(
            render_sheets(vrts, candidates, stretches, output, output_relative)
        )

        source_display = {
            "source_width": reference.width,
            "source_height": reference.height,
            "source_crs": reference.crs.to_string(),
            "source_pixel_size": [
                abs(reference.transform.a),
                abs(reference.transform.e),
            ],
        }

    renderable = [item for item in candidates if item["status"] == "renderable"]
    selected = candidates[:MAX_VISUALIZED_CANDIDATES]
    warnings = list(candidate_warnings)
    truncated = result["total"] > MAX_VISUALIZED_CANDIDATES
    if truncated:
        warnings.append(
            f"candidate sheets include only the first {MAX_VISUALIZED_CANDIDATES} candidates in service-result order; detector totals are unchanged"
        )
    manifest: dict[str, Any] = {
        "schema_version": "vessel-detection-visual-report/v1",
        "renderer": IMPLEMENTATION,
        "renderer_runtime": {
            "numpy": np.__version__,
            "pillow": PILLOW_VERSION,
            "rasterio": rasterio.__version__,
        },
        "run_id": result["run_id"],
        "source": result["source"],
        "detector_provenance": result["provenance"],
        "completed_at": result["completed_at"],
        "result_page_sha256": result["page_hashes"],
        "bands": [public_band(bands[band]) for band in BANDS],
        "display": {
            "profile": "sentinel-2-true-color-b04-b03-b02",
            "normalization": "per_band_p02_p98_on_bounded_sampling_grid",
            "stretch": stretches,
            "stretch_sample_max_edge": MAX_OVERVIEW_EDGE,
            "overview_grid": "native_b04",
            **source_display,
            "marker": {
                "shape": "hollow_circle",
                "radius_source_pixels": MARKER_RADIUS,
                "line_width_source_pixels": MARKER_WIDTH,
                "clear_center_radius_source_pixels": CLEAR_CENTER_RADIUS,
            },
            "viewer": {
                "pan": True,
                "fit": True,
                "one_to_one": True,
                "unbounded_overzoom": True,
                "findings_table": "all_service_results",
            },
            "chip_source_pixels": CHIP_SOURCE_PIXELS,
            "chip_display_pixels": CHIP_DISPLAY_PIXELS,
        },
        "counts": {
            "detector_total": result["total"],
            "table_candidates": len(candidates),
            "rendered_markers": len(renderable),
            "visualized_candidates": sum(
                1 for item in selected if item["status"] == "renderable"
            ),
            "skipped_candidates": sum(
                1 for item in candidates if item["status"] != "renderable"
            ),
        },
        "candidate_visualization": [
            {
                "sequence": item["sequence"],
                "id": item["id"],
                "status": item["status"],
                "source_pixel": [item["source_column"], item["source_row"]]
                if item["status"] != "outside_raster"
                else None,
            }
            for item in selected
        ],
        "artifacts": artifacts,
        "warnings": warnings,
        "limitations": [
            *result["limitations"],
            "The true-color stretch is for presentation and is not detector preprocessing.",
            "Overlays visualize existing detector output and do not independently validate vessel presence, identity, intent, or detector accuracy.",
        ],
        "truncated": truncated,
    }
    if "artifact" in result:
        manifest["artifact"] = result["artifact"]
        manifest["quality_measures"] = result["quality_measures"]
    if payload.get("media_receipts") is not None:
        manifest["media_receipts"] = payload["media_receipts"]
    markdown = markdown_report(manifest)
    report_md_hash = exclusive_write(output / "report.md", markdown.encode())
    page = html_report(markdown, manifest, candidates)
    report_html_hash = exclusive_write(output / "report.html", page.encode())
    manifest["artifacts"].extend(
        [
            {
                "kind": "markdown_report",
                "file": prefix + "report.md",
                "sha256": report_md_hash,
            },
            {
                "kind": "html_report",
                "file": prefix + "report.html",
                "sha256": report_html_hash,
            },
        ]
    )
    manifest_bytes = (
        json.dumps(
            manifest, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
        ).encode()
        + b"\n"
    )
    manifest_hash = exclusive_write(output / "manifest.json", manifest_bytes)
    return {
        "ok": True,
        "status": "complete",
        "data": {
            "manifest": manifest,
            "manifest_file": prefix + "manifest.json",
            "manifest_sha256": manifest_hash,
        },
        "warnings": warnings,
        "truncated": truncated,
        "provenance": {"implementation": IMPLEMENTATION},
    }


def error_response(message: str, code: str = "invalid_input") -> dict[str, Any]:
    return {
        "ok": False,
        "status": "error",
        "data": None,
        "warnings": [],
        "truncated": False,
        "error": {"code": code, "message": message},
        "provenance": {"implementation": IMPLEMENTATION},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render",))
    parser.add_argument("--staging-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        staging = Path(args.staging_dir).resolve(strict=True)
        if not staging.is_dir():
            raise InputError("staging directory must be an existing directory")
        output, output_relative = safe_output(staging, args.output_dir)
        payload = read_input(staging)
        print(
            json.dumps(
                render(payload, output, output_relative),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        )
    except (InputError, OSError) as exc:
        print(f"vessel report rendering failed: {exc}", file=sys.stderr)
        print(
            json.dumps(error_response(str(exc)), sort_keys=True, separators=(",", ":"))
        )
        raise SystemExit(2)
    except Exception as exc:  # noqa: BLE001 - fail closed without exposing runtime details
        print(
            f"vessel report rendering failed safely ({type(exc).__name__})",
            file=sys.stderr,
        )
        print(
            json.dumps(
                error_response(
                    "vessel report rendering failed safely", "execution_failed"
                ),
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        raise SystemExit(3)


if __name__ == "__main__":
    main()
