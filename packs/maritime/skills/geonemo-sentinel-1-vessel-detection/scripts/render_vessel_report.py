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
"""Render exact S1 results on the native VV measurement grid, offline."""

from __future__ import annotations

import argparse
import json
import math
import re
import stat
import sys
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from PIL import __version__ as pillow_version
from rasterio.control import GroundControlPoint
from rasterio.enums import Resampling
from rasterio.transform import GCPTransformer
from rasterio.warp import transform
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vessel_report_common import (
    InputError,
    canonical,
    finite_number,
    require_text,
    draw_hollow_circle,
    html_report,
    markdown_report,
    parse_pages,
    sha256_bytes,
    sha256_file,
)

IMPLEMENTATION = "s1-render-vessel-report/1.1.1"
MAX_INPUT_BYTES = 32 * 1024**2
MAX_SOURCE_PIXELS = 600_000_000
MAX_VISUALIZED_CANDIDATES = 200
CLEAR_CENTER_RADIUS = 10
MAX_TOTAL_DETECTIONS = 50_000
SAFE_ASSET = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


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
        or detection["sensor"] != "sentinel-1"
    ):
        raise InputError("artifact requires a validated Sentinel-1 Ship detection v4")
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


def staged_file(staging: Path, value: Any, checksum: Any, *, xml=False) -> Path:
    if not isinstance(value, str) or len(value) > 512:
        raise InputError("source file is invalid")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise InputError("source must be beneath staging")
    path = staging
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise InputError("source paths may not contain symlinks")
    path = path.resolve(strict=True)
    if not path.is_relative_to(staging) or not stat.S_ISREG(path.stat().st_mode):
        raise InputError("source is not a regular staged file")
    maximum = 8 * 1024**2 if xml else 2 * 1024**3
    if path.stat().st_size > maximum:
        raise InputError("source exceeds its byte limit")
    if (
        not isinstance(checksum, str)
        or len(checksum) != 64
        or sha256_file(path) != checksum
    ):
        raise InputError("source checksum mismatch")
    if not xml and path.suffix.lower() not in {".tif", ".tiff"}:
        raise InputError("VV source must be a TIFF")
    for suffix in (".aux.xml", ".ovr", ".msk"):
        if path.with_name(path.name + suffix).exists():
            raise InputError("external raster sidecars are unsupported")
    return path


def annotation_gcps(path: Path, width: int, height: int):
    payload = path.read_bytes()
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise InputError("annotation DTDs and entities are unsupported")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise InputError("invalid annotation XML") from exc
    name = lambda e: e.tag.rsplit("}", 1)[-1]
    values = {name(e): (e.text or "").strip() for e in root.iter()}
    if values.get("polarisation", "").upper() != "VV" or values.get("mode") != "IW":
        raise InputError("annotation does not identify VV IW imagery")
    if (
        int(values.get("numberOfSamples", "0")),
        int(values.get("numberOfLines", "0")),
    ) != (
        width,
        height,
    ):
        raise InputError("annotation dimensions differ from measurement")
    lists = [e for e in root.iter() if name(e) == "geolocationGridPointList"]
    if len(lists) != 1:
        raise InputError("annotation needs one geolocation grid")
    points = [e for e in lists[0] if name(e) == "geolocationGridPoint"]
    if not 3 <= len(points) <= 16_500 or int(lists[0].get("count", "0")) != len(points):
        raise InputError("annotation grid count is invalid")
    gcps = []
    for point in points:
        v = {name(e): float(e.text or "") for e in point}
        row, col, lat, lon = v["line"], v["pixel"], v["latitude"], v["longitude"]
        if (
            not all(math.isfinite(x) for x in (row, col, lat, lon))
            or not 0 <= row < height
            or not 0 <= col < width
            or not -90 <= lat <= 90
            or not -180 <= lon <= 180
        ):
            raise InputError("annotation grid coordinates are invalid")
        gcps.append(GroundControlPoint(row=row + 0.5, col=col + 0.5, x=lon, y=lat))
    for coords in ([(g.row, g.col) for g in gcps], [(g.x, g.y) for g in gcps]):
        p = np.array(coords)
        if np.linalg.matrix_rank(p - p[0]) < 2:
            raise InputError("annotation geolocation grid is degenerate")
    if (
        min(g.row for g in gcps) > 0.5
        or max(g.row for g in gcps) < height - 0.5
        or min(g.col for g in gcps) > 0.5
        or max(g.col for g in gcps) < width - 0.5
    ):
        raise InputError("annotation grid does not cover the measurement")
    return gcps


def geolocation(dataset, descriptor, staging, stack):
    # The descriptor must agree with the authoritative raster-first precedence.
    if dataset.crs is not None and not dataset.transform.is_identity:
        method, crs, locator = "affine_crs", dataset.crs, dataset.transform
    else:
        gcps, crs = dataset.gcps
        if gcps and crs:
            method = "embedded_gcps"
        else:
            method = "safe_annotation_gcps"
            annotation = descriptor.get("annotation")
            if not isinstance(annotation, dict) or set(annotation) != {
                "file",
                "sha256",
                "asset_id",
            }:
                raise InputError("exact checksum-bound annotation is required")
            path = staged_file(
                staging, annotation["file"], annotation["sha256"], xml=True
            )
            gcps = annotation_gcps(path, dataset.width, dataset.height)
            crs = rasterio.crs.CRS.from_epsg(4326)
        if len(gcps) < 3 or any(
            not all(math.isfinite(v) for v in (g.row, g.col, g.x, g.y)) for g in gcps
        ):
            raise InputError("invalid product GCP grid")
        locator = stack.enter_context(GCPTransformer(gcps))
    if descriptor.get("georeferencing_method") != method:
        raise InputError("georeferencing receipt differs from the staged product")
    return method, crs, locator


def candidate_pixels(result, src, crs, locator, method, valid):
    detections = result["detections"]
    xy = [d["geometry"]["coordinates"] for d in detections]
    xs, ys = (
        transform("EPSG:4326", crs, [p[0] for p in xy], [p[1] for p in xy])
        if xy
        else ([], [])
    )
    if method == "affine_crs":
        pixels = [(~locator) * (x, y) for x, y in zip(xs, ys)]
    else:
        rows, cols = locator.rowcol(xs, ys, op=lambda v: v) if xy else ([], [])
        pixels = list(zip(cols, rows))
    candidates, warnings = [], []
    for sequence, (d, (col, row)) in enumerate(zip(detections, pixels), 1):
        row, col = math.floor(row + 1e-8), math.floor(col + 1e-8)
        inside = 0 <= row < src.height and 0 <= col < src.width
        if inside:
            native = src.read(1, window=Window(col, row, 1, 1), masked=True)
            observable = not np.ma.getmaskarray(native)[0, 0] and native[0, 0] != 0
        else:
            observable = False
        status = (
            "renderable" if observable else "nodata" if inside else "outside_raster"
        )
        if status != "renderable":
            warnings.append(f"candidate {d['id']} was not rendered: {status}")
        candidates.append(
            {
                "sequence": sequence,
                "id": d["id"],
                "detection": d,
                "status": status,
                "source_row": row,
                "source_column": col,
            }
        )
    return candidates, warnings


def display_values(raw):
    values = raw.astype("float32")
    return 20 * np.log10(np.maximum(values, 1))


def gray(raw, low, high):
    valid = ~np.ma.getmaskarray(raw) & (raw.filled(0) != 0)
    scaled = np.clip((display_values(raw.filled(0)) - low) / (high - low), 0, 1)
    scaled[~valid] = 0
    return np.round(scaled * 255).astype("uint8")


def save_png(image, path):
    with path.open("xb") as stream:
        image.save(stream, format="PNG", optimize=False, compress_level=6)
    return sha256_file(path)


def validate_media_receipts(value, descriptor, source, staging):
    if not isinstance(value, dict) or set(value) != {
        "discovery", "manifest", "inspection", "downloads"
    }:
        raise InputError("media receipts require discovery, manifest, inspection, and downloads")
    if not isinstance(value["discovery"], dict) or value["discovery"].get("media_contract_version") != "2.1":
        raise InputError("media discovery must describe contract 2.1")
    manifest = value["manifest"]
    if not isinstance(manifest, dict) or manifest.get("source") != source or manifest.get("complete") is not True:
        raise InputError("media manifest receipt does not match the complete source")
    assets = [(descriptor, "measurement")]
    if "annotation" in descriptor:
        assets.append((descriptor["annotation"], "annotation"))
    if len({asset["asset_id"] for asset, _ in assets}) != len(assets):
        raise InputError("measurement and annotation asset identities must differ")
    for name in ("inspection", "downloads"):
        rows = value[name]
        if not isinstance(rows, list) or len(rows) != len(assets) or any(not isinstance(row, dict) for row in rows):
            raise InputError("media receipts must identify exactly the staged VV measurement and annotation")
        for asset, role in assets:
            matches = [row for row in rows if row.get("asset_id") == asset["asset_id"]]
            if len(matches) != 1:
                raise InputError("media receipt asset identity mismatch")
            row = matches[0]
            if row.get("semantic_role") != role:
                raise InputError("media receipt semantic role mismatch")
            if role == "measurement" and row.get("polarization") != "VV":
                raise InputError("measurement receipt must identify VV")
            path = staged_file(staging, asset["file"], asset["sha256"], xml=role == "annotation")
            if row.get("sha256") != asset["sha256"] or row.get("byte_size") != path.stat().st_size:
                raise InputError("media receipt checksum or size mismatch")
            if name == "downloads" and row.get("http_role") != "manifest":
                raise InputError("HTTP downloads must have role manifest")


def draw_grayscale_circle(draw, x, y, radius=20):
    """Keep the VV overview in eight-bit grayscale, with a hollow contrast rim."""
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        outline=0,
        width=5,
    )
    inner = radius - 1
    draw.ellipse(
        (x - inner, y - inner, x + inner, y + inner),
        outline=255,
        width=3,
    )


def render(payload, staging: Path, output: Path, prefix="out"):
    if not isinstance(payload, dict) or set(payload) not in (
        {"result_pages", "bands"}, {"artifact", "bands", "media_receipts"}
    ):
        raise InputError("input must contain result_pages and bands, or artifact, bands, and media_receipts")
    result = parse_artifact(payload["artifact"]) if "artifact" in payload else parse_pages(payload["result_pages"], sensor="sentinel-1")
    descriptors = payload["bands"]
    if not isinstance(descriptors, list) or len(descriptors) != 1:
        raise InputError("report requires exactly one VV measurement")
    descriptor = descriptors[0]
    required = {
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
    if (
        not isinstance(descriptor, dict)
        or not required <= set(descriptor)
        or set(descriptor) - required - {"annotation"}
    ):
        raise InputError("invalid VV source descriptor")
    if (
        descriptor["band"] != "VV"
        or descriptor["media_role"] != "source"
        or descriptor["media_type"] != "image/tiff"
        or not re.fullmatch(
            r"2\.[1-9][0-9]*", str(descriptor["media_contract_version"])
        )
        or (descriptor["collection"], descriptor["record_id"])
        != (result["source"]["collection"], result["source"]["record_id"])
    ):
        raise InputError("VV receipt differs from the detector source")
    if "artifact" in payload:
        validate_media_receipts(payload["media_receipts"], descriptor, result["source"], staging)
    path = staged_file(staging, descriptor["file"], descriptor["sha256"])
    if not output.resolve().is_relative_to(staging):
        raise InputError("output must be beneath staging")
    for part in [output, *output.parents]:
        if part == staging:
            break
        if part.is_symlink():
            raise InputError("output paths may not contain symlinks")
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):
        raise InputError("output must be empty")
    with ExitStack() as stack:
        stack.enter_context(
            rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                GDAL_SKIP="VRT WMS WCS HTTP",
                GDAL_PAM_ENABLED="NO",
                GDAL_GEOREF_SOURCES="INTERNAL",
            )
        )
        src = stack.enter_context(rasterio.open(path))
        if (
            src.driver != "GTiff"
            or src.count != 1
            or src.dtypes != ("uint16",)
            or src.width * src.height > MAX_SOURCE_PIXELS
            or src.files != [str(path)]
        ):
            raise InputError(
                "VV measurement is unsupported or exceeds the source limit"
            )
        method, crs, locator = geolocation(src, descriptor, staging, stack)
        edge = max(src.width, src.height)
        shape = (
            max(1, round(src.height * min(1, 2048 / edge))),
            max(1, round(src.width * min(1, 2048 / edge))),
        )
        sample = src.read(
            1, out_shape=shape, masked=True, resampling=Resampling.nearest
        )
        valid = ~np.ma.getmaskarray(sample) & (sample.filled(0) != 0)
        if not valid.any():
            raise InputError("VV measurement has no valid display pixels")
        low, high = np.percentile(display_values(sample.filled(0))[valid], (2, 98))
        if high <= low:
            # A constant valid scene remains useful for an honest zero-result report.
            high = low + 1
        candidates, warnings = candidate_pixels(
            result, src, crs, locator, method, valid
        )
        memory_path = output / ".vv-display.tmp"
        pixels = np.memmap(
            memory_path, mode="w+", dtype="uint8", shape=(src.height, src.width)
        )
        try:
            for row in range(0, src.height, 256):
                count = min(256, src.height - row)
                pixels[row : row + count] = gray(
                    src.read(1, window=Window(0, row, src.width, count), masked=True),
                    low,
                    high,
                )
            image = Image.fromarray(pixels)
            draw = ImageDraw.Draw(image)
            patches = []
            for item in candidates:
                if item["status"] != "renderable":
                    continue
                col, row = item["source_column"], item["source_row"]
                box = (
                    max(0, col - CLEAR_CENTER_RADIUS),
                    max(0, row - CLEAR_CENTER_RADIUS),
                    min(src.width, col + CLEAR_CENTER_RADIUS + 1),
                    min(src.height, row + CLEAR_CENTER_RADIUS + 1),
                )
                patches.append((box[:2], image.crop(box)))
            for item in candidates:
                if item["status"] == "renderable":
                    draw_grayscale_circle(
                        draw, item["source_column"], item["source_row"], 20
                    )
            for position, patch in patches:
                image.paste(patch, position)
            overview_hash = save_png(image, output / "overview.png")
            image.close()
        finally:
            del pixels
            memory_path.unlink(missing_ok=True)
        artifacts = [
            {
                "kind": "overview",
                "file": prefix + "/overview.png",
                "sha256": overview_hash,
                "width": src.width,
                "height": src.height,
            }
        ]
        selected = [
            item
            for item in candidates[:MAX_VISUALIZED_CANDIDATES]
            if item["status"] == "renderable"
        ]
        for offset in range(0, len(selected), 20):
            sheet = Image.new("RGB", (1280, 1136), color=(24, 24, 24))
            draw = ImageDraw.Draw(sheet)
            subset = selected[offset : offset + 20]
            for index, item in enumerate(subset):
                col, row = item["source_column"], item["source_row"]
                # Clip and pad explicitly: Rasterio's boundless read creates a
                # VRT, which is deliberately disabled for staged source inputs.
                start_col, start_row = col - 64, row - 64
                left, top = max(0, start_col), max(0, start_row)
                right, bottom = min(src.width, col + 64), min(src.height, row + 64)
                raw = np.ma.masked_all((128, 128), dtype="uint16")
                if right > left and bottom > top:
                    raw[
                        top - start_row : bottom - start_row,
                        left - start_col : right - start_col,
                    ] = src.read(
                        1,
                        window=Window(left, top, right - left, bottom - top),
                        masked=True,
                    )
                chip = (
                    Image.fromarray(gray(raw, low, high))
                    .convert("RGB")
                    .resize((256, 256), Image.Resampling.NEAREST)
                )
                draw_hollow_circle(ImageDraw.Draw(chip), 128, 128, 20)
                x, y = (index % 5) * 256, (index // 5) * 284
                sheet.paste(chip, (x, y))
                draw.text(
                    (x + 5, y + 263),
                    f"{item['sequence']}: {item['id']}",
                    font=ImageFont.load_default(),
                )
            name = f"candidate-sheet-{offset // 20 + 1:03d}.png"
            artifacts.append(
                {
                    "kind": "candidate_sheet",
                    "file": prefix + "/" + name,
                    "sha256": save_png(sheet, output / name),
                    "candidates": [d["id"] for d in subset],
                }
            )
        source_width, source_height = src.width, src.height
    truncated = result["total"] > MAX_VISUALIZED_CANDIDATES
    if truncated:
        warnings.append(
            "Candidate sheets include only the first 200 results in service order; the findings table is complete."
        )
    manifest = {
        "schema_version": "vessel-detection-visual-report/v1",
        "sensor": "sentinel-1",
        "renderer": IMPLEMENTATION,
        "renderer_runtime": {
            "numpy": np.__version__,
            "pillow": pillow_version,
            "rasterio": rasterio.__version__,
        },
        "run_id": result["run_id"],
        "source": result["source"],
        "detector_provenance": result["provenance"],
        "completed_at": result["completed_at"],
        "result_page_sha256": result["page_hashes"],
        "bands": [{k: v for k, v in descriptor.items() if k != "annotation"}],
        "annotation_source": (
            {k: v for k, v in descriptor["annotation"].items() if k != "file"}
            if "annotation" in descriptor
            else None
        ),
        "display": {
            "profile": "sentinel-1-vv-intensity",
            "normalization": "20_log10_dn_p02_p98_on_bounded_sampling_grid",
            "stretch": [{"band": "VV", "low": float(low), "high": float(high)}],
            "overview_grid": "native_vv",
            "overview_encoding": "lossless_8bit_grayscale_png",
            "georeferencing_method": method,
            "source_width": source_width,
            "source_height": source_height,
            "source_crs": crs.to_string(),
            "marker": {
                "shape": "hollow_circle",
                "radius_source_pixels": 20,
                "line_width_source_pixels": 5,
                "overview_style": "white_with_black_contrast_rim",
                "clear_center_radius_source_pixels": 10,
            },
            "viewer": {
                "pan": True,
                "fit": True,
                "one_to_one": True,
                "unbounded_overzoom": True,
                "findings_table": "all_service_results",
            },
        },
        "counts": {
            "detector_total": result["total"],
            "table_candidates": len(candidates),
            "rendered_markers": sum(d["status"] == "renderable" for d in candidates),
            "visualized_candidates": len(selected),
            "skipped_candidates": sum(d["status"] != "renderable" for d in candidates),
        },
        "candidate_visualization": [
            {
                "sequence": d["sequence"],
                "id": d["id"],
                "status": d["status"],
                "source_pixel": [d["source_column"], d["source_row"]]
                if d["status"] != "outside_raster"
                else None,
            }
            for d in candidates[:MAX_VISUALIZED_CANDIDATES]
        ],
        "artifacts": artifacts,
        "warnings": warnings,
        "truncated": truncated,
        "limitations": [
            *result["limitations"],
            "The logarithmic VV intensity stretch is a presentation of raw measurement DN, not calibrated backscatter or detector preprocessing.",
            "Overlays visualize unchanged detector output and do not independently validate vessel presence, identity, intent, or accuracy.",
        ],
    }
    if "artifact" in payload:
        manifest["artifact"] = result["artifact"]
        manifest["quality_measures"] = result["quality_measures"]
        manifest["media_receipts"] = payload["media_receipts"]
    markdown = markdown_report(manifest)
    for name, content, kind in [
        ("report.md", markdown, "markdown_report"),
        ("report.html", html_report(markdown, manifest, candidates), "html_report"),
    ]:
        with (output / name).open("xb") as stream:
            stream.write(content.encode())
        artifacts.append(
            {
                "kind": kind,
                "file": prefix + "/" + name,
                "sha256": sha256_file(output / name),
            }
        )
    encoded = (
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    )
    with (output / "manifest.json").open("xb") as stream:
        stream.write(encoded)
    return {
        "ok": True,
        "status": "complete",
        "data": {
            "manifest": manifest,
            "manifest_file": prefix + "/manifest.json",
            "manifest_sha256": sha256_bytes(encoded),
        },
        "warnings": warnings,
        "truncated": truncated,
        "provenance": {"implementation": IMPLEMENTATION},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["render"])
    parser.add_argument("--staging-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        staging = Path(args.staging_dir).resolve(strict=True)
        relative = Path(args.output_dir)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise InputError("output must be beneath staging")
        raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise InputError("input exceeds byte limit")
        response = render(
            json.loads(raw), staging, staging / relative, relative.as_posix()
        )
        print(json.dumps(response, sort_keys=True, allow_nan=False))
    except (InputError, OSError, ValueError, KeyError, TypeError) as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": "error",
                    "data": None,
                    "warnings": [],
                    "truncated": False,
                    "error": {"code": "invalid_input", "message": str(exc)},
                    "provenance": {"implementation": IMPLEMENTATION},
                }
            )
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
