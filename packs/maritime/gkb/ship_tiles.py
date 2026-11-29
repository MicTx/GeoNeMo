# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded image tiles derived only from a verified saved-finding report."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from html.parser import HTMLParser
from pathlib import Path

import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from geonemo.packs.maritime.client.ship import DETECTION, GkbShipTileSource
from geonemo.packs.maritime.vessel_detection.visual_report import (
    VesselVisualReportError,
    VesselVisualReportNotFoundError,
    _sha256_file,
)


class _ReportData(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.active = False
        self.parts: list[str] = []
        self.count = 0

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "report-data":
            self.active = True
            self.count += 1

    def handle_endtag(self, tag):
        if tag == "script":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.parts.append(data)


def report_pixels(cache, artifact, width, height):
    parser = _ReportData()
    parser.feed((cache / "report.html").read_text(encoding="utf-8"))
    data = json.loads("".join(parser.parts))
    detection = artifact.metadata["extensions"][DETECTION]
    if (
        parser.count != 1
        or data.get("artifact", {}).get("content_hash") != artifact.content_hash
        or data.get("artifact", {}).get("artifact_id") != artifact.artifact_id
        or data.get("total") != detection["total"]
        or data.get("display", {}).get("source_width") != width
        or data.get("display", {}).get("source_height") != height
        or len(data.get("detections", [])) != detection["total"]
    ):
        raise ValueError("saved report identity or dimensions mismatch")
    pixels = {}
    for row, canonical in zip(data["detections"], detection["detections"], strict=True):
        if any(row.get(key) != value for key, value in canonical.items()):
            raise ValueError("saved report candidate mismatch")
        point = row.get("source_pixel")
        if point is not None and (
            not isinstance(point, list)
            or len(point) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point)
            or not (0 <= point[0] < width and 0 <= point[1] < height)
        ):
            raise ValueError("saved report source pixel is invalid")
        pixels[canonical["id"]] = point
    return pixels


class ShipTiles:
    def __init__(self, max_pixels: int):
        self.max_pixels = max_pixels
        # Only cache verification of immutable files while their full stat stamp agrees.
        self.verified: dict[Path, tuple] = {}

    @staticmethod
    def revision(report):
        overview = next(item for item in report.resources if item.name == "overview.png")
        return hashlib.sha256(
            f"ship-tiles/v1:{report.renderer_revision}:{overview.sha256}:"
            f"{report.manifest['artifact']['content_hash']}".encode()
        ).hexdigest()

    def directory(self, cache, report):
        return cache / ".tiles" / self.revision(report)

    def load(self, cache, report):
        root = self.directory(cache, report)
        try:
            paths = (root.parent, root, root / "source.json", root / "image.tif")
            if any(path.is_symlink() for path in paths):
                return None
            stamps = tuple(
                (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                for s in (path.stat() for path in paths)
            )
            if self.verified.get(root, (None,))[0] == stamps:
                return self.verified[root][1]
            data = json.loads((root / "source.json").read_text())
            source = GkbShipTileSource.model_validate(data["source"])
            if (
                source.revision != self.revision(report)
                or _sha256_file(root / "image.tif") != data["sha256"]
            ):
                return None
            if (
                tuple(
                    (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                    for s in (path.stat() for path in paths)
                )
                != stamps
            ):
                return None
            if len(self.verified) >= 64:
                self.verified.clear()
            self.verified[root] = (stamps, source)
            return source
        except (OSError, ValueError, KeyError):
            return None

    def prepare(self, cache, artifact, report):
        existing = self.load(cache, report)
        if existing is not None:
            return existing
        root = self.directory(cache, report)
        if root.is_symlink() or root.parent.is_symlink():
            raise VesselVisualReportError("CACHE_INVALID", "derived tile cache is invalid")
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        # The caller holds the report's process-shared lock throughout this upgrade.
        temporary = root / "image.tmp.tif"
        try:
            with (
                rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024),
                rasterio.open(cache / "overview.png") as image,
            ):
                sensor = artifact.metadata["extensions"][DETECTION]["sensor"]
                allowed_channels = {1, 3, 4} if sensor == "sentinel-1" else {3, 4}
                if (
                    image.width * image.height > self.max_pixels
                    or image.count not in allowed_channels
                    or set(image.dtypes) != {"uint8"}
                ):
                    raise ValueError("rendered image exceeds supported bounds")
                pixels = report_pixels(cache, artifact, image.width, image.height)
                source = GkbShipTileSource(
                    artifact_id=artifact.artifact_id,
                    content_hash=artifact.content_hash,
                    renderer_revision=report.renderer_revision,
                    width=image.width,
                    height=image.height,
                    max_level=max(0, math.ceil(math.log2(max(image.width, image.height) / 256))),
                    revision=self.revision(report),
                    tile_endpoint="",  # Filled with a public API URI by the owning service.
                    candidate_pixels=pixels,
                )
                with rasterio.open(
                    temporary,
                    "w",
                    driver="GTiff",
                    width=image.width,
                    height=image.height,
                    count=image.count,
                    dtype="uint8",
                    tiled=True,
                    blockxsize=256,
                    blockysize=256,
                    compress="deflate",
                    predictor=2,
                    photometric="MINISBLACK" if image.count == 1 else "RGB",
                ) as output:
                    # Sequential PNG strips avoid repeated decompression and full-scene arrays.
                    for row in range(0, image.height, 256):
                        window = Window(0, row, image.width, min(256, image.height - row))
                        output.write(image.read(window=window), window=window)
                    output.build_overviews(
                        [2**level for level in range(1, source.max_level + 1)],
                        Resampling.nearest,
                    )
            checksum = _sha256_file(temporary)
            os.replace(temporary, root / "image.tif")
            metadata = root / "source.tmp.json"
            metadata.write_text(json.dumps({"source": source.model_dump(), "sha256": checksum}))
            os.replace(metadata, root / "source.json")
            return source
        except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
            raise VesselVisualReportError(
                "TILE_PREPARATION_FAILED",
                "verified image tiles could not be prepared",
                retryable=True,
            ) from exc
        finally:
            temporary.unlink(missing_ok=True)

    def read(self, cache, report, source, revision, z, x, y):
        if revision != source.revision or not (0 <= z <= source.max_level) or x < 0 or y < 0:
            raise VesselVisualReportNotFoundError("image tile was not found")
        scale = 2 ** (source.max_level - z)
        width, height = math.ceil(source.width / scale), math.ceil(source.height / scale)
        if x * 256 >= width or y * 256 >= height:
            raise VesselVisualReportNotFoundError("image tile was not found")
        left, top = x * 256 * scale, y * 256 * scale
        w, h = min(256 * scale, source.width - left), min(256 * scale, source.height - top)
        with (
            rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024),
            rasterio.open(self.directory(cache, report) / "image.tif") as image,
        ):
            data = image.read(
                window=Window(left, top, w, h),
                out_shape=(image.count, math.ceil(h / scale), math.ceil(w / scale)),
                resampling=Resampling.nearest,
            )
        buffer = io.BytesIO()
        pixels = data[0] if data.shape[0] == 1 else data.transpose(1, 2, 0)
        Image.fromarray(pixels).save(buffer, format="PNG")
        content = buffer.getvalue()
        return content, hashlib.sha256(content).hexdigest()
