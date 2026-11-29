# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native grayscale S1 and RGB/RGBA S2 reports remain viewable through tiles."""

import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from PIL import Image

from geonemo.packs.maritime.client.ship import DETECTION
from geonemo.packs.maritime.gkb.ship_tiles import ShipTiles
from geonemo.packs.maritime.vessel_detection.visual_report import VesselVisualReportError


def fixture(tmp_path, *, sensor="sentinel-1", channels=1):
    rows, columns = np.indices((257, 513))
    gray = ((rows + columns) % 256).astype("uint8")
    pixels = (
        gray
        if channels == 1
        else np.stack([gray, 255 - gray, gray // 2, np.full_like(gray, 137)][:channels], axis=2)
    )
    overview = tmp_path / "overview.png"
    Image.fromarray(pixels).save(overview)
    content_hash = "a" * 64
    candidate = {"id": "candidate-1", "confidence": 0.8}
    artifact = SimpleNamespace(
        artifact_id="gkb_tiles",
        content_hash=content_hash,
        metadata={
            "extensions": {DETECTION: {"sensor": sensor, "total": 1, "detections": [candidate]}}
        },
    )
    data = {
        "artifact": {"artifact_id": artifact.artifact_id, "content_hash": content_hash},
        "total": 1,
        "display": {"source_width": 513, "source_height": 257},
        "detections": [{**candidate, "source_pixel": [512, 256]}],
    }
    (tmp_path / "report.html").write_text(
        '<script id="report-data" type="application/json">' + json.dumps(data) + "</script>"
    )
    report = SimpleNamespace(
        renderer_revision="b" * 64,
        manifest={"artifact": {"content_hash": content_hash}},
        resources=[
            SimpleNamespace(
                name="overview.png", sha256=hashlib.sha256(overview.read_bytes()).hexdigest()
            )
        ],
    )
    return artifact, report, pixels


@pytest.mark.parametrize(
    "sensor,channels", [("sentinel-1", 1), ("sentinel-2", 3), ("sentinel-2", 4)]
)
def test_native_report_tiles_preserve_pixels_and_recover_without_overview(
    tmp_path, sensor, channels
):
    artifact, report, pixels = fixture(tmp_path, sensor=sensor, channels=channels)
    tiles = ShipTiles(513 * 257)
    source = tiles.prepare(tmp_path, artifact, report)
    assert source.width == 513 and source.height == 257
    assert source.candidate_pixels == {"candidate-1": (512.0, 256.0)}
    stored = tiles.directory(tmp_path, report) / "image.tif"
    with rasterio.open(stored) as image:
        # Grayscale storage stays one channel even for the full native scene.
        assert image.count == channels and image.profile["tiled"]
    (tmp_path / "overview.png").unlink()
    (tmp_path / "report.html").unlink()
    restarted = ShipTiles(513 * 257)
    assert restarted.load(tmp_path, report) == source
    for x, y, expected in [(0, 0, pixels[:256, :256]), (2, 1, pixels[256:, 512:])]:
        content, digest = restarted.read(
            tmp_path, report, source, source.revision, source.max_level, x, y
        )
        assert hashlib.sha256(content).hexdigest() == digest
        with Image.open(io.BytesIO(content)) as image:
            assert image.mode == {1: "L", 3: "RGB", 4: "RGBA"}[channels]
            np.testing.assert_array_equal(np.asarray(image), expected)
    # Coarse zoom remains bounded and decodable for each supported sensor format.
    content, _ = restarted.read(tmp_path, report, source, source.revision, 0, 0, 0)
    with Image.open(io.BytesIO(content)) as image:
        assert image.width <= 256 and image.height <= 256
    stored.write_bytes(stored.read_bytes()[:-1] + b"x")
    assert restarted.load(tmp_path, report) is None


def test_grayscale_overview_requires_canonical_sentinel_1_sensor(tmp_path):
    artifact, report, _ = fixture(tmp_path, sensor="sentinel-2")
    with pytest.raises(VesselVisualReportError, match="verified image tiles") as caught:
        ShipTiles(513 * 257).prepare(tmp_path, artifact, report)
    assert caught.value.code == "TILE_PREPARATION_FAILED"


def test_sentinel_1_grayscale_tiles_still_validate_exact_canonical_candidates(tmp_path):
    artifact, report, _ = fixture(tmp_path)
    artifact.metadata["extensions"][DETECTION]["detections"][0]["confidence"] = 0.2
    with pytest.raises(VesselVisualReportError) as caught:
        ShipTiles(513 * 257).prepare(tmp_path, artifact, report)
    assert caught.value.code == "TILE_PREPARATION_FAILED"
