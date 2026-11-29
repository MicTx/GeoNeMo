#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU/I/O benchmark; excludes GPU inference and service queueing.

Run from the repository with PYTHONPATH=src:client/src and its development Python.
The default baseline is bundled from the original revision. Use --baseline-dir
for a different extracted Services source archive; no Git history is required.
"""

from __future__ import annotations

import argparse
import ast
import json
import tempfile
import types
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from benchmark_baselines import read_baseline
from geonemo.packs.maritime.vessel_detection.runtime_contract import RuntimeAsset, VesselWorkerInput
from geonemo.packs.maritime.vessel_detection.runtime_postprocess import deduplicate_cross_tile
from geonemo.packs.maritime.vessel_detection.runtime_preprocessing import prepare_s2_inputs
from geonemo.packs.maritime.vessel_detection.runtime_profiles import S2_BANDS, S2_NATIVE_RESOLUTION
from geonemo.packs.maritime.vessel_detection.runtime_seam import merge_crop_predictions

PACKAGE = "geonemo_services.tools.vessel_detection"


def baseline_module(ref, filename, source_root=None):
    source = read_baseline(
        f"tools/vessel_detection/{filename}.py", ref, source_root=source_root,
    )
    tree = ast.parse(source)
    tree.body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("rslearn"))
    ]
    module = types.ModuleType(f"{PACKAGE}._benchmark_{filename}")
    module.__package__ = PACKAGE
    module.FasterRCNN = object
    module.CropPredictionMerger = object
    exec(compile(tree, filename, "exec"), module.__dict__)
    return module


def measured(fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    return result, perf_counter() - start


def raster_inputs(root, size):
    rng = np.random.default_rng(85)
    assets, paths = [], {}
    for band in S2_BANDS:
        resolution = S2_NATIVE_RESOLUTION[band]
        side = size // int(resolution / 10)
        path = root / f"{band}.jp2"
        values = rng.integers(0, 14000, (side, side), dtype="uint16")
        values[:8, :8] = 0
        with rasterio.open(
            path,
            "w",
            driver="JP2OpenJPEG",
            width=side,
            height=side,
            count=1,
            dtype="uint16",
            nodata=0,
            crs="EPSG:32639",
            transform=from_origin(300000, 2800000, resolution, resolution),
            REVERSIBLE="YES",
            QUALITY=100,
        ) as output:
            output.write(values, 1)
        paths[band] = path
        assets.append(
            RuntimeAsset(
                id=band,
                relative_path=path.name,
                semantic_role="measurement",
                media_type="image/jp2",
                byte_size=path.stat().st_size,
                sha256="0" * 64,
                spectral_band=band,
                resolution_m=resolution,
            )
        )
    for name, role, band in [
        ("MTD_MSIL2A.xml", "metadata", None),
        ("GRANULE/G1/MTD_TL.xml", "metadata", None),
        ("SCL.jp2", "classification", "SCL"),
    ]:
        assets.append(
            RuntimeAsset(
                id=name,
                relative_path=name,
                semantic_role=role,
                media_type="application/xml",
                byte_size=0,
                sha256="0" * 64,
                spectral_band=band,
            )
        )
    request = VesselWorkerInput.model_validate(
        {
            "run_id": "offline-benchmark",
            "profile": "s2-allenai-nine-band-v1",
            "sensor": "sentinel-2",
            "processing_level": "L2A",
            "processing_baseline": 512,
            "assets": assets,
            "source": {
                "collection": "offline",
                "record_id": "offline",
                "canonical_product_name": "benchmark.SAFE",
                "product_type": "S2MSI2A",
                "inventory_sha256": "0" * 64,
                "tree_sha256": "0" * 64,
            },
        }
    )
    return request, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default="2fe4aa5")
    parser.add_argument("--baseline-dir", type=Path, help="extracted Services source root")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--proposals", type=int, default=2000)
    args = parser.parse_args()
    old_seam = baseline_module(
        args.baseline_ref, "runtime_s2_seam", args.baseline_dir
    ).SeamOnlyMerger()
    old_points = baseline_module(
        args.baseline_ref, "runtime_postprocess", args.baseline_dir
    ).deduplicate_cross_tile
    old_prepare = baseline_module(
        args.baseline_ref, "runtime_preprocessing", args.baseline_dir
    ).prepare_s2_inputs
    rng = np.random.default_rng(85)
    outputs = [SimpleNamespace(output=[]) for _ in range(8)]
    proposals = []
    for i in range(args.proposals):
        x, y = rng.uniform(-10000, 10000, 2)
        score = float(rng.uniform(0.05, 1))
        outputs[i % 8].output.append(
            SimpleNamespace(
                geometry=SimpleNamespace(shp=box(x - 15, y - 15, x + 15, y + 15)),
                properties={"score": score, "id": i},
            )
        )
        proposals.append(
            {"pixel_x": float(x), "pixel_y": float(y), "score": score, "tile_id": "merged"}
        )
    old, before = measured(old_seam.merge, None, outputs, None)
    new, after = measured(merge_crop_predictions, outputs, seam_tolerance_px=3, iou_threshold=0.5)
    assert [id(item) for item in old] == [id(item) for item in new]
    result = {
        "baseline_ref": args.baseline_ref,
        "proposals": args.proposals,
        "seam": {"before_s": before, "after_s": after, "speedup": before / after},
    }
    old, before = measured(old_points, proposals)
    new, after = measured(deduplicate_cross_tile, proposals)
    assert old == new
    result["points"] = {"before_s": before, "after_s": after, "speedup": before / after}
    with tempfile.TemporaryDirectory(prefix="eo-benchmark-") as temporary:
        root = Path(temporary)
        request, paths = raster_inputs(root, args.size)
        (old, _), before = measured(old_prepare, request, paths, root / "before")
        (new, _), after = measured(prepare_s2_inputs, request, paths, root / "after")
        changed = {}
        for band in S2_BANDS:
            with rasterio.open(old[band]) as a, rasterio.open(new[band]) as b:
                changed[band] = int(np.count_nonzero(a.read(1) != b.read(1)))
        result["preprocessing"] = {
            "side_px": args.size,
            "before_s": before,
            "after_s": after,
            "speedup": before / after,
            "changed_pixels": changed,
            "before_bytes": sum(path.stat().st_size for path in old.values()),
            "after_bytes": sum(path.stat().st_size for path in new.values()),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
