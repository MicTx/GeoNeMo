# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline, bounded GPU comparison with the pinned detector's original adapter.

This is a host-local release check, not an inference API or an accuracy benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
from pathlib import Path

from .runtime_contract import VesselWorkerInput, verified_assets
from .runtime_inference import S1_TILE_SIZE, S1_TILE_STEP, _load_s1_model
from .runtime_preprocessing import select_s1_assets
from .runtime_s1_bundle import verify_bundle
from .runtime_s1_calibration import calibrate_grd
from .runtime_s1_tiling import normalized_image, tiled_inference


def reference_regions(height: int, width: int) -> list[tuple[int, int, int, int]]:
    """Bounded native regions covered by both the padding and overlap lattices.

    Upstream does not extend the final tile to cover a remainder. Its merger
    divides those uncovered pixels by zero. Keep strict finite parity checks by
    selecting spans divisible by tile_size with (span - tile_size) divisible by
    tile_step; exercise overlaps in both directions and the native scene edges.
    """
    tile = S1_TILE_SIZE
    span = tile + math.lcm(tile, S1_TILE_STEP)
    if min(height, width) < span:
        raise ValueError("reference scene cannot support fully covered overlap regions")
    return [
        (0, 0, tile, span),
        (min(S1_TILE_STEP, height - span), min(S1_TILE_STEP, width - tile), span, tile),
        (height - tile, width - span, tile, span),
    ]


def compare(stage: dict, scratch: Path) -> dict:
    import numpy as np
    import rasterio

    manifest = stage["manifest"]
    request = VesselWorkerInput.model_validate(
        {
            "run_id": "s1-reference-acceptance",
            "profile": "s1-circlenet-b5-fold0-v2",
            "sensor": "sentinel-1",
            "processing_level": "GRD",
            "source": {
                **{
                    key: manifest[key]
                    for key in (
                        "collection",
                        "record_id",
                        "product_type",
                        "inventory_sha256",
                        "tree_sha256",
                    )
                },
                "canonical_product_name": manifest["canonical_safe_name"],
            },
            "assets": [
                {
                    **{
                        key: item[key]
                        for key in (
                            "id",
                            "media_type",
                            "byte_size",
                            "sha256",
                            "polarization",
                            "spectral_band",
                            "resolution_m",
                        )
                    },
                    "relative_path": item["safe_relative_path"],
                    "semantic_role": item["role"],
                }
                for item in manifest["files"]
            ],
        }
    )
    assets = verified_assets(request, Path(stage["media_root"]) / manifest["canonical_safe_name"])
    scratch.mkdir(parents=True, exist_ok=False)
    vh_path, vv_path = calibrate_grd(select_s1_assets(request, assets), scratch / "calibrated")
    torch, model, inference = _load_s1_model()
    coder = inference.get_box_coder_from_model(model)
    torch.cuda.reset_peak_memory_stats()
    from xview3.centernet import constants

    with rasterio.open(vh_path) as vh, rasterio.open(vv_path) as vv:
        image = normalized_image(vh, vv, scratch / "network-input.f32")
        regions = reference_regions(vh.height, vh.width)
        results = []
        options = dict(
            box_coder=coder,
            tile_size=S1_TILE_SIZE,
            tile_step=S1_TILE_STEP,
            fp16=True,
            accumulate_on_gpu=False,
            batch_size=1,
            channels_last=False,
        )

        def decode(output, roi_height, roi_width):
            return coder.decode(
                objectness_map=output[constants.CENTERNET_OUTPUT_OBJECTNESS_MAP],
                is_vessel_map=output[constants.CENTERNET_OUTPUT_VESSEL_MAP],
                is_fishing_map=output[constants.CENTERNET_OUTPUT_FISHING_MAP],
                length_map=output[constants.CENTERNET_OUTPUT_SIZE],
                offset_map=output.get(constants.CENTERNET_OUTPUT_OFFSET),
                max_objects=min(50_000, math.ceil(roi_height * roi_width / 4)),
                apply_activation=True,
            )

        for row, column, roi_height, roi_width in regions:
            roi = np.array(image[row : row + roi_height, column : column + roi_width], copy=True)
            with torch.no_grad():
                expected = inference.multilabel_centernet_tiled_inference.__wrapped__(
                    model, roi, **options
                )
                actual = tiled_inference(torch, inference, model, roi, **options)
            if set(expected) != set(actual):
                raise ValueError("reference output map keys changed")
            map_errors = {}
            for key in expected:
                if not torch.isfinite(expected[key]).all() or not torch.isfinite(actual[key]).all():
                    raise ValueError(f"fully covered reference output is non-finite: {key}")
                if not torch.allclose(
                    expected[key], actual[key], atol=1e-5, rtol=1e-4, equal_nan=False
                ):
                    raise ValueError(f"reference output map mismatch: {key}")
                map_errors[key] = float((expected[key] - actual[key]).abs().max().item())
            original = decode(expected, roi_height, roi_width)
            adapted = decode(actual, roi_height, roi_width)
            expected_keep, actual_keep = original.scores[0] >= 0.05, adapted.scores[0] >= 0.05
            if int(expected_keep.sum()) != int(actual_keep.sum()):
                raise ValueError("reference retained candidate count changed")
            if not torch.allclose(
                original.centers[0][expected_keep], adapted.centers[0][actual_keep], atol=1, rtol=0
            ):
                raise ValueError(
                    "reference candidate pixel location differs by more than one pixel"
                )
            if not torch.allclose(
                original.scores[0][expected_keep], adapted.scores[0][actual_keep], atol=1e-4, rtol=0
            ):
                raise ValueError("reference candidate scores differ")
            results.append(
                {
                    "origin_row_column": [row, column],
                    "shape": list(roi.shape),
                    "normalized_input_sha256": hashlib.sha256(roi.tobytes()).hexdigest(),
                    "map_max_absolute_errors": map_errors,
                    "retained_candidates": int(expected_keep.sum()),
                }
            )
    bundle = verify_bundle(Path("/opt/geonemo-vessel/models/s1"))
    return {
        "status": "passed",
        "source": request.source.model_dump(mode="json"),
        "rois": results,
        "source_revision": bundle["source_revision"],
        "checkpoint": bundle["source_checkpoint"],
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "limitation": (
            "Adapter parity on identical corrected tensors does not establish "
            "preprocessing training-domain parity or vessel accuracy."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.stage.read_text()), args.scratch)
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
