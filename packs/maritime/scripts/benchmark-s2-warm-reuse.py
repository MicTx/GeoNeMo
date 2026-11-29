#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify fresh scene requests against one initialized model in an isolated worker."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference-result", type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    import rasterio

    from geonemo.packs.maritime.vessel_detection import runtime_s2_allenai
    from geonemo.packs.maritime.vessel_detection.runtime_contract import (
        VesselWorkerInput,
        verified_assets,
    )
    from geonemo.packs.maritime.vessel_detection.runtime_postprocess import (
        deduplicate_cross_tile,
        wgs84_points,
    )
    from geonemo.packs.maritime.vessel_detection.runtime_preprocessing import prepare_s2_inputs
    from geonemo.packs.maritime.vessel_detection.runtime_profiles import S2
    from geonemo.packs.maritime.vessel_detection.runtime_result import build_result
    from geonemo.packs.maritime.vessel_detection.runtime_s2_model import InitializedS2Model

    checkpoint_calls = 0
    original = runtime_s2_allenai._verify_checkpoint

    def verify_once(torch):  # noqa: ANN001
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        return original(torch)

    runtime_s2_allenai._verify_checkpoint = verify_once
    model = InitializedS2Model(gpu_preparation=False)
    initialization_seconds = time.perf_counter() - started
    tensor_address = next(model.model.parameters()).data_ptr()
    source_request = VesselWorkerInput.model_validate_json(args.request.read_bytes())
    reference = json.loads(args.reference_result.read_text())
    calls = []
    for index in range(2):
        request = source_request.model_copy(
            update={
                "run_id": str(uuid.uuid5(uuid.UUID(source_request.run_id), f"warm-reuse-{index}")),
            }
        )
        root = args.output_root / f"call-{index + 1}"
        root.mkdir()
        call_started = time.perf_counter()
        assets = verified_assets(request, args.input_root)
        inputs, _ = prepare_s2_inputs(request, assets, root / "aligned")
        prepared_at = time.perf_counter()
        proposals = deduplicate_cross_tile(model.predict(inputs))
        with rasterio.open(inputs["B02"]) as raster:
            coordinates = wgs84_points(proposals, raster)
        result = build_result(request, S2, proposals, coordinates)
        actual = result.model_dump(mode="json")
        assert actual["source"] == reference["source"]
        assert actual["detections"] == reference["detections"]
        assert result.run_id == request.run_id
        assert checkpoint_calls == 1
        assert next(model.model.parameters()).data_ptr() == tensor_address
        (root / "result.json").write_text(result.model_dump_json(indent=2) + "\n")
        calls.append(
            {
                "run_id": result.run_id,
                "seconds": time.perf_counter() - call_started,
                "verification_and_preparation_seconds": prepared_at - call_started,
                "prediction_and_result_seconds": time.perf_counter() - prepared_at,
                "candidate_count": result.total,
                "exact_candidate_equality": True,
                "model_tensor_storage_unchanged": True,
            }
        )
        print(json.dumps(calls[-1]), flush=True)
    report = {
        "initialization_seconds": initialization_seconds,
        "checkpoint_verification_count": checkpoint_calls,
        "fresh_requests": calls,
    }
    (args.output_root / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
