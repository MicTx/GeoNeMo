#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated GPU preprocessing parity and repeated-call stage benchmark."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference-result", type=Path, required=True)
    parser.add_argument("--reference-bands", type=Path)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    from geonemo.packs.maritime.vessel_detection import runtime_inference
    from geonemo.packs.maritime.vessel_detection.runtime_contract import (
        VesselWorkerInput,
        verified_assets,
    )
    from geonemo.packs.maritime.vessel_detection.runtime_profiles import S2, S2_BANDS
    from geonemo.packs.maritime.vessel_detection.runtime_result import build_result
    from geonemo.packs.maritime.vessel_detection.runtime_s2_data import PreparedBandDataset
    from geonemo.packs.maritime.vessel_detection.runtime_s2_gpu import GpuNativeBandDataset

    model = runtime_inference._initialized_s2_model()
    initialization = time.perf_counter() - started
    request = VesselWorkerInput.model_validate_json(args.request.read_bytes())
    reference = json.loads(args.reference_result.read_text())
    if args.reference_bands:
        assets = verified_assets(request, args.input_root)
        actual = GpuNativeBandDataset(
            request,
            assets,
            task=model.task,
            split_config=model.split_config,
            transforms=model.gpu_transforms,
        )
        expected = PreparedBandDataset(
            {band: args.reference_bands / f"{band}.tif" for band in S2_BANDS},
            task=model.task,
            split_config=model.split_config,
        )
        try:
            assert len(actual) == len(expected)
            for index in range(len(actual)):
                new, new_targets, new_meta = actual[index]
                old, old_targets, old_meta = expected[index]
                assert new_meta == old_meta and new_targets == old_targets
                assert new["detect"] == old["detect"]
                assert model.torch.equal(new["image"].image.cpu(), old["image"].image), index
            print(
                json.dumps({"all_crop_pixels_equal": True, "crop_count": len(actual)}), flush=True
            )
        finally:
            actual.close()
            expected.close()
    calls = []
    original_predict = model.predict_native
    tensor_address = next(model.model.parameters()).data_ptr()
    for index in range(2):
        fresh_request = request.model_copy(
            update={
                "run_id": str(uuid.uuid5(uuid.UUID(request.run_id), f"gpu-reuse-{index}")),
            }
        )
        stages = {}
        begin = time.perf_counter()
        assets = verified_assets(fresh_request, args.input_root)
        stages["input_verification"] = time.perf_counter() - begin
        prediction_begin = time.perf_counter()

        def measured_predict(current, paths, timings=stages):
            return original_predict(current, paths, timings=timings)

        model.predict_native = measured_predict
        proposals, coordinates = runtime_inference.infer(fresh_request, assets, args.output_root)
        prediction_end = time.perf_counter()
        stages["gpu_crop_gather_inference_and_merge"] = (
            prediction_end - prediction_begin - stages["native_decode_and_gpu_transforms"]
        )
        result = build_result(fresh_request, S2, proposals, coordinates)
        actual = result.model_dump(mode="json")
        assert actual["source"] == reference["source"]
        assert actual["detections"] == reference["detections"], "GPU candidate parity changed"
        assert model is runtime_inference._initialized_s2_model()
        assert tensor_address == next(model.model.parameters()).data_ptr()
        assert result.run_id == fresh_request.run_id
        (args.output_root / f"result-{index}.json").write_text(result.model_dump_json(indent=2))
        report = {
            "call_seconds": time.perf_counter() - begin,
            "stages": stages,
            "candidate_count": result.total,
            "exact_candidate_equality": True,
            "run_id": fresh_request.run_id,
            "worker_inference_route": True,
        }
        calls.append(report)
        print(json.dumps(report), flush=True)
    report = {"initialization_seconds": initialization, "calls": calls}
    (args.output_root / "timing.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
