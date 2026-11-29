#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local, isolated S2 stage benchmark; never exposed as a tool API."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference-result", type=Path)
    parser.add_argument(
        "--variant",
        choices=("baseline", "cpu-budget", "crop-stream", "direct-bands", "parallel-bands", "warm"),
        default="baseline",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    stages: dict[str, float] = {}

    def measure(name, function, *values, **kwargs):  # noqa: ANN001, ANN002, ANN003
        before = time.perf_counter()
        result = function(*values, **kwargs)
        stages[name] = stages.get(name, 0.0) + time.perf_counter() - before
        print(json.dumps({"stage": name, "seconds": stages[name]}), flush=True)
        return result

    def wrap(module, name, label):  # noqa: ANN001
        original = getattr(module, name)

        def timed(*values, **kwargs):  # noqa: ANN002, ANN003
            return measure(label, original, *values, **kwargs)

        setattr(module, name, timed)

    torch = measure("torch_import", importlib.import_module, "torch")
    from geonemo.packs.maritime.vessel_detection import runtime_s2_init

    if args.variant == "baseline":
        # Keep the original host-wide thread defaults for a reproducible reference.
        runtime_s2_init.configured_torch = lambda: torch
    else:
        runtime_s2_init.configured_torch()
    from geonemo.packs.maritime.vessel_detection import runtime_s2_allenai as detector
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

    sys.path.insert(0, "/opt/rslearn_projects")
    pipeline = measure(
        "pipeline_import",
        importlib.import_module,
        "geonemo_services.tools.vessel_detection.vendor.allenai_s2.predict_pipeline",
    )
    import yaml

    original_configs = detector._configs

    def variant_configs(scratch, inputs):  # noqa: ANN001
        model_path, dataset_path = original_configs(scratch, inputs)
        config = yaml.safe_load(model_path.read_text())
        config["data"]["init_args"]["use_map_all_crops_dataset"] = args.variant not in {
            "baseline",
            "cpu-budget",
        }
        if args.variant in {"direct-bands", "parallel-bands", "warm"}:
            config["data"]["class_path"] = (
                "geonemo_services.tools.vessel_detection.runtime_s2_data.PreparedS2DataModule"
            )
            config["data"]["init_args"]["prepared_bands"] = {
                band: str(path) for band, path in inputs.items()
            }
        else:
            config["data"]["class_path"] = "rslearn.train.data_module.RslearnDataModule"
            config["data"]["init_args"].pop("prepared_bands", None)
        model_path.write_text(yaml.safe_dump(config, sort_keys=False))
        return model_path, dataset_path

    detector._configs = variant_configs
    pipeline.NUM_DATA_LOADER_WORKERS = 4 if args.variant in {"baseline", "cpu-budget"} else 0
    if args.variant in {"direct-bands", "parallel-bands", "warm"}:
        from geonemo.packs.maritime.vessel_detection.runtime_s2_prepared import (
            predict_prepared_bands,
        )

        pipeline.get_vessel_detections = lambda root, scenes: predict_prepared_bands(
            pipeline, root, scenes
        )
        stages["materialization"] = 0.0
    else:
        detector._predict_s2_pipeline = lambda p, root, scenes: p.get_vessel_detections(
            root, scenes
        )
    wrap(pipeline, "materialize_dataset", "materialization")
    wrap(pipeline, "run_model_predict", "model_setup_loading_prediction")
    wrap(detector, "_verify_checkpoint", "checkpoint_verification")
    initialized = None
    if args.variant == "warm":
        from geonemo.packs.maritime.vessel_detection.runtime_s2_model import InitializedS2Model

        initialized = measure("model_initialization", InitializedS2Model, gpu_preparation=False)
    initialization_seconds = time.perf_counter() - started if initialized else None
    call_started = time.perf_counter()
    request = VesselWorkerInput.model_validate_json(args.request.read_bytes())
    assets = measure("input_verification", verified_assets, request, args.input_root)
    inputs, _ = measure(
        "band_preparation",
        prepare_s2_inputs,
        request,
        assets,
        args.output_root / "aligned",
        band_workers=4 if args.variant in {"parallel-bands", "warm"} else 1,
    )
    if initialized:
        proposals = measure("initialized_model_prediction", initialized.predict, inputs)
    else:
        proposals = measure(
            "detector_total", detector.run_allenai_detector, inputs, args.output_root / "rslearn"
        )
    proposals = measure("point_deduplication", deduplicate_cross_tile, proposals)
    import rasterio

    with rasterio.open(inputs["B02"]) as reference:
        coordinates = measure("georeferencing", wgs84_points, proposals, reference)
    result = build_result(request, S2, proposals, coordinates)
    parity = None
    if args.reference_result:
        reference_result = json.loads(args.reference_result.read_text())
        actual_result = result.model_dump(mode="json")
        assert actual_result["source"] == reference_result["source"]
        for key in ("model", "model_revision", "checkpoint_sha256", "preprocessing_profile"):
            assert actual_result["provenance"][key] == reference_result["provenance"][key]
        assert actual_result["detections"] == reference_result["detections"]
        parity = "exact_full_candidate_equality"
    (args.output_root / "result.json").write_text(result.model_dump_json(indent=2) + "\n")
    report = {
        "variant": args.variant,
        "total_seconds": time.perf_counter() - started,
        "initialization_seconds": initialization_seconds,
        "call_seconds": time.perf_counter() - call_started if initialized else None,
        "stages": stages,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "candidate_count": result.total,
        "result_parity": parity,
        "source": result.source.model_dump(mode="json"),
        "provenance": result.provenance.model_dump(mode="json"),
    }
    (args.output_root / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
