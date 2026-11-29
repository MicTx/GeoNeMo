# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-path entrypoint shared by the independently pinned worker images."""

from __future__ import annotations

import json
import os
import resource
import tempfile
import time
from pathlib import Path

from .runtime_contract import (
    WORKER_INPUT,
    WORKER_OUTPUT,
    RuntimeContractError,
    VesselWorkerInput,
    verified_assets,
)
from .runtime_inference import infer
from .runtime_profiles import PROFILES
from .runtime_result import build_result

# The vessel workers' label in GPU admissions (decision P134).
GPU_TOOL = "vessel_detection"

MAX_REQUEST_BYTES = 1024 * 1024


def _request_path() -> Path:
    """Use Platform's fixed step config when present; never accept a CLI path."""
    platform_config = os.environ.get("NEMO_JOB_STEP_CONFIG_FILE_PATH")
    if platform_config:
        return Path(platform_config)
    storage = os.environ.get("NEMO_JOB_PERSISTENT_JOB_STORAGE_PATH")
    return Path(storage) / "input/request.json" if storage else WORKER_INPUT


def _paths() -> tuple[Path, Path]:
    persistent = os.environ.get("NEMO_JOB_PERSISTENT_JOB_STORAGE_PATH")
    input_root = Path(persistent) / "input/product" if persistent else Path("/input")
    output = Path(persistent) / "output/result.json" if persistent else WORKER_OUTPUT
    return input_root, output


def run(
    *, expected_profile: str, input_root: Path | None = None, output: Path | None = None
) -> None:
    platform_input, platform_output = _paths()
    input_root = input_root or platform_input
    output = output or platform_output
    path = _request_path()
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_REQUEST_BYTES:
        raise RuntimeContractError("worker request is unavailable or too large")
    request = VesselWorkerInput.model_validate_json(path.read_bytes())
    if request.profile != expected_profile:
        raise RuntimeContractError("worker image does not match requested profile")
    assets = verified_assets(request, input_root)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="geonemo-vessel-") as temporary:
        proposals, coordinates = infer(request, assets, Path(temporary))
        scratch_bytes = sum(
            path.stat().st_size for path in Path(temporary).rglob("*") if path.is_file()
        )
    result = build_result(request, PROFILES[expected_profile], proposals, coordinates)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp")
    pending.write_text(
        json.dumps(result.model_dump(mode="json"), sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, output)
    # Private job artifact for release evidence; the v1 result envelope is unchanged.
    import torch

    metrics = {
        "schema_version": "vessel-worker-runtime-metrics/v1",
        "run_id": request.run_id,
        "profile": expected_profile,
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scratch_bytes_before_cleanup": scratch_bytes,
        "cuda_device_count": torch.cuda.device_count(),
    }
    metrics_path = output.with_name("runtime-metrics.json")
    metrics_pending = metrics_path.with_suffix(".tmp")
    metrics_pending.write_text(json.dumps(metrics, sort_keys=True) + "\n")
    os.replace(metrics_pending, metrics_path)


def main() -> None:
    expected = os.environ.get("GEONEMO_VESSEL_COMPILED_PROFILE", "")
    if expected not in PROFILES:
        raise RuntimeContractError("worker image has no compiled sensor profile")
    from geonemo.tools.gpu_control import worker_admission

    request = VesselWorkerInput.model_validate_json(_request_path().read_bytes())
    with worker_admission(
        request_id=request.run_id, run_id=request.run_id, model=expected, tool=GPU_TOOL
    ):
        run(expected_profile=expected)


if __name__ == "__main__":
    main()
