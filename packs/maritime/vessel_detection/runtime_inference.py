# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real GPU detector adapters; all identities and controls are compile-time constants."""

from __future__ import annotations

import importlib
import json
import math
import sys
import threading
import types
from functools import lru_cache
from pathlib import Path

from geonemo.packs.maritime.client.vessel_detection import VesselSensor

from .runtime_contract import RuntimeContractError, VesselWorkerInput
from .runtime_postprocess import deduplicate_cross_tile, wgs84_points
from .runtime_preprocessing import prepare_s2_inputs, select_s1_assets

S1_SOURCE = Path("/opt/geonemo-vessel/models/xview3")
S1_CONFIG = Path("/opt/geonemo-vessel/models/s1/model-config.json")
S1_WEIGHTS = Path("/opt/geonemo-vessel/models/s1/model.safetensors")
S2_CHECKPOINT = Path(
    "/project_data/projects/sentinel2_vessels/data_20250213_02_all_bands/best.ckpt"
)
S1_TILE_SIZE = 2048
S1_TILE_STEP = 1536
S2_RAW_SCORE_FLOOR = 0.05
_S2_RUNTIME_LOCK = threading.Lock()


def _cuda():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeContractError("worker image lacks PyTorch") from exc
    if not torch.cuda.is_available():
        raise RuntimeContractError("vessel detector requires an allocated CUDA GPU")
    return torch


def _load_s1_model(*, device="cuda"):
    if device == "cuda":
        torch = _cuda()
    elif device == "cpu":
        import torch
    else:
        raise RuntimeContractError("unreviewed S1 model device")
    try:
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeContractError("S1 worker image lacks CircleNet dependencies") from exc
    if not all(path.is_file() for path in (S1_CONFIG, S1_WEIGHTS)):
        raise RuntimeContractError("S1 worker image lacks its baked model bundle")
    from .runtime_s1_bundle import verify_bundle

    verify_bundle(S1_CONFIG.parent)
    config = json.loads(S1_CONFIG.read_text(encoding="utf-8"))
    if config.get("channels") != ["vh", "vv"]:
        raise RuntimeContractError("S1 model bundle channel contract changed")
    try:
        if config["model"]["config"]["encoder"]["pretrained"] is not False:
            raise RuntimeContractError("S1 model could download pretrained weights")
    except (KeyError, TypeError) as exc:
        raise RuntimeContractError("S1 model bundle is malformed") from exc
    for name, path in {
        "xview3": S1_SOURCE / "xview3",
        "xview3.centernet": S1_SOURCE / "xview3" / "centernet",
    }.items():
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    sys.modules["xview3"].ignore_value = lambda: 255
    sys.path.insert(0, str(S1_SOURCE))
    try:
        bboxer = importlib.import_module("xview3.centernet.bboxer")
        sys.modules["xview3.centernet"].MultilabelCircleNetCoder = bboxer.MultilabelCircleNetCoder
        model = instantiate(OmegaConf.create(config["model"]), _recursive_=False)
        incompatible = model.load_state_dict(load_file(str(S1_WEIGHTS), device="cpu"), strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeContractError("S1 checkpoint keys changed")
        inference = importlib.import_module("xview3.centernet.models.inference")
    finally:
        sys.path.remove(str(S1_SOURCE))
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch, model.eval().to(device), inference


def _infer_s1(request: VesselWorkerInput, assets: dict[str, Path], scratch: Path):
    """Run CircleNet on calibrated VH/VV rasters created by the baked preprocessor."""
    # The calibration executable is baked into the image and has no network path.
    import rasterio

    from .runtime_s1_calibration import calibrate_grd

    selected = select_s1_assets(request, assets)
    vh_path, vv_path = calibrate_grd(selected, scratch / "calibrated")
    with rasterio.open(vh_path) as vh, rasterio.open(vv_path) as vv:
        from .runtime_s1_tiling import normalized_image, tiled_inference

        image = normalized_image(vh, vv, scratch / "s1-network-input.f32")
        torch, model, inference = _load_s1_model()
        coder = inference.get_box_coder_from_model(model)
        output = tiled_inference(
            torch,
            inference,
            model,
            image,
            box_coder=coder,
            tile_size=S1_TILE_SIZE,
            tile_step=S1_TILE_STEP,
            fp16=True,
            accumulate_on_gpu=False,
            batch_size=1,
            channels_last=False,
        )
        constants = importlib.import_module("xview3.centernet.constants")
        decoded = coder.decode(
            objectness_map=output[constants.CENTERNET_OUTPUT_OBJECTNESS_MAP],
            is_vessel_map=output[constants.CENTERNET_OUTPUT_VESSEL_MAP],
            is_fishing_map=output[constants.CENTERNET_OUTPUT_FISHING_MAP],
            length_map=output[constants.CENTERNET_OUTPUT_SIZE],
            offset_map=output.get(constants.CENTERNET_OUTPUT_OFFSET),
            max_objects=min(50_000, math.ceil(image.shape[0] * image.shape[1] / 4)),
            apply_activation=True,
        )
        keep = decoded.scores[0] >= 0.05
        centers = decoded.centers[0][keep].detach().float().cpu().numpy()
        proposals = [
            {
                "pixel_x": float(center[0]),
                "pixel_y": float(center[1]),
                "score": float(decoded.scores[0][keep][index]),
                "vessel_probability": float(decoded.is_vessel[0][keep][index]),
                "fishing_probability": float(decoded.is_fishing[0][keep][index]),
                "estimated_length_m": None,
                "tile_id": "merged",
            }
            for index, center in enumerate(centers)
        ]
        coordinates = wgs84_points(proposals, vh)
    del torch
    return proposals, coordinates


def _infer_s2(
    request: VesselWorkerInput, assets: dict[str, Path], scratch: Path, *, check_cancel=None
):
    # One allocated GPU, one request at a time. This also serializes lazy model
    # initialization if the worker is embedded in a process with caller threads.
    with _S2_RUNTIME_LOCK:
        return _infer_s2_serial(request, assets, scratch, check_cancel=check_cancel)


def _infer_s2_serial(
    request: VesselWorkerInput, assets: dict[str, Path], scratch: Path, *, check_cancel=None
):
    import rasterio

    from .runtime_preprocessing import select_s2_assets
    from .runtime_s2_gpu import UnsupportedGpuGrid

    model = _initialized_s2_model()
    cancellation = {"check_cancel": check_cancel} if check_cancel is not None else {}
    try:
        proposals = model.predict_native(request, assets, **cancellation)
        reference_path = select_s2_assets(request, assets)["B02"]
    except UnsupportedGpuGrid:
        inputs, _metadata = prepare_s2_inputs(request, assets, scratch / "aligned", **cancellation)
        proposals = model.predict(inputs, **cancellation)
        reference_path = inputs["B02"]
    proposals = deduplicate_cross_tile(proposals)
    with rasterio.open(reference_path) as reference:
        coordinates = wgs84_points(proposals, reference)
    return proposals, coordinates


@lru_cache(maxsize=1)
def _initialized_s2_model():
    from .runtime_s2_model import InitializedS2Model

    return InitializedS2Model()


def infer(request: VesselWorkerInput, assets: dict[str, Path], scratch: Path, *, check_cancel=None):
    if request.sensor is VesselSensor.SENTINEL_1:
        return _infer_s1(request, assets, scratch)
    return _infer_s2(request, assets, scratch, check_cancel=check_cancel)
