# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detector-only execution inside the digest-pinned AllenAI image."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from .runtime_contract import RuntimeContractError
from .runtime_profiles import S2, S2_BANDS

CHECKPOINT = Path(
    "/project_data/projects/sentinel2_vessels/data_20250213_02_all_bands/best.ckpt"
)
CHECKPOINT_SIZE = 1_150_160_105


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_checkpoint(torch):  # noqa: ANN001
    if CHECKPOINT.stat().st_size != CHECKPOINT_SIZE or _sha256(CHECKPOINT) != S2.checkpoint_sha256:
        raise RuntimeContractError("baked S2 checkpoint failed identity verification")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
        raise RuntimeContractError("baked S2 checkpoint has no tensor state_dict")
    return payload


def _force_restricted_checkpoint_load(torch) -> None:
    """Require the baked checkpoint's actual Lightning load to remain tensor-only."""
    original_load = torch.load

    def restricted_load(*args, **kwargs):  # noqa: ANN002, ANN003
        candidate = args[0] if args else kwargs.get("f")
        if str(candidate) == str(CHECKPOINT):
            kwargs["weights_only"] = True
        return original_load(*args, **kwargs)

    torch.load = restricted_load


def _enforce_pipeline_runtime_policy(pipeline, output_root: Path) -> None:  # noqa: ANN001
    """Pass fixed checkpoint and side-effect policy through the prediction CLI."""
    original_run_model_predict = pipeline.run_model_predict

    def restricted_run_model_predict(*args, **kwargs):  # noqa: ANN002, ANN003
        extra_args = list(kwargs.get("extra_args") or [])
        extra_args.extend(
            [
                "--weights_only",
                "true",
                "--ckpt_path",
                str(CHECKPOINT),
                "--trainer.default_root_dir",
                str(output_root),
                "--trainer.logger",
                "false",
            ]
        )
        kwargs["extra_args"] = extra_args
        return original_run_model_predict(*args, **kwargs)

    pipeline.run_model_predict = restricted_run_model_predict


def raster_relative_position(
    column: float, row: float, *, origin_column: int, origin_row: int
) -> tuple[float, float]:
    """Convert rslearn absolute projection pixels to source-raster pixel offsets."""
    values = (column, row, origin_column, origin_row)
    if not all(math.isfinite(float(value)) for value in values):
        raise RuntimeContractError("AllenAI detector returned a non-finite position")
    return float(column) - origin_column, float(row) - origin_row


def _configs(scratch: Path, inputs: dict[str, Path]) -> tuple[Path, Path]:
    import yaml

    source = Path(__file__).with_name("vendor") / "allenai_s2/config.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    try:
        model = config["model"]["init_args"]["model"]["init_args"]
        data = config["data"]["init_args"]
        if data["inputs"]["image"]["bands"] != list(S2_BANDS):
            raise RuntimeContractError("AllenAI image band contract changed")
        # One scene should not become a full-window float tensor before its first
        # crop. The pinned map dataset preserves crop order and reads on demand.
        data["use_map_all_crops_dataset"] = True
        data["num_workers"] = 0
        config["data"]["class_path"] = (
            "geonemo_services.tools.vessel_detection.runtime_s2_data.PreparedS2DataModule"
        )
        data["prepared_bands"] = {band: str(inputs[band]) for band in S2_BANDS}
        model["encoder"][0]["init_args"]["pretrained"] = False
        config["model"]["init_args"]["restore_config"] = None
        config["data"]["init_args"]["task"]["init_args"]["tasks"]["detect"]["init_args"][
            "score_threshold"
        ] = 0.05
        decoder = model["decoders"]["detect"][0]
        decoder["class_path"] = (
            "geonemo_services.tools.vessel_detection.runtime_s2_seam.Cap300FasterRCNN"
        )
        prediction_writer = config["trainer"]["callbacks"][1]
        prediction_writer["init_args"]["merger"] = {
            "class_path": (
                "geonemo_services.tools.vessel_detection.runtime_s2_seam.SeamOnlyMerger"
            ),
            "init_args": {"seam_tolerance_px": 3.0, "iou_threshold": 0.5},
        }
        config["management_dir"] = None
        config["trainer"]["callbacks"] = [prediction_writer]
    except (KeyError, TypeError) as exc:
        raise RuntimeContractError("AllenAI detector configuration changed") from exc
    model_path = scratch / "detector.yaml"
    model_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    dataset = {
        "layers": {
            "label": {"type": "vector"},
            "mask": {
                "type": "raster",
                "band_sets": [
                    {
                        "bands": ["mask"],
                        "dtype": "uint8",
                        "format": {
                            "class_path": "rslearn.utils.raster_format.SingleImageRasterFormat",
                            "init_args": {"format": "png"},
                        },
                    }
                ],
            },
            "output": {"type": "vector"},
            "sentinel2": {
                "type": "raster",
                "band_sets": [
                    {
                        "bands": list(S2_BANDS),
                        "dtype": "uint16",
                        "format": {
                            "class_path": "rslearn.utils.raster_format.GeotiffRasterFormat",
                            "init_args": {"geotiff_options": {"compress": "none"}},
                        },
                    }
                ],
                "data_source": {
                    "class_path": "rslearn.data_sources.local_files.LocalFiles",
                    "init_args": {
                        "raster_item_specs": [
                            {"fnames": [inputs[band].as_uri()], "bands": [[band]]}
                            for band in S2_BANDS
                        ],
                        "src_dir": "source_dir",
                    },
                },
            },
        },
        "tile_store": {
            "class_path": "rslearn.tile_stores.default.DefaultTileStore",
            "init_args": {"geotiff_options": {"compress": "none"}},
        },
    }
    dataset_path = scratch / "dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    return model_path, dataset_path


def _predict_s2_pipeline(pipeline, dataset_root, scene_data):  # noqa: ANN001
    from .runtime_s2_prepared import predict_prepared_bands

    return predict_prepared_bands(pipeline, dataset_root, scene_data)


def run_allenai_detector(inputs: dict[str, Path], scratch: Path):
    """Invoke the pinned upstream detector graph, retaining every raw proposal >= .05."""
    from .runtime_s2_init import configured_torch

    torch = configured_torch()
    if not torch.cuda.is_available():
        raise RuntimeContractError("S2 detector requires an allocated CUDA GPU")
    _verify_checkpoint(torch)
    _force_restricted_checkpoint_load(torch)
    scratch.mkdir(parents=True, exist_ok=False)
    model_config, dataset_config = _configs(scratch, inputs)
    sys.path.insert(0, "/opt/rslearn_projects")
    try:
        from upath import UPath

        from .vendor.allenai_s2 import predict_pipeline as pipeline
        from .vendor.allenai_s2.predict_pipeline import ImageFile

        _enforce_pipeline_runtime_policy(pipeline, scratch / "lightning")
        pipeline.NUM_DATA_LOADER_WORKERS = 0
        pipeline.DETECT_MODEL_CONFIG = str(model_config)
        pipeline.IMAGE_FILES_DATASET_CONFIG = str(dataset_config)
        dataset_root = UPath(scratch / "dataset")
        image_files = [ImageFile(bands=[band], fname=str(inputs[band])) for band in S2_BANDS]
        scene_data = pipeline.setup_dataset_with_image_files(dataset_root, [image_files])
        detections = _predict_s2_pipeline(pipeline, dataset_root, scene_data)
    finally:
        sys.path.remove("/opt/rslearn_projects")
    if len(scene_data) != 1:
        raise RuntimeContractError("S2 detector returned an unexpected scene count")
    origin_column, origin_row = scene_data[0].bounds[:2]
    result = []
    for item in detections:
        value = item.to_dict()
        score = float(value["score"])
        if math.isfinite(score) and score >= 0.05:
            pixel_x, pixel_y = raster_relative_position(
                item.col,
                item.row,
                origin_column=origin_column,
                origin_row=origin_row,
            )
            result.append(
                {
                    "pixel_x": pixel_x,
                    "pixel_y": pixel_y,
                    "score": score,
                    "tile_id": "merged",
                }
            )
    return result
