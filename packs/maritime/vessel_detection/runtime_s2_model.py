# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Initialize the fixed S2 model once; keep only immutable model setup between calls."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from .runtime_contract import RuntimeContractError
from .runtime_profiles import S2_BANDS
from .runtime_s2_init import configured_torch


class InitializedS2Model:
    """Serial FP32 inference with the pinned graph, task, crops and seam merger."""

    def __init__(self, *, gpu_preparation: bool = True) -> None:
        self.torch = configured_torch()
        if not self.torch.cuda.is_available():
            raise RuntimeContractError("initialized S2 detector requires an allocated CUDA GPU")
        sys.path.insert(0, "/opt/rslearn_projects")
        from rslearn.arg_parser import RslearnArgumentParser
        from rslearn.lightning_cli import RslearnLightningCLI
        from rslearn.train.data_module import RslearnDataModule
        from rslearn.train.lightning_module import RslearnLightningModule
        from rslearn.train.model_context import ModelContext, RasterImage
        from rslearn.train.prediction_writer import PendingCropOutput

        from .runtime_s2_allenai import _configs, _verify_checkpoint
        from .runtime_s2_data import PreparedBandDataset

        self._context_class = ModelContext
        self._raster_class = RasterImage
        self._pending_class = PendingCropOutput
        self._dataset_class = PreparedBandDataset
        payload = _verify_checkpoint(self.torch)
        with tempfile.TemporaryDirectory(prefix="s2-model-initialization-") as temporary:
            root = Path(temporary)
            model_config, _ = _configs(root, {band: root / f"{band}.tif" for band in S2_BANDS})
            cli = RslearnLightningCLI(
                model_class=RslearnLightningModule,
                datamodule_class=RslearnDataModule,
                args=[
                    "--config",
                    str(model_config),
                    "--data.init_args.path",
                    str(root),
                    "--trainer.accelerator",
                    "gpu",
                    "--trainer.devices",
                    "1",
                    "--trainer.logger",
                    "false",
                ],
                run=False,
                subclass_mode_model=True,
                subclass_mode_data=True,
                save_config_kwargs={"overwrite": True},
                parser_class=RslearnArgumentParser,
            )
        self.task = cli.datamodule.task
        if cli.model.task is not self.task:
            raise RuntimeContractError("initialized S2 task link changed")
        self.split_config = cli.datamodule.split_configs["predict"]
        cli.model.load_state_dict(payload["state_dict"], strict=True)
        del payload
        self.model = cli.model.eval().to("cuda")
        self.gpu_transforms = None
        if gpu_preparation:
            from .runtime_s2_gpu import GpuS2Transforms

            self.gpu_transforms = GpuS2Transforms(self.split_config)
        # Exercise the real batch graph before readiness. No source data or
        # predictions from this synthetic warmup are retained between calls.
        from rasterio.crs import CRS
        from rslearn.train.model_context import SampleMetadata
        from rslearn.utils.geometry import Projection

        projection = Projection(CRS.from_epsg(32639), 10, -10)
        metadata = SampleMetadata(
            window_group="detector_predict",
            window_name="warmup",
            window_bounds=(0, 0, 512, 512),
            crop_bounds=(0, 0, 512, 512),
            crop_idx=0,
            num_crops_in_window=1,
            time_range=None,
            projection=projection,
            dataset_source=None,
        )
        with self.torch.inference_mode():
            self.model(
                self._context_class(
                    inputs=[
                        {
                            "detect": {},
                            "image": self._raster_class(
                                self.torch.zeros(
                                    (9, 1, 512, 512), device="cuda", dtype=self.torch.float32
                                )
                            ),
                        }
                        for _ in range(8)
                    ],
                    metadatas=[metadata] * 8,
                )
            )
        self.torch.cuda.synchronize()

    def predict(self, inputs: dict[str, Path], *, check_cancel=None) -> list[dict]:
        import rasterio

        dataset = self._dataset_class(inputs, task=self.task, split_config=self.split_config)
        with rasterio.open(inputs["B02"]) as reference:
            origin = (
                int(reference.transform.c / reference.transform.a),
                int(reference.transform.f / reference.transform.e),
            )
        return self._predict_dataset(dataset, origin, check_cancel=check_cancel)

    def predict_native(
        self, request, assets: dict[str, Path], *, timings=None, check_cancel=None
    ) -> list[dict]:
        from .runtime_s2_gpu import GpuNativeBandDataset

        if self.gpu_transforms is None:
            raise RuntimeContractError("S2 GPU preparation was not initialized")
        dataset = GpuNativeBandDataset(
            request,
            assets,
            task=self.task,
            split_config=self.split_config,
            transforms=self.gpu_transforms,
            check_cancel=check_cancel,
        )
        if timings is not None:
            timings.update(dataset.timings)
        return self._predict_dataset(dataset, dataset.origin, check_cancel=check_cancel)

    def _predict_dataset(self, dataset, origin, *, check_cancel=None) -> list[dict]:
        from .runtime_seam import merge_crop_predictions

        pending = []
        try:
            with self.torch.inference_mode():
                for start in range(0, len(dataset), 8):
                    if check_cancel is not None:
                        check_cancel()
                    samples = [
                        dataset[index] for index in range(start, min(start + 8, len(dataset)))
                    ]
                    metadatas = [sample[2] for sample in samples]
                    batch_inputs = []
                    for sample, _, _ in samples:
                        batch_inputs.append(
                            {
                                **sample,
                                "image": self._raster_class(
                                    sample["image"].image.to("cuda"), sample["image"].timestamps
                                ),
                            }
                        )
                    output = self.model(
                        self._context_class(inputs=batch_inputs, metadatas=metadatas)
                    )
                    for prediction, metadata in zip(output.outputs, metadatas, strict=True):
                        features = self.task.process_output(prediction, metadata)["detect"]
                        pending.append(self._pending_class(metadata.crop_bounds, features))
            merged = merge_crop_predictions(pending, seam_tolerance_px=3.0, iou_threshold=0.5)
            return [
                {
                    "pixel_x": float(int(feature.geometry.shp.centroid.x) - origin[0]),
                    "pixel_y": float(int(feature.geometry.shp.centroid.y) - origin[1]),
                    "score": float(feature.properties["score"]),
                    "tile_id": "merged",
                }
                for feature in merged
            ]
        finally:
            dataset.close()
