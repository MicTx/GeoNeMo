#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline all-pixel parity with the pinned rslearn materialization/crop pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def main() -> None:
    sys.path.insert(0, "/opt/rslearn_projects")
    import numpy as np
    import rasterio
    import yaml
    from affine import Affine
    from rslearn.arg_parser import RslearnArgumentParser
    from rslearn.dataset import Dataset, Window
    from rslearn.train.data_module import RslearnDataModule
    from upath import UPath

    from geonemo.packs.maritime.vessel_detection.runtime_profiles import S2_BANDS
    from geonemo.packs.maritime.vessel_detection.runtime_s2_allenai import _configs
    from geonemo.packs.maritime.vessel_detection.runtime_s2_data import PreparedBandDataset
    from geonemo.packs.maritime.vessel_detection.runtime_s2_grid import padded_scene_bounds
    from geonemo.packs.maritime.vessel_detection.runtime_s2_init import configured_torch
    from geonemo.packs.maritime.vessel_detection.vendor.allenai_s2 import predict_pipeline as p

    torch = configured_torch()
    reports = []
    fixtures = [
        (590, 577, Affine(10, 0, 10020, 0, -10, 20410)),
        (220, 301, Affine(10, 0, -10030, 0, -10, -20410)),
        (512, 512, Affine(10, 0, 40000, 0, -10, 20000)),
    ]
    with tempfile.TemporaryDirectory(prefix="s2-prepared-parity-") as temporary:
        for case, (width, height, transform) in enumerate(fixtures):
            root = Path(temporary) / str(case)
            root.mkdir()
            inputs = {}
            rng = np.random.default_rng(88 + case)
            for band in S2_BANDS:
                path = root / f"{band}.tif"
                values = rng.integers(0, 10001, (height, width), dtype="uint16")
                values[::17, ::19] = 0
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    width=width,
                    height=height,
                    count=1,
                    dtype="uint16",
                    crs="EPSG:32639",
                    transform=transform,
                    nodata=0,
                    tiled=True,
                    blockxsize=64,
                    blockysize=64,
                ) as output:
                    output.write(values, 1)
                inputs[band] = path
            model_path, dataset_path = _configs(root, inputs)
            p.IMAGE_FILES_DATASET_CONFIG = str(dataset_path)
            dataset_root = UPath(root / "dataset")
            scenes = p.setup_dataset_with_image_files(
                dataset_root,
                [[p.ImageFile(bands=[band], fname=str(inputs[band])) for band in S2_BANDS]],
            )
            dataset = Dataset(dataset_root)
            scene = scenes[0]
            window = Window(
                storage=dataset.storage,
                group="detector_predict",
                name="0",
                projection=scene.projection,
                bounds=padded_scene_bounds(scene.bounds),
                time_range=scene.time_range,
            )
            window.save()
            args = p.ApplyWindowsArgs(group="detector_predict", workers=0)
            p.materialize_dataset(
                dataset_root,
                p.MaterializePipelineArgs(
                    disabled_layers=[],
                    prepare_args=p.PrepareArgs(apply_windows_args=args),
                    ingest_args=p.IngestArgs(apply_windows_args=args),
                    materialize_args=p.MaterializeArgs(apply_windows_args=args),
                ),
            )
            config = yaml.safe_load(model_path.read_text())
            config["data"]["class_path"] = "rslearn.train.data_module.RslearnDataModule"
            config["data"]["init_args"].pop("prepared_bands", None)
            config["data"]["init_args"]["path"] = str(dataset_root)
            parser = RslearnArgumentParser()
            parser.add_argument("--data", type=RslearnDataModule)
            data = parser.instantiate_classes(parser.parse_object({"data": config["data"]})).data
            data.setup("predict")
            reference = data.datasets["predict"]
            prepared = PreparedBandDataset(
                inputs,
                task=data.task,
                split_config=data.split_configs["predict"],
                storage=dataset.storage,
            )
            try:
                assert len(reference) == len(prepared)
                for index in range(len(reference)):
                    old_inputs, old_targets, old_metadata = reference[index]
                    new_inputs, new_targets, new_metadata = prepared[index]
                    assert old_metadata == new_metadata
                    assert old_targets == new_targets
                    assert old_inputs["detect"] == new_inputs["detect"]
                    assert torch.equal(old_inputs["image"].image, new_inputs["image"].image)
                reports.append({"case": case, "size": [width, height], "crops": len(reference)})
            finally:
                prepared.close()
    print(json.dumps({"all_pixels_and_metadata_equal": True, "cases": reports}))


if __name__ == "__main__":
    main()
