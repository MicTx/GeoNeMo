#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare GPU preparation to the existing GDAL/CPU path on offline edge fixtures."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def main():
    sys.path.insert(0, "/opt/rslearn_projects")
    import numpy as np
    import rasterio
    import yaml
    from affine import Affine
    from rslearn.arg_parser import RslearnArgumentParser
    from rslearn.train.data_module import RslearnDataModule

    from geonemo.packs.maritime.vessel_detection.runtime_contract import VesselWorkerInput
    from geonemo.packs.maritime.vessel_detection.runtime_preprocessing import prepare_s2_inputs
    from geonemo.packs.maritime.vessel_detection.runtime_profiles import (
        S2_BANDS,
        S2_NATIVE_RESOLUTION,
    )
    from geonemo.packs.maritime.vessel_detection.runtime_s2_allenai import _configs
    from geonemo.packs.maritime.vessel_detection.runtime_s2_data import PreparedBandDataset
    from geonemo.packs.maritime.vessel_detection.runtime_s2_gpu import (
        GpuNativeBandDataset,
        GpuS2Transforms,
        UnsupportedGpuGrid,
    )

    reports = []
    cases = [
        (590, 577, 10020, 20410, "L2A", 512, "GTiff", False, 0),
        (220, 301, -10030, -20410, "L1C", 399, "GTiff", True, 65535),
        (512, 512, 40000, 20000, "L1C", 400, "JP2OpenJPEG", False, 0),
        (590, 577, 10020, 20410, "L2A", 512, "GTiff", True, 0),
    ]
    with tempfile.TemporaryDirectory(prefix="s2-gpu-pixel-parity-") as temporary:
        gpu_transforms = None
        for case, (width, height, left, top, level, baseline, driver, shift, nodata) in enumerate(
            cases
        ):
            root = Path(temporary) / str(case)
            root.mkdir()
            paths, assets = {}, []
            rng = np.random.default_rng(880 + case)
            for band in S2_BANDS:
                resolution = S2_NATIVE_RESOLUTION[band]
                ratio = int(resolution / 10)
                rows, cols = (height + ratio - 1) // ratio, (width + ratio - 1) // ratio
                values = rng.integers(0, 65536, (rows, cols), dtype="uint16")
                values[::17, ::19] = nodata
                path = root / (band + (".jp2" if driver == "JP2OpenJPEG" else ".tif"))
                transform = Affine(
                    resolution,
                    0,
                    left + (10 if shift and ratio == 2 else 0),
                    0,
                    -resolution,
                    top - (20 if shift and ratio == 2 else 0),
                )
                with rasterio.open(
                    path,
                    "w",
                    driver=driver,
                    width=cols,
                    height=rows,
                    count=1,
                    dtype="uint16",
                    crs="EPSG:32639",
                    nodata=nodata,
                    transform=transform,
                    REVERSIBLE="YES",
                    QUALITY=100,
                ) as output:
                    output.write(values, 1)
                paths[band] = path
                assets.append(
                    {
                        "id": band,
                        "relative_path": path.name,
                        "semantic_role": "measurement",
                        "media_type": "image/tiff",
                        "byte_size": path.stat().st_size,
                        "sha256": "0" * 64,
                        "spectral_band": band,
                        "resolution_m": resolution,
                    }
                )
            for name, role, band in [
                (f"MTD_MSI{level}.xml", "metadata", None),
                ("GRANULE/G1/MTD_TL.xml", "metadata", None),
                ("SCL.tif", "classification", "SCL"),
            ]:
                assets.append(
                    {
                        "id": name,
                        "relative_path": name,
                        "semantic_role": role,
                        "spectral_band": band,
                        "media_type": "application/xml",
                        "byte_size": 0,
                        "sha256": "0" * 64,
                    }
                )
            request = VesselWorkerInput.model_validate(
                {
                    "run_id": "offline",
                    "profile": "s2-allenai-nine-band-v1",
                    "sensor": "sentinel-2",
                    "processing_level": level,
                    "processing_baseline": baseline,
                    "assets": assets,
                    "source": {
                        "collection": "offline",
                        "record_id": "offline",
                        "canonical_product_name": "test.SAFE",
                        "product_type": "S2MSI2A",
                        "inventory_sha256": "0" * 64,
                        "tree_sha256": "0" * 64,
                    },
                }
            )
            inputs, _ = prepare_s2_inputs(request, paths, root / "aligned")
            model_path, _ = _configs(root, inputs)
            config = yaml.safe_load(model_path.read_text())
            parser = RslearnArgumentParser()
            parser.add_argument("--data", type=RslearnDataModule)
            data = parser.instantiate_classes(parser.parse_object({"data": config["data"]})).data
            split = data.split_configs["predict"]
            if gpu_transforms is None:
                gpu_transforms = GpuS2Transforms(split)
            expected = PreparedBandDataset(inputs, task=data.task, split_config=split)
            actual = GpuNativeBandDataset(
                request, paths, task=data.task, split_config=split, transforms=gpu_transforms
            )
            try:
                assert len(expected) == len(actual)
                for index in range(len(expected)):
                    old, old_targets, old_meta = expected[index]
                    new, new_targets, new_meta = actual[index]
                    assert old_meta == new_meta and old_targets == new_targets
                    assert old["detect"] == new["detect"]
                    assert gpu_transforms.torch.equal(
                        old["image"].image, new["image"].image.cpu()
                    ), (case, index)
                reports.append({"case": case, "crops": len(actual), "all_pixels_equal": True})
            finally:
                expected.close()
                actual.close()
            # Fractional reference origins require the GDAL compatibility path.
            if case == 0:
                with rasterio.open(paths["B02"], "r+") as source:
                    source.transform = source.transform * Affine.translation(0.25, 0)
                try:
                    GpuNativeBandDataset(
                        request,
                        paths,
                        task=data.task,
                        split_config=split,
                        transforms=gpu_transforms,
                    )
                except UnsupportedGpuGrid:
                    pass
                else:
                    raise AssertionError("fractional grid did not select compatibility path")
    print(json.dumps({"fixtures": reports, "fractional_grid_fallback_verified": True}))


if __name__ == "__main__":
    main()
