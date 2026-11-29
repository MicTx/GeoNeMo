# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read already aligned S2 bands directly, without a second raster dataset copy."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from affine import Affine
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window as RasterWindow
from rslearn.dataset import Dataset, Window
from rslearn.train.all_crops_dataset import get_window_crop_options
from rslearn.train.data_module import RslearnDataModule
from rslearn.train.model_context import RasterImage, SampleMetadata
from rslearn.train.transforms import Sequential
from rslearn.utils.geometry import Projection

from .runtime_contract import RuntimeContractError
from .runtime_profiles import S2_BANDS
from .runtime_s2_grid import padded_scene_bounds, projection_pixel_bounds


class PreparedBandDataset(torch.utils.data.Dataset):
    """Keep upstream crop order, task and transforms; bound pixel memory to a crop."""

    def __init__(self, bands, *, task, split_config, storage=None, name=None):  # noqa: ANN001
        if set(bands) != set(S2_BANDS):
            raise RuntimeContractError("prepared S2 input band contract changed")
        self.bands = {band: Path(bands[band]) for band in S2_BANDS}
        self.task = task
        self.name = name
        self.transforms = Sequential(*split_config.transforms)
        crop_size = split_config.get_crop_size()
        if crop_size != (512, 512) or split_config.get_overlap_pixels() != 51:
            raise RuntimeContractError("prepared S2 crop contract changed")
        self.crop_size = crop_size
        with rasterio.open(self.bands["B02"]) as reference:
            self.projection = Projection(
                reference.crs, reference.transform.a, reference.transform.e
            )
            self.bounds = padded_scene_bounds(projection_pixel_bounds(reference))
        self.window = (
            Window(
                storage=storage,
                group="detector_predict",
                name="0",
                projection=self.projection,
                bounds=self.bounds,
                time_range=None,
            )
            if storage is not None
            else None
        )
        self.crops = get_window_crop_options(crop_size, (51, 51), self.bounds)
        self._readers: list[Any] = []
        self._opened = ExitStack()

    def _open(self) -> None:
        if self._readers:
            return
        transform = Affine(
            self.projection.x_resolution,
            0,
            self.bounds[0] * self.projection.x_resolution,
            0,
            self.projection.y_resolution,
            self.bounds[1] * self.projection.y_resolution,
        )
        try:
            for band in S2_BANDS:
                source = self._opened.enter_context(rasterio.open(self.bands[band]))
                self._readers.append(
                    self._opened.enter_context(
                        WarpedVRT(
                            source,
                            crs=self.projection.crs,
                            transform=transform,
                            width=max(self.bounds[2] - self.bounds[0], self.crop_size[0]),
                            height=max(self.bounds[3] - self.bounds[1], self.crop_size[1]),
                            resampling=Resampling.nearest,
                            nodata=0,
                        )
                    )
                )
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, index: int):
        self._open()
        bounds = self.crops[index]
        window = RasterWindow(
            bounds[0] - self.bounds[0],
            bounds[1] - self.bounds[1],
            self.crop_size[0],
            self.crop_size[1],
        )
        image = np.empty((len(S2_BANDS), 1, 512, 512), dtype="float32")
        for channel, reader in enumerate(self._readers):
            reader.read(1, window=window, out=image[channel, 0])
        metadata = SampleMetadata(
            window_group="detector_predict",
            window_name="0",
            window_bounds=self.bounds,
            crop_bounds=bounds,
            crop_idx=index,
            num_crops_in_window=len(self.crops),
            time_range=None,
            projection=self.projection,
            dataset_source=self.name,
        )
        raster = RasterImage(torch.from_numpy(image))
        inputs, targets = self.task.process_inputs(
            {"image": raster}, metadata=metadata, load_targets=False
        )
        inputs["image"] = raster
        inputs, targets = self.transforms(inputs, targets)
        return inputs, targets, metadata

    def get_dataset_examples(self):
        if self.window is None:
            raise RuntimeContractError("prepared dataset has no scratch window storage")
        return [self.window]

    def close(self) -> None:
        self._opened.close()
        self._readers.clear()


class PreparedS2DataModule(RslearnDataModule):
    def __init__(self, prepared_bands: dict[str, str], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.prepared_bands = prepared_bands

    def setup(self, stage: str, use_in_memory_dataset=None) -> None:  # noqa: ANN001
        if stage != "predict" or self.num_workers != 0:
            raise RuntimeContractError("prepared S2 loader accepts serial prediction only")
        self.datasets = {
            "predict": PreparedBandDataset(
                self.prepared_bands,
                task=self.task,
                split_config=self.split_configs["predict"],
                storage=Dataset(self.path).storage,
                name=self.name,
            )
        }

    def teardown(self, stage: str) -> None:
        for dataset in getattr(self, "datasets", {}).values():
            dataset.close()
