# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU native-band decoding, nearest crop gathering and exact normalization."""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path

from .runtime_contract import RuntimeContractError, VesselWorkerInput
from .runtime_preprocessing import s2_add_offset, validated_s2_grids
from .runtime_profiles import S2_BANDS
from .runtime_s2_grid import padded_scene_bounds, projection_pixel_bounds
from .runtime_s2_init import configured_torch


class UnsupportedGpuGrid(RuntimeContractError):
    """A valid source needs the existing GDAL compatibility path."""


def jpeg2000_codestream(path: Path) -> bytes:
    """Read the jp2c payload, including ESA JP2 boxes with 64-bit lengths.

    nvImageCodec's JP2 wrapper parser rejects these extended boxes. Its J2K
    decoder accepts the unchanged embedded codestream; no pixel transcoding or
    source mutation is involved.
    """
    size = path.stat().st_size
    with path.open("rb") as source:
        position = 0
        while position < size:
            source.seek(position)
            header = source.read(8)
            if len(header) != 8:
                break
            length, kind = struct.unpack(">I4s", header)
            header_size = 8
            if length == 1:
                extended = source.read(8)
                if len(extended) != 8:
                    break
                length = struct.unpack(">Q", extended)[0]
                header_size = 16
            elif length == 0:
                length = size - position
            if length < header_size or length > size - position:
                break
            if kind == b"jp2c":
                return source.read(length - header_size)
            position += length
    raise RuntimeContractError("S2 JPEG2000 codestream is unavailable or malformed")


class GpuS2Transforms:
    """Initialize the decoder and exact fixed-transform lookup tables once."""

    def __init__(self, split_config):
        from nvidia import nvimgcodec
        from rslearn.train.model_context import RasterImage
        from rslearn.train.transforms import Sequential
        from rslearn.train.transforms.normalize import Normalize

        self.torch = configured_torch()
        self.codec = nvimgcodec
        # Exclude CPU-only fallback: successful JPEG2000 decode must use CUDA.
        self.decoder = nvimgcodec.Decoder(
            device_id=self.torch.cuda.current_device(),
            max_num_cpu_threads=4,
            backends=[
                nvimgcodec.Backend(nvimgcodec.BackendKind.GPU_ONLY),
                nvimgcodec.Backend(nvimgcodec.BackendKind.HYBRID_CPU_GPU),
            ],
        )
        self.params = nvimgcodec.DecodeParams(
            allow_any_depth=True,
            color_spec=nvimgcodec.ColorSpec.UNCHANGED,
            apply_exif_orientation=False,
        )
        # Evaluate the actual pinned CPU normalization for every possible DN.
        # CUDA lookup then preserves its FP32 bits (GPU division can differ by
        # one ULP). Setup is independent of scenes and happens only once.
        transforms = Sequential(*split_config.transforms)
        if len(split_config.transforms) != 2 or any(
            type(transform) is not Normalize for transform in split_config.transforms
        ):
            raise RuntimeContractError("S2 GPU lookup requires fixed per-pixel normalization")
        self.tables = {}
        for offset in (0, -1000):
            raw = self.torch.arange(65536, dtype=self.torch.int32)
            scaled = (raw + offset).clamp(0, 10000).float()
            image = scaled.expand(9, 1, 1, 65536).clone()
            inputs, _ = transforms({"image": RasterImage(image)}, {})
            normalized = inputs["image"].image
            if normalized.shape != image.shape or not self.torch.isfinite(normalized).all():
                raise RuntimeContractError("S2 normalization contract changed")
            if not self.torch.equal(normalized[:, :, :, 0], self.torch.zeros((9, 1, 1))):
                raise RuntimeContractError("S2 nodata normalization contract changed")
            self.tables[offset] = normalized[:, 0, 0].contiguous().to("cuda")

    def decode(self, path: Path, header):
        if header.driver != "JP2OpenJPEG":
            # GeoTIFF is an accepted source format as well. Rasterio still
            # decodes this compatibility path; all subsequent pixels stay GPU.
            import rasterio

            with rasterio.open(path) as source:
                return self.torch.from_numpy(source.read(1, masked=True).filled(0)).to(
                    device="cuda", dtype=self.torch.int32
                )
        import numpy as np

        stream = self.codec.CodeStream(np.frombuffer(jpeg2000_codestream(path), dtype="uint8"))
        image = self.decoder.decode(
            stream,
            params=self.params,
            cuda_stream=self.torch.cuda.current_stream().cuda_stream,
        )
        if image is None:
            raise RuntimeContractError("CUDA JPEG2000 decoding failed")
        tensor = self.torch.from_dlpack(image.to_dlpack())
        if (
            tensor.device.type != "cuda"
            or tensor.dtype != self.torch.uint16
            or tuple(tensor.shape) != (header.height, header.width, 1)
        ):
            raise RuntimeContractError("CUDA JPEG2000 output contract changed")
        values = tensor[:, :, 0].to(self.torch.int32)
        if header.nodata is not None:
            values.masked_fill_(values == header.nodata, 0)
        return values


class GpuNativeBandDataset:
    """Request-scoped native bands on CUDA; never write aligned intermediates."""

    def __init__(
        self,
        request: VesselWorkerInput,
        paths: dict[str, Path],
        *,
        task,
        split_config,
        transforms: GpuS2Transforms,
        check_cancel=None,
    ):
        from rasterio.enums import MaskFlags
        from rslearn.train.all_crops_dataset import get_window_crop_options
        from rslearn.utils.geometry import Projection

        self.selected, self.headers = validated_s2_grids(request, paths)
        self.task = task
        self.transforms = transforms
        self.torch = transforms.torch
        self.pixels = []
        self.indices = []
        self.timings = {}
        if split_config.get_crop_size() != (512, 512) or split_config.get_overlap_pixels() != 51:
            raise RuntimeContractError("GPU S2 crop contract changed")
        for header in self.headers.values():
            if (
                header.transform.b != 0
                or header.transform.d != 0
                or header.width > 12000
                or header.height > 12000
                or any(
                    flag not in {MaskFlags.all_valid, MaskFlags.nodata}
                    for flag in header.mask_flags
                )
            ):
                raise UnsupportedGpuGrid("S2 grid or mask requires GDAL preparation")
        reference = self.headers["B02"]
        self.origin = projection_pixel_bounds(reference)[:2]
        if any(
            not math.isclose(value, integer, abs_tol=1e-7, rel_tol=0)
            for value, integer in zip(
                (
                    reference.transform.c / reference.transform.a,
                    reference.transform.f / reference.transform.e,
                ),
                self.origin,
                strict=True,
            )
        ):
            raise UnsupportedGpuGrid("S2 GPU reference requires an integer projection grid")
        if any(header.crs != reference.crs for header in self.headers.values()):
            raise UnsupportedGpuGrid("S2 GPU bands must share the reference CRS")
        self.projection = Projection(reference.crs, reference.transform.a, reference.transform.e)
        self.bounds = padded_scene_bounds(projection_pixel_bounds(reference))
        self.crops = get_window_crop_options((512, 512), (51, 51), self.bounds)
        native_bytes = sum(h.width * h.height * 4 for h in self.headers.values())
        free_bytes, _ = self.torch.cuda.mem_get_info()
        # Leave room for the fixed eight-crop detector graph and decoder scratch.
        if free_bytes < native_bytes + 8 * 1024**3:
            raise UnsupportedGpuGrid("insufficient allocated GPU memory for S2 preparation")
        before = time.perf_counter()
        try:
            offset = s2_add_offset(request.processing_level, request.processing_baseline or 0)
            columns = (
                self.torch.arange(
                    max(self.bounds[2] - self.bounds[0], 512),
                    device="cuda",
                    dtype=self.torch.float64,
                )
                + self.bounds[0]
                - self.origin[0]
            )
            rows = (
                self.torch.arange(
                    max(self.bounds[3] - self.bounds[1], 512),
                    device="cuda",
                    dtype=self.torch.float64,
                )
                + self.bounds[1]
                - self.origin[1]
            )
            for channel, band in enumerate(S2_BANDS):
                if check_cancel is not None:
                    check_cancel()
                header = self.headers[band]
                raw = transforms.decode(self.selected[band], header)
                normalized = transforms.tables[offset][channel][raw.long()]
                del raw
                self.pixels.append(normalized)
                x = self.torch.floor(
                    (
                        reference.transform.c
                        + (columns + 0.5) * reference.transform.a
                        - header.transform.c
                    )
                    / header.transform.a
                ).long()
                y = self.torch.floor(
                    (
                        reference.transform.f
                        + (rows + 0.5) * reference.transform.e
                        - header.transform.f
                    )
                    / header.transform.e
                ).long()
                valid_x = (
                    (columns >= 0) & (columns < reference.width) & (x >= 0) & (x < header.width)
                )
                valid_y = (rows >= 0) & (rows < reference.height) & (y >= 0) & (y < header.height)
                self.indices.append(
                    (x.clamp(0, header.width - 1), y.clamp(0, header.height - 1), valid_x, valid_y)
                )
            self.torch.cuda.synchronize()
            self.timings["native_decode_and_gpu_transforms"] = time.perf_counter() - before
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, index):
        from rslearn.train.model_context import RasterImage, SampleMetadata

        bounds = self.crops[index]
        x_start, y_start = bounds[0] - self.bounds[0], bounds[1] - self.bounds[1]
        planes = []
        for values, (x, y, valid_x, valid_y) in zip(self.pixels, self.indices, strict=True):
            xs, ys = x[x_start : x_start + 512], y[y_start : y_start + 512]
            plane = values[ys[:, None], xs[None, :]]
            valid = valid_y[y_start : y_start + 512, None] & valid_x[None, x_start : x_start + 512]
            plane.masked_fill_(~valid, 0)
            planes.append(plane)
        raster = RasterImage(self.torch.stack(planes)[:, None])
        metadata = SampleMetadata(
            window_group="detector_predict",
            window_name="0",
            window_bounds=self.bounds,
            crop_bounds=bounds,
            crop_idx=index,
            num_crops_in_window=len(self.crops),
            time_range=None,
            projection=self.projection,
            dataset_source=None,
        )
        inputs, targets = self.task.process_inputs(
            {"image": raster}, metadata=metadata, load_targets=False
        )
        inputs["image"] = raster
        return inputs, targets, metadata

    def close(self):
        self.pixels.clear()
        self.indices.clear()
