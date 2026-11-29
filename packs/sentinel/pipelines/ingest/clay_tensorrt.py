# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT runtime for ten-band Sentinel-2 L2A Clay embeddings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

CLAY_TRT_BATCH = 64
CLAY_TRT_VECTOR_DIM = 1024
CLAY_TRT_ENGINE = Path("~/.cache/cugeo/clay/tensorrt/clay-v1.5-l2a-b64-h100-bf16.engine").expanduser()


def _import_tensorrt() -> Any:
    """Import TensorRT from the configured Python environment."""
    import tensorrt

    return tensorrt


def resolve_engine_path(path: str | Path | None = None) -> Path:
    value = path or os.environ.get("CUGEO_PIPELINE_CLAY_TRT_ENGINE") or CLAY_TRT_ENGINE
    resolved = Path(value).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Clay TensorRT engine not found at {resolved}. "
            "Set CUGEO_PIPELINE_CLAY_TRT_ENGINE to a compatible ten-band L2A plan "
            "built for the target GPU and TensorRT runtime."
        )
    return resolved


class ClayL2ATensorRTEngine:
    """Execute a fixed-batch TensorRT plan and return normalized Clay vectors."""

    def __init__(self, *, device: str = "cuda", engine_path: str | Path | None = None) -> None:
        if not device.startswith("cuda"):
            raise ValueError("The Clay TensorRT implementation requires a CUDA device.")
        self.device = torch.device(device)
        self.path = resolve_engine_path(engine_path)
        self.trt = _import_tensorrt()
        self.logger = self.trt.Logger(self.trt.Logger.ERROR)
        with torch.cuda.device(self.device):
            self.runtime = self.trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(self.path.read_bytes())
            if self.engine is None:
                raise RuntimeError(
                    f"TensorRT {self.trt.__version__} could not deserialize {self.path}. "
                    "TensorRT plans must be built for the same GPU and compatible runtime version."
                )
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("TensorRT could not create the Clay execution context.")
            self._buffers = self._allocate_buffers()
            self._output_name = self._find_output_name()
        self._validate_bindings()
        self._metadata_validated = False

    def _allocate_buffers(self) -> dict[str, torch.Tensor]:
        mapping = {
            self.trt.DataType.FLOAT: torch.float32,
            self.trt.DataType.HALF: torch.float16,
            self.trt.DataType.BF16: torch.bfloat16,
        }
        buffers: dict[str, torch.Tensor] = {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise RuntimeError(f"Clay TensorRT engine has unresolved dynamic shape for {name}: {shape}")
            dtype = mapping.get(self.engine.get_tensor_dtype(name))
            if dtype is None:
                raise TypeError(f"Unsupported TensorRT dtype for {name}: {self.engine.get_tensor_dtype(name)}")
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
            buffers[name] = tensor
            if not self.context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"TensorRT rejected the buffer for {name}")
        return buffers

    def _find_output_name(self) -> str:
        outputs = [name for name in self._buffers if self.engine.get_tensor_mode(name) == self.trt.TensorIOMode.OUTPUT]
        if len(outputs) != 1:
            raise RuntimeError(f"Clay TensorRT engine should have one output; found {outputs}")
        return outputs[0]

    @property
    def backend(self):
        return f"tensorrt-{self.trt.__version__}-l2a-bf16-b64"

    def _validate_bindings(self):
        expected = {"pixels": (64, 10, 256, 256), "time": (64, 4), "latlon": (64, 4), self._output_name: (64, 1024)}
        if set(self._buffers) != set(expected):
            raise RuntimeError(f"Unexpected L2A TensorRT bindings: {set(self._buffers)}")
        for name, shape in expected.items():
            if tuple(self._buffers[name].shape) != shape:
                raise RuntimeError(f"L2A TensorRT {name} shape must be {shape}; got {self._buffers[name].shape}")

    @torch.inference_mode()
    def forward(self, pixels, time, latlon, gsd, waves):
        batch = int(pixels.shape[0])
        if not 1 <= batch <= 64 or tuple(pixels.shape[1:]) != (10, 256, 256):
            raise ValueError(f"L2A TensorRT requires [B,10,256,256], B=1..64; got {pixels.shape}")
        if not self._metadata_validated:
            expected = torch.tensor(
                [0.493, 0.56, 0.665, 0.704, 0.74, 0.783, 0.842, 0.865, 1.61, 2.19], device=waves.device
            )
            if not torch.allclose(waves.float().reshape(-1), expected) or abs(float(gsd.item()) - 10) > 1e-4:
                raise ValueError("The L2A engine requires Clay's ten wavelengths in micrometres and 10m GSD")
            self._metadata_validated = True
        for name, tensor in (("pixels", pixels), ("time", time), ("latlon", latlon)):
            self._buffers[name][:batch].copy_(tensor)
            if batch < 64:
                self._buffers[name][batch:].zero_()
        if not self.context.execute_async_v3(torch.cuda.current_stream(self.device).cuda_stream):
            raise RuntimeError("TensorRT failed to enqueue the Clay L2A engine")
        return F.normalize(self._buffers[self._output_name][:batch].float(), dim=1)
