# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local Clay v1.5 embeddings for Sentinel-2 chips.

Clay is a masked autoencoder trained on Earth observation imagery
(https://huggingface.co/made-with-clay/Clay). The class token is a 1024-d
semantic vector used for stored-chip retrieval.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CLAY_HF_REPO = "made-with-clay/Clay"
CLAY_HF_FILE = "v1.5/clay-v1.5.ckpt"
CLAY_HF_REVISION = "70200ebcccdf67bf2a0cb9984c77ddee26c10ed2"
CLAY_CHECKPOINT_SHA256 = "21432069250b9b3f9a65ffd0071c5ad56b793247285ab0604edf7f531d4798d0"
# Local checkpoint cache takes precedence over the Hub download.
LOCAL_CLAY_DIR = Path(os.environ.get("CUGEO_PIPELINE_CLAY_DIR", "~/.cache/cugeo/clay")).expanduser()
CLAY_VECTOR_DIM = 1024
CLAY_CHIP_SIZE = 256
CLAY_SENSOR = "sentinel-2-l2a"
CLAY_IMPLS = ("pytorch", "tensorrt")
DEFAULT_CLAY_IMPL = "pytorch"
CLAY_PRECISIONS = ("fp16-patch32", "fp32", "bf16")
DEFAULT_CLAY_PRECISION = "fp16-patch32"


class ClayUnavailableError(RuntimeError):
    """Raised when Clay weights or the ``claymodel`` package cannot be loaded."""


def metadata_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "clay_metadata.yaml"


def resolve_clay_impl(explicit: str | None = None) -> str:
    """Resolve the PyTorch or TensorRT Clay implementation."""
    value = (explicit or os.environ.get("CUGEO_PIPELINE_CLAY_IMPL") or DEFAULT_CLAY_IMPL).strip().lower()
    if value not in CLAY_IMPLS:
        raise ValueError(f"Unknown Clay implementation {value!r}; expected one of {', '.join(CLAY_IMPLS)}")
    return value


def time_encoding(sensing_time: str) -> tuple[float, float, float, float]:
    """Week and hour of day as sine/cosine pairs, matching Clay's datacube."""
    text = (sensing_time or "").strip()
    if not text:
        return (0.0, 1.0, 0.0, 1.0)
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    week = parsed.isocalendar()[1] / 52.0 * 2.0 * math.pi
    hour = (parsed.hour + parsed.minute / 60.0) / 24.0 * 2.0 * math.pi
    return (math.sin(week), math.cos(week), math.sin(hour), math.cos(hour))


def latlon_encoding(lat: float, lon: float) -> tuple[float, float, float, float]:
    lat_r = math.radians(float(lat))
    lon_r = math.radians(float(lon))
    return (math.sin(lat_r), math.cos(lat_r), math.sin(lon_r), math.cos(lon_r))


class ClayEncoder:
    """Load Clay v1.5 once and encode sensor-normalized chips to class tokens."""

    def __init__(
        self,
        *,
        repo_id: str = CLAY_HF_REPO,
        filename: str = CLAY_HF_FILE,
        sensor: str = CLAY_SENSOR,
        chip_size: int = CLAY_CHIP_SIZE,
        device: str | None = None,
        impl: str | None = None,
        precision: str | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.sensor = sensor
        self.chip_size = chip_size
        self.device = device or _default_device()
        self.impl = resolve_clay_impl(impl)
        if self.impl == "tensorrt" and chip_size != CLAY_CHIP_SIZE:
            logger.info(
                "TensorRT supports 256-pixel chips; using PyTorch for %s-pixel chips on %s", chip_size, self.device
            )
            self.impl = "pytorch"
        if sensor != CLAY_SENSOR:
            raise ValueError("RGB/TCI Clay encoding has been removed; use sentinel-2-l2a with ten bands.")
        if precision is None:
            if self.impl == "tensorrt":
                precision = "bf16"
            elif self.device.split(":")[0] == "cuda":
                precision = DEFAULT_CLAY_PRECISION
            else:
                precision = "fp32"
        if precision not in CLAY_PRECISIONS:
            raise ValueError(f"Clay precision must be one of {', '.join(CLAY_PRECISIONS)}")
        if precision == "fp32" and self.impl != "pytorch":
            raise ValueError("FP32 reference inference requires the PyTorch encoder")
        if precision == "fp16-patch32" and (self.impl != "pytorch" or self.device.split(":")[0] != "cuda"):
            raise ValueError("fp16-patch32 requires the PyTorch encoder on CUDA")
        self.precision = precision
        self._encoder = None
        self._trt_engine = None
        self._means: np.ndarray | None = None
        self._stds: np.ndarray | None = None
        self._waves = None
        self._device_means = None
        self._device_stds = None
        self._device_waves = None
        self._meta_gsd = 10.0

    @property
    def loaded(self) -> bool:
        """Whether this actor already has the Clay checkpoint resident."""
        return self._encoder is not None

    def load(self) -> None:
        if self._encoder is not None:
            return
        if self.impl == "tensorrt":
            self._load_sensor_stats()
            self._ensure_tensorrt_engine()
            self._encoder = self._trt_engine
            return
        try:
            from claymodel.model import Encoder
        except ImportError as exc:
            raise ClayUnavailableError(
                "Clay embeddings need the `claymodel` package. Install it with "
                "`uv sync --extra clay` from the cugeo-pipeline directory."
            ) from exc
        ckpt = _checkpoint_path(self.repo_id, self.filename)
        logger.info("Loading Clay v1.5 from %s onto %s", ckpt, self.device)
        import torch

        checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
        encoder_state = {
            key.removeprefix("model.encoder."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.encoder.")
        }
        with torch.device("meta"):
            encoder = Encoder(
                mask_ratio=0.0,
                patch_size=8,
                shuffle=False,
                dim=1024,
                depth=24,
                heads=16,
                dim_head=64,
                mlp_ratio=4,
            )
        encoder.load_state_dict(encoder_state, strict=True, assign=True)
        if self.precision == "fp16-patch32":
            from cugeo.pipeline.clay_torch import FP32PatchEmbedding

            encoder.patch_embedding = FP32PatchEmbedding(encoder.patch_embedding)
        encoder.eval()
        encoder.to(self.device)
        del checkpoint, encoder_state
        self._encoder = encoder
        self._load_sensor_stats()

    def prepare_cuda_batch(
        self,
        chips: list[Any],
        *,
        times: list[tuple[float, ...]],
        latlons: list[tuple[float, ...]],
        gsds: list[float],
    ) -> dict[str, Any]:
        """Build a Clay datacube directly from CUDA chips.

        CuPy exposes DLPack, so ``torch.from_dlpack`` aliases each decoded chip
        without a device-to-host copy. ``torch.stack`` creates the contiguous
        model batch. Spectral DN values use upstream L2A statistics.
        """
        if not chips:
            raise ValueError("Clay needs at least one chip per batch.")
        self.load()
        import torch

        if self._device_means is None:
            self._device_means = torch.as_tensor(self._means, device=self.device)
            self._device_stds = torch.as_tensor(self._stds, device=self.device)
            self._device_waves = self._waves.to(self.device)
        tensors = [torch.from_dlpack(chip).permute(2, 0, 1) for chip in chips]
        pixels = torch.stack(tensors).to(device=self.device, dtype=torch.float32)
        if pixels.ndim != 4 or pixels.shape[1] != 10:
            raise ValueError("Clay L2A requires HWC chips with ten spectral bands")
        pixels.sub_(self._device_means).div_(self._device_stds)
        return {
            "pixels": pixels,
            "time": torch.as_tensor(times, dtype=torch.float32, device=self.device),
            "latlon": torch.as_tensor(latlons, dtype=torch.float32, device=self.device),
            "gsd": torch.tensor(float(sum(gsds) / len(gsds)), device=self.device),
            "waves": self._device_waves,
        }

    def encode_cuda_batch(self, datacube: dict[str, Any]) -> Any:
        """Return L2-normalized Clay vectors on the CUDA device."""
        self.load()
        if self.impl == "tensorrt":
            import torch

            from cugeo.pipeline.clay_tensorrt import CLAY_TRT_BATCH

            count = int(datacube["pixels"].shape[0])
            if count < 1:
                raise ValueError("Clay needs at least one chip per batch")
            outputs = []
            for start in range(0, count, CLAY_TRT_BATCH):
                stop = start + CLAY_TRT_BATCH
                outputs.append(self._trt_engine.forward(
                    datacube["pixels"][start:stop], datacube["time"][start:stop],
                    datacube["latlon"][start:stop], datacube["gsd"], datacube["waves"],
                ))
            return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        import torch
        import torch.nn.functional as functional

        device_type = torch.device(self.device).type
        if device_type == "cuda" and self.precision in {"bf16", "fp16-patch32"}:
            autocast = torch.autocast(
                device_type="cuda", dtype=torch.float16 if self.precision == "fp16-patch32" else torch.bfloat16
            )
        elif self.precision == "fp32":
            autocast = torch.autocast(device_type=device_type, enabled=False)
        else:
            autocast = contextlib.nullcontext()
        strict_fp32 = self.precision in {"fp32", "fp16-patch32"}
        previous_precision = torch.get_float32_matmul_precision()
        previous_cudnn = torch.backends.cudnn.allow_tf32
        if strict_fp32:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.inference_mode(), autocast:
                encoded, *_ = self._encoder(datacube)
                return functional.normalize(encoded[:, 0, :].float(), dim=1)
        finally:
            if strict_fp32:
                torch.set_float32_matmul_precision(previous_precision)
                torch.backends.cudnn.allow_tf32 = previous_cudnn

    def _ensure_tensorrt_engine(self) -> None:
        if self._trt_engine is not None:
            return
        from cugeo.pipeline.clay_tensorrt import ClayL2ATensorRTEngine

        self._trt_engine = ClayL2ATensorRTEngine(device=self.device)

    def _load_sensor_stats(self) -> None:
        import yaml

        spec = yaml.safe_load(metadata_path().read_text())[self.sensor]
        order = spec["band_order"]
        means = np.array([spec["bands"]["mean"][band] for band in order], dtype=np.float32).reshape(1, -1, 1, 1)
        stds = np.array([spec["bands"]["std"][band] for band in order], dtype=np.float32).reshape(1, -1, 1, 1)
        # The released model's training module and wall-to-wall datacube use
        # metadata wavelengths directly, in micrometres.
        waves = np.array([spec["bands"]["wavelength"][band] for band in order], dtype=np.float32)
        import torch

        self._means = means
        self._stds = np.maximum(stds, 1e-6)
        self._waves = torch.as_tensor(waves)
        self._meta_gsd = float(spec.get("gsd") or 10.0)


def local_clay_checkpoint(repo_id: str = CLAY_HF_REPO, filename: str = CLAY_HF_FILE) -> Path | None:
    """Return a cached checkpoint for the default Clay model identity."""
    if repo_id != CLAY_HF_REPO or filename != CLAY_HF_FILE:
        return None
    path = LOCAL_CLAY_DIR / filename
    return path if path.is_file() else None


def _checkpoint_path(repo_id: str, filename: str) -> str:
    """Resolve the checkpoint; the default identity loads Hub revision ``CLAY_HF_REVISION``
    and must match ``CLAY_CHECKPOINT_SHA256``, else ``ClayUnavailableError``."""
    pinned = repo_id == CLAY_HF_REPO and filename == CLAY_HF_FILE
    path = local_clay_checkpoint(repo_id, filename)
    if path is None:
        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import LocalEntryNotFoundError
        except ImportError as exc:
            raise ClayUnavailableError(
                "Clay weights download needs huggingface_hub. "
                "From cugeo-pipeline, install with `uv sync --extra clay`."
            ) from exc
        revision = CLAY_HF_REVISION if pinned else None
        try:
            path = Path(hf_hub_download(repo_id, filename, revision=revision, local_files_only=True))
        except LocalEntryNotFoundError:
            path = Path(hf_hub_download(repo_id, filename, revision=revision))
    if pinned:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != CLAY_CHECKPOINT_SHA256:
            raise ClayUnavailableError(
                f"Clay checkpoint {path} has SHA-256 {digest}, expected {CLAY_CHECKPOINT_SHA256}"
            )
    return str(path)


def preflight_clay(*, repo_id: str = CLAY_HF_REPO, filename: str = CLAY_HF_FILE) -> None:
    """Fail before chipping if Clay cannot be imported or the checkpoint is missing."""
    encoder = ClayEncoder(repo_id=repo_id, filename=filename)
    encoder.load()


def _default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)
