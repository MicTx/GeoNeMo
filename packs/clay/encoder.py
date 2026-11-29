# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resident encoder. Imported only inside the optional GPU serving runtime."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .profile import CHECKPOINT_SHA256, DIMENSION, MEAN, STD, WAVES, validate_batch


class ClayEncoder:
    def __init__(self, checkpoint: Path, *, device: str = "cuda:0") -> None:
        import torch
        from claymodel.finetune.embedder.factory import EmbeddingEncoder

        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != CHECKPOINT_SHA256:
            raise ValueError("Clay checkpoint checksum does not match the pinned profile")
        self.torch = torch
        self.device = torch.device(device)
        # Upstream model.py selects medium precision at import. Override it explicitly.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = EmbeddingEncoder(
            img_size=256,
            patch_size=8,
            dim=1024,
            depth=24,
            heads=16,
            dim_head=64,
            mlp_ratio=4,
        )
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        state = {
            name.removeprefix("model.encoder."): value
            for name, value in checkpoint_data["state_dict"].items()
            if name.startswith("model.encoder.")
        }
        # Upstream loader merely warns on missing parameters. Serving must fail instead.
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).eval().to(self.device)
        del checkpoint_data, state
        self.mean = torch.tensor(MEAN, device=self.device, dtype=torch.float32)[None, :, None, None]
        self.std = torch.tensor(STD, device=self.device, dtype=torch.float32)[None, :, None, None]
        self.waves = torch.tensor(WAVES, device=self.device, dtype=torch.float32)
        self.gsd = torch.tensor(10.0, device=self.device, dtype=torch.float32)

    def encode(self, pixels: np.ndarray, time: np.ndarray, latlon: np.ndarray) -> np.ndarray:
        validate_batch(pixels, time, latlon)
        torch = self.torch
        cube = {
            "pixels": (torch.from_numpy(pixels).to(self.device) - self.mean) / self.std,
            "time": torch.from_numpy(time).to(self.device),
            "latlon": torch.from_numpy(latlon).to(self.device),
            "waves": self.waves,
            "gsd": self.gsd,
        }
        with torch.inference_mode():
            output = self.model(cube).float().cpu().numpy()
        if output.shape != (len(pixels), DIMENSION) or not np.isfinite(output).all():
            raise RuntimeError("Clay returned invalid embeddings")
        return output
