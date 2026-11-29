# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch modules for Clay's selective CUDA precision recipe."""

import torch
from torch import nn


class FP32PatchEmbedding(nn.Module):
    """Run the spectral patch module with FP32 inputs and autocast disabled."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, pixels: torch.Tensor, waves: torch.Tensor):
        with torch.autocast(device_type="cuda", enabled=False):
            return self.module(pixels.float(), waves.float())
