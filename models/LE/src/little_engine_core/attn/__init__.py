# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention primitives."""

from .block_masks import build_sta_xyztw, build_sta_mask
from .mask import BlockMaskModule
from .attn import Attention, AttentionDims, resolve_attention_dims
from .factories import (
    AttentionLayers, CliffordOptions, RoPEOptions,
    make_dense_attention, make_sta_attention,
)

__all__ = [
    "Attention", "AttentionDims", "AttentionLayers", "BlockMaskModule", "build_sta_xyztw", "build_sta_mask",
    "CliffordOptions", "RoPEOptions", "make_dense_attention", "make_sta_attention",
    "resolve_attention_dims",
]
