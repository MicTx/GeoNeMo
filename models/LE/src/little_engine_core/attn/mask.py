# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Module ownership for a prebuilt FlexAttention BlockMask."""

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask


class BlockMaskModule(nn.Module):
    """Register a mask owner once and share its current ``block_mask``.

    Parent ``to``, ``cuda``, and ``cpu`` conversions move the mask through
    BlockMask.to. Dtype conversions leave integer mask metadata unchanged.
    Masks are derived geometry, excluded from checkpoints; reconstruct them
    before loading weights. Conversion must happen outside compiled forward.

    Mask predicates must not capture unowned device tensors. Core's STA
    predicates capture only integer geometry. This wrapper does not migrate
    arbitrary tensors hidden in user-defined mask_mod closures, nor recover
    materialized mask data from meta tensors.
    """

    def __init__(self, block_mask: BlockMask) -> None:
        super().__init__()
        if not isinstance(block_mask, BlockMask):
            raise TypeError('block_mask must be a BlockMask')
        self.block_mask = block_mask
        self.register_buffer('_device', torch.empty(
            0, dtype=torch.uint8, device=block_mask.kv_indices.device,
        ), persistent=False)

    def _apply(self, fn, recurse=True):
        # Transform first without changing ownership if mask movement fails.
        device = fn(self._device).device
        mask = self.block_mask
        if device != self._device.device:
            mask = mask.to(device)
        super()._apply(fn, recurse=recurse)
        self.block_mask = mask
        return self
