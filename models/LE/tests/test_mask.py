# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parent module conversions and derived mask ownership."""

import unittest
import torch
from torch import nn
from little_engine_core.attn import BlockMaskModule, build_sta_xyztw


class MaskTests(unittest.TestCase):
    def test_parent_conversion_dtype_and_checkpoint(self):
        mask = build_sta_xyztw((4, 1, 1, 1, 1), (2, 1, 1, 1), 4, device='cpu')
        owner = nn.ModuleDict({'mask': BlockMaskModule(mask)})
        owner.double().cpu()
        self.assertIs(owner['mask'].block_mask, mask)
        self.assertEqual(mask.kv_indices.dtype, torch.int32)
        self.assertEqual(dict(owner.state_dict()), {})
        owner.to('meta')
        moved = owner['mask'].block_mask
        self.assertIsNot(moved, mask)
        for value in moved.as_tuple():
            if isinstance(value, torch.Tensor):
                self.assertEqual(value.device.type, 'meta')
        self.assertIs(moved.mask_mod, mask.mask_mod)
        self.assertEqual(mask.kv_indices.device.type, 'cpu')

    def test_invalid_mask(self):
        with self.assertRaises(TypeError):
            BlockMaskModule(None)


if __name__ == '__main__':
    unittest.main()
