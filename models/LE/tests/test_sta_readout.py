# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse STA occupancy, owner isolation, dispatch, and compiled numerics."""

from collections import defaultdict
from itertools import product
import unittest

import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention

from little_engine_core.attn import (
    AttentionLayers, BlockMaskModule, build_sta_xyztw,
    make_dense_attention, make_sta_attention,
)
from little_engine_core.attn.block_masks import _sta_xyztw_mask_mod
from little_engine_core.canvas import raster
from test_block_masks import evaluate_mask, represented_mask


def reference(grid, window, tile_tokens, stride, w_start, k):
    """Enumerate actual storage slots and select each owner's first k per w."""
    nx, ny, nz, nt, nw = grid
    coords = [(x, y, z, t, w) for t, z, y, x, w, slot in product(
        range(nt), range(nz), range(ny), range(nx), range(nw), range(tile_tokens))]
    owners = [tuple(c // step for c, step in zip(coord, stride)) for coord in coords]
    groups = defaultdict(list)
    occupied = torch.zeros(len(coords), dtype=torch.bool)
    for index, (coord, owner) in enumerate(zip(coords, owners)):
        if coord[4] < w_start:
            occupied[index] = True
        else:
            groups[owner, coord[4]].append(index)
    for indices in groups.values():
        occupied[indices[:k]] = True
    rows = []
    for q, owner in zip(coords, owners):
        # Independently choose the legal window nearest the stride-cell center.
        starts = [min(range(size - extent + 1), key=lambda start:
                      abs(2 * start + extent - 1 - (2 * cell * step + step - 1)))
                  for size, extent, step, cell in zip(grid, window, stride, owner)]
        rows.append([
            bool(occupied[i])
            and all(start <= c < start + extent for c, start, extent in zip(key, starts, window))
            and (q[4] < w_start or key[4] < w_start or owner == owners[i])
            for i, key in enumerate(coords)
        ])
    return torch.tensor(rows), occupied, groups


class STAReadoutTests(unittest.TestCase):
    def test_occupancy_overlap_and_boundary_owners(self):
        cases = [
            # k spans multiple tiles, with two sparse slices and a short edge cell.
            ((5, 3, 1, 1, 3), (3, 3, 1, 1), 3, (2, 2, 1, 1), 1, 3),
            # Same image window for every owner, but readout groups stay isolated.
            ((3, 1, 1, 1, 2), (3, 1, 1, 1), 4, (1, 1, 1, 1), 1, 2),
            # Multi-axis packing and no dense slice: every row still has keys.
            ((4, 4, 2, 2, 2), (3, 3, 2, 2), 1, (2, 2, 2, 2), 0, 5),
        ]
        for grid, window, tile_tokens, stride, w_start, k in cases:
            with self.subTest(grid=grid):
                expected, occupied, groups = reference(grid, window, tile_tokens, stride, w_start, k)
                actual = evaluate_mask(_sta_xyztw_mask_mod(
                    grid, window, tile_tokens, stride, readout_w_start=w_start,
                    readout_tokens_per_window=k,
                ), len(occupied))
                torch.testing.assert_close(actual, expected)
                self.assertTrue(actual.any(-1).all())
                self.assertFalse(actual[:, ~occupied].any())
                for indices in groups.values():
                    self.assertEqual(occupied[indices].sum().item(), k)
        # Exercise actual BlockMask metadata, including partial blocks and tails.
        grid, window, tile_tokens, stride, w_start, k = cases[0]
        expected, occupied, _ = reference(*cases[0])
        for blocks in (128, (32, 16)):
            mask = build_sta_xyztw(grid, window, tile_tokens, stride_tiles=stride,
                                  readout_w_start=w_start, readout_tokens_per_window=k,
                                  block_size=blocks, device='cpu')
            torch.testing.assert_close(represented_mask(mask, len(occupied)), expected)

    def test_global_dispatch_and_resource_name(self):
        options = dict(d_model=8, n_q_heads=2, n_kv_heads=1, d_head_qk=4)
        spec = raster((6, 1, 1, 1, 2), tile_shape_tokens=(2, 1, 1, 1))[0]
        setup = make_sta_attention([(-1,) * 4, (3, 1, 1, 1)], spec,
                                   tile_shape_tokens=(2, 1, 1, 1),
                                   readout_w_start=1, readout_tokens_per_window=1, **options)
        self.assertIsInstance(setup, AttentionLayers)
        self.assertEqual(len(setup.masks), 1)
        self.assertIs(setup.attention_args(0)['block_mask'],
                      setup.attention_args(1)['block_mask'])
        global_only = make_dense_attention(1, spec, **options)
        self.assertEqual(len(global_only.masks), 0)
        self.assertIs(global_only.attention_args(0)['attention_op'], F.scaled_dot_product_attention)
        for change in ({'readout_w_start': 1}, {'readout_tokens_per_window': 1},
                       {'readout_w_start': 1, 'readout_tokens_per_window': 1}):
            with self.assertRaises(ValueError):
                make_dense_attention(1, spec, **options, **change)
            if len(change) == 1:
                with self.assertRaises(ValueError):
                    make_sta_attention([(-1,) * 4], spec, **options, **change)

    def test_compiled_registered_attention_and_padding_invariance(self):
        torch.manual_seed(107)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        training = device == 'cuda'  # CPU FlexAttention supports inference only.
        grid, window, tile_tokens = (5, 1, 1, 1, 3), (3, 1, 1, 1), 3
        stride, w_start, k_count = (2, 1, 1, 1), 1, 2
        allowed, occupied, groups = reference(grid, window, tile_tokens, stride, w_start, k_count)
        allowed, occupied = allowed.to(device), occupied.to(device)
        length = len(occupied)
        options = dict(stride_tiles=stride, readout_w_start=w_start,
                       readout_tokens_per_window=k_count, device=device)
        resource = BlockMaskModule(build_sta_xyztw(grid, window, tile_tokens, **options))

        def attend(q, k, v):
            return flex_attention(q, k, v, block_mask=resource.block_mask, enable_gqa=True)

        compiled = torch.compile(attend, fullgraph=True)
        q, k, v = [torch.randn(1, heads, length, 16, device=device, requires_grad=training)
                   for heads in (4, 2, 2)]
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=True)
        actual = compiled(q, k, v)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        if training:
            upstream = torch.randn_like(actual)
            upstream[..., ~occupied, :] = 0  # Discard padding query outputs.
            gradients = torch.autograd.grad(actual, (q, k, v), upstream)
            for got, want in zip(gradients, torch.autograd.grad(expected, (q, k, v), upstream)):
                torch.testing.assert_close(got, want, rtol=5e-4, atol=3e-5)
                torch.testing.assert_close(got[..., ~occupied, :], torch.zeros_like(got[..., ~occupied, :]))
        with torch.no_grad():
            dirty_k, dirty_v = k.clone(), v.clone()
            dirty_k[..., ~occupied, :] = torch.randn_like(dirty_k[..., ~occupied, :]) * 100
            dirty_v[..., ~occupied, :] = torch.randn_like(dirty_v[..., ~occupied, :]) * 100
            torch.testing.assert_close(compiled(q, dirty_k, dirty_v), actual.detach(), rtol=2e-4, atol=2e-5)
            # Changing another owner's readouts cannot affect this owner's output.
            first_owner = next(iter(groups))[0]
            own = [i for (owner, w), indices in groups.items() if owner == first_owner for i in indices[:k_count]]
            other = [i for (owner, w), indices in groups.items() if owner != first_owner for i in indices[:k_count]]
            dirty_k[..., other, :] += 10
            dirty_v[..., other, :] += 10
            torch.testing.assert_close(compiled(q, dirty_k, dirty_v)[..., own, :],
                                       actual.detach()[..., own, :], rtol=2e-4, atol=2e-5)


if __name__ == '__main__':
    unittest.main()
