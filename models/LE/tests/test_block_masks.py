# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connectivity and representation checks for STA block masks."""

import itertools
import unittest

import torch

from little_engine_core.attn import build_sta_xyztw
from little_engine_core.attn.block_masks import _sta_xyztw_mask_mod


def token_coordinates(grid, tokens_per_tile):
    nx, ny, nz, nt, nw = grid
    return [
        (x, y, z, t, w)
        for t, z, y, x, w in itertools.product(
            range(nt), range(nz), range(ny), range(nx), range(nw)
        )
        for _ in range(tokens_per_tile)
    ]


def evaluate_mask(mask_mod, length):
    indices = torch.arange(length)
    return mask_mod(torch.tensor(0), torch.tensor(0), indices[:, None], indices[None, :])


def represented_mask(block_mask, length):
    """Expand the actual sparse metadata, applying the predicate only to partials."""
    result = torch.zeros(length, length, dtype=torch.bool)
    predicate = evaluate_mask(block_mask.mask_mod, length)
    bm, bn = block_mask.BLOCK_SIZE
    for counts, indices, full in (
        (block_mask.kv_num_blocks, block_mask.kv_indices, False),
        (block_mask.full_kv_num_blocks, block_mask.full_kv_indices, True),
    ):
        for q_block, count in enumerate(counts[0, 0].tolist()):
            q_slice = slice(q_block * bm, min((q_block + 1) * bm, length))
            for kv_block in indices[0, 0, q_block, :count].tolist():
                kv_slice = slice(kv_block * bn, min((kv_block + 1) * bn, length))
                result[q_slice, kv_slice] = True if full else predicate[q_slice, kv_slice]
    return result


class STAMaskTests(unittest.TestCase):
    def test_five_axis_raster_and_full_w_mixing(self):
        grid = (3, 2, 2, 2, 2)
        tile_tokens = 3
        coords = token_coordinates(grid, tile_tokens)
        # x extent 2 shifts inward; y extent 1 isolates rows; z/t are global.
        x_keys = ({0, 1}, {0, 1}, {1, 2})
        expected = torch.tensor([
            [k[0] in x_keys[q[0]] and k[1] == q[1] for k in coords]
            for q in coords
        ])
        actual = evaluate_mask(
            _sta_xyztw_mask_mod(grid, (2, 1, 2, 2), tile_tokens), len(coords)
        )
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.all(actual.sum(-1) == 2 * 1 * 2 * 2 * 2 * tile_tokens))

    def test_each_xyzt_axis_and_boundary_shift(self):
        for axis in range(4):
            for extent, expected_keys in (
                (2, ({0, 1}, {0, 1}, {1, 2}, {2, 3}, {3, 4})),
                (3, ({0, 1, 2}, {0, 1, 2}, {1, 2, 3}, {2, 3, 4}, {2, 3, 4})),
            ):
                with self.subTest(axis=axis, extent=extent):
                    grid = [1, 1, 1, 1, 3]
                    grid[axis] = 5
                    window = [1, 1, 1, 1]
                    window[axis] = extent
                    coords = token_coordinates(grid, 2)
                    expected = torch.tensor([
                        [k[axis] in expected_keys[q[axis]] for k in coords]
                        for q in coords
                    ])
                    actual = evaluate_mask(
                        _sta_xyztw_mask_mod(tuple(grid), tuple(window), 2), len(coords)
                    )
                    torch.testing.assert_close(actual, expected)

    def test_out_of_range_positions_are_masked(self):
        mod = _sta_xyztw_mask_mod((1, 1, 1, 1, 2), (1, 1, 1, 1), 3)
        indices = torch.arange(-1, 8)
        valid = (indices >= 0) & (indices < 6)
        actual = mod(torch.tensor(0), torch.tensor(0), indices[:, None], indices[None, :])
        torch.testing.assert_close(actual, valid[:, None] & valid[None, :])

    def test_strided_windows_on_each_axis(self):
        for axis in range(4):
            for extent, step, starts in (
                (4, 2, (0, 0, 1, 1, 3, 3, 4, 4)),
                (5, 2, (0, 0, 0, 0, 2, 2, 3, 3)),
                (4, 4, (0, 0, 0, 0, 4, 4, 4, 4)),
                # Full-size trailing windows shift inward instead of shrinking.
                (3, 3, (0, 0, 0, 3, 3, 3, 5, 5)),
            ):
                with self.subTest(axis=axis, extent=extent, step=step):
                    grid, window, stride = [1, 1, 1, 1, 2], [1] * 4, [1] * 4
                    grid[axis], window[axis], stride[axis] = 8, extent, step
                    coords = token_coordinates(grid, 3)
                    expected = torch.tensor([
                        [starts[q[axis]] <= k[axis] < starts[q[axis]] + extent for k in coords]
                        for q in coords
                    ])
                    actual = evaluate_mask(
                        _sta_xyztw_mask_mod(tuple(grid), tuple(window), 3, tuple(stride)),
                        len(coords),
                    )
                    torch.testing.assert_close(actual, expected)
                    self.assertTrue(actual.diagonal().all())

    def test_compiled_nonoverlapping_windows(self):
        grid, window = (4, 4, 2, 2, 2), (2, 2, 2, 1)
        coords = token_coordinates(grid, 3)
        expected = torch.tensor([
            [all(q[i] // window[i] == k[i] // window[i] for i in range(4)) for k in coords]
            for q in coords
        ])
        mask = build_sta_xyztw(grid, window, 3, stride_tiles=window, device="cpu")
        torch.testing.assert_close(represented_mask(mask, len(coords)), expected)

    def test_compiled_block_sizes_preserve_connectivity(self):
        grid = (3, 2, 2, 2, 2)
        coords = token_coordinates(grid, 3)
        x_keys = ({0, 1}, {0, 1}, {1, 2})
        expected = torch.tensor([
            [k[0] in x_keys[q[0]] and k[1] == q[1] for k in coords]
            for q in coords
        ])
        # Neither layout aligns to three-token STA tiles; both have tail blocks.
        for block_size in (128, (32, 16)):
            with self.subTest(block_size=block_size):
                mask = build_sta_xyztw(
                    grid, (2, 1, 2, 2), 3, device="cpu", block_size=block_size
                )
                self.assertEqual(mask.seq_lengths, (len(coords), len(coords)))
                torch.testing.assert_close(represented_mask(mask, len(coords)), expected)

    def test_invalid_geometry(self):
        valid = dict(
            grid_tiles=(3, 2, 1, 1, 2), window_tiles=(2, 1, 1, 1),
            tokens_per_tile=3, device="cpu",
        )
        for changes in (
            {"grid_tiles": (3, 2, 1, 1)},
            {"grid_tiles": (3, 2, 1, 1, 0)},
            {"window_tiles": (2, 1, 1, 1, 1)},
            {"window_tiles": (4, 1, 1, 1)},
            {"window_tiles": (2, -1, 1, 1)},
            {"stride_tiles": (1, 1, 1)},
            {"stride_tiles": (0, 1, 1, 1)},
            {"stride_tiles": (3, 1, 1, 1)},
            {"stride_tiles": (1.5, 1, 1, 1)},
            {"tokens_per_tile": 0},
            {"tokens_per_tile": 1.5},
            {"tokens_per_tile": True},
            {"block_size": (16, 0)},
            {"block_size": (16,)},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_sta_xyztw(**(valid | changes))

    def test_aligned_tiles_use_full_blocks(self):
        mask = build_sta_xyztw(
            (3, 1, 1, 1, 2), (1, 1, 1, 1), 16, device="cpu", block_size=16
        )
        coords = token_coordinates((3, 1, 1, 1, 2), 16)
        expected = torch.tensor([[q[0] == k[0] for k in coords] for q in coords])
        torch.testing.assert_close(represented_mask(mask, len(coords)), expected)
        self.assertEqual(mask.kv_num_blocks.sum().item(), 0)
        self.assertEqual(mask.full_kv_num_blocks.sum().item(), 12)


if __name__ == "__main__":
    unittest.main()
