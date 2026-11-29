# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Traversal, patch projections, and compiled resource ownership for canvas."""

from itertools import permutations, product
from math import prod
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from little_engine_core.canvas import Rearrange, raster, pixel_grid, canvas_coordinates
from layout_reference import reference_coordinates, reference_stream


class CanvasIntegrationTests(unittest.TestCase):
    def test_all_orders_with_independent_coordinates_and_patches(self):
        shape, patch_shape = (4, 4, 2, 2, 2), (2, 1, 1, 2, 1)
        token_shape, tile = (2, 4, 2, 1, 2), (1, 2, 2, 1)
        image = torch.arange(3 * prod(shape)).reshape(3, 2, 2, 4, 4, 2)
        pixels = pixel_grid(shape, batch='...')
        offsets = list(product(*(range(patch_shape[i]) for i in (3, 2, 1, 0, 4))))
        for axes in permutations('xyztw'):
            order = ''.join(axes)
            patches, tokens = raster(shape, patch_shape, tile_shape_tokens=tile,
                                     order=order, batch='...')
            coords = reference_coordinates(token_shape, tile, order)
            torch.testing.assert_close(canvas_coordinates(tokens), coords)
            rows = []
            for x, y, z, t, w in coords.tolist():
                values = [image[:, t * 2 + pt, z + pz, y + py, x * 2 + px, w + pw]
                          for pt, pz, py, px, pw in offsets]
                rows.append(torch.cat(values))
            expected = torch.stack(rows)
            for mode in ('einops', 'permutation'):
                pack, unpack = Rearrange(pixels, patches, mode=mode), Rearrange(patches, pixels, mode=mode)
                torch.testing.assert_close(pack(image), expected, rtol=0, atol=0)
                torch.testing.assert_close(unpack(expected), image, rtol=0, atol=0)

    def test_patch_linear_matches_strided_convolution_and_gradients(self):
        pixels = pixel_grid((12, 8, 1, 1, 1))
        patches, _ = raster((12, 8, 1, 1, 1), (3, 2, 1, 1, 1))
        pack = Rearrange(pixels, patches, mode='einops')
        x = torch.randn(2, 3, 8, 12, dtype=torch.float64, requires_grad=True)
        weight = torch.randn(7, 3, 2, 3, dtype=torch.float64, requires_grad=True)
        bias = torch.randn(7, dtype=torch.float64, requires_grad=True)
        # Patch features use py,px,c; convolution kernels use c,py,px.
        projected_weight = weight.permute(0, 2, 3, 1).flatten(1)
        actual = F.linear(pack(x[:, :, None, None, :, :, None]), projected_weight, bias)
        expected = F.conv2d(x, weight, bias, stride=(2, 3)).flatten(2).transpose(1, 2)
        torch.testing.assert_close(actual, expected)
        upstream = torch.randn_like(actual)
        for got, want in zip(torch.autograd.grad(actual, (x, weight, bias), upstream),
                             torch.autograd.grad(expected, (x, weight, bias), upstream)):
            torch.testing.assert_close(got, want)

    def test_patch_noncontiguous_batches_fullgraph_and_dtype(self):
        pixels = pixel_grid((12, 8, 1, 1, 1), batch='...')
        patches, _ = raster((12, 8, 1, 1, 1), (3, 2, 1, 1, 1),
                            tile_shape_tokens=(2, 2, 1, 1), order='xytzw', batch='...')
        x = torch.randn(2, 3, 4, 1, 1, 12, 8, 1, dtype=torch.float64).transpose(-2, -3).requires_grad_()
        for mode in ('einops', 'permutation'):
            pack, unpack = Rearrange(pixels, patches, mode=mode), Rearrange(patches, pixels, mode=mode)
            self.assertEqual(pack(x).shape, (2, 3, 16, 24))
            owner = nn.Sequential(pack, nn.SiLU(), unpack).bfloat16()
            compiled = torch.compile(owner, fullgraph=True, backend='aot_eager')
            actual, expected = compiled(x), F.silu(x)
            torch.testing.assert_close(actual, expected)
            upstream = torch.randn_like(x)
            torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                                       torch.autograd.grad(expected, x, upstream)[0])
            for dtype in (torch.int64, torch.bfloat16, torch.float32):
                value = x.detach().to(dtype)
                torch.testing.assert_close(unpack(pack(value)), value, rtol=0, atol=0)

    def test_registered_transform_ownership_and_fullgraph(self):
        shape = (4, 6, 1, 1, 2)
        src = raster(shape)[1]
        dst = raster(shape, tile_shape_tokens=(2, 3, 1, 1))[1]
        owner = nn.Sequential(Rearrange(src, dst))
        indices = owner[0].indices
        owner.double()
        self.assertEqual(indices.dtype, torch.int64)
        self.assertEqual(dict(owner.state_dict()), {})
        self.assertIs(dict(owner.named_buffers())['0.indices'], indices)
        compiled = torch.compile(owner, backend='aot_eager', fullgraph=True)
        x = torch.randn(2, prod(shape), 5, requires_grad=True)
        expected = x.index_select(-2, reference_stream(shape, (2, 3, 1, 1)))
        with patch('little_engine_core.canvas.rearrange.build_permutation', side_effect=AssertionError):
            actual = compiled(x)
        torch.testing.assert_close(actual, expected)
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                                   torch.autograd.grad(expected, x, upstream)[0])
        owner.to('meta')
        self.assertEqual(owner[0].indices.device.type, 'meta')


if __name__ == '__main__':
    unittest.main()
