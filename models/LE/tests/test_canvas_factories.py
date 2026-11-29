# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Factory coordinate identity and native-kernel layout contracts."""

import unittest
from math import prod
from pathlib import Path
import re

import torch

from little_engine_core.canvas import Rearrange, pixel_grid, raster, conv_grid, canvas_coordinates
from layout_reference import reference_stream, reference_coordinates


class CanvasFactoryTests(unittest.TestCase):
    def test_raster_returns_packing_and_token_layouts(self):
        layout, tokens = raster((224, 224, 1, 1, 1), (16, 16, 1, 1, 1))
        expected = torch.tensor([[x, y, 0, 0, 0] for y in range(14) for x in range(14)])
        torch.testing.assert_close(canvas_coordinates(tokens), expected)
        self.assertEqual(layout.working_tensor_shape(c=3), (1, 196, 768))
        self.assertEqual(tokens.working_tensor_shape(c=384), (1, 196, 384))
        self.assertEqual(tokens.working.canonical_shape, (1, 1, 14, 14, 1))
        shape, patch = (8, 18, 4, 8, 6), (2, 3, 2, 2, 2)
        for order in ('tzyxw', 'wxtzy'):
            for batch in ('b', '...', '... b'):
                _, tokens = raster(shape, patch, tile_shape_tokens=(2, 3, 2, 2),
                                   order=order, batch=batch)
                expected = reference_coordinates((4, 6, 2, 4, 3), (2, 3, 2, 2), order)
                torch.testing.assert_close(canvas_coordinates(tokens), expected)
                self.assertEqual(tokens.working.canonical_shape, (4, 2, 6, 4, 3))
                residual = torch.randn(2, prod((4, 6, 2, 4, 3)), 7)
                if batch != 'b':
                    residual = residual.unsqueeze(0)
                canonical = raster((4, 6, 2, 4, 3), batch=batch)[0]
                actual = Rearrange(tokens, canonical, mode='einops')(residual)
                torch.testing.assert_close(
                    actual, residual.index_select(-2, reference_stream(
                        (4, 6, 2, 4, 3), (2, 3, 2, 2), order).argsort()))
        _, tokens = raster((4, 6, 1, 1, 1), (-1, -1, 1, 1, 1))
        torch.testing.assert_close(canvas_coordinates(tokens), torch.zeros(1, 5, dtype=torch.int64))
        _, tokens = raster((4, 6, 1, 1, 1))
        coords = canvas_coordinates(tokens, device='meta')
        self.assertEqual(coords.device.type, 'meta')
        self.assertEqual(coords.shape, (24, 5))

    def test_raster_does_not_allocate_coordinates(self):
        from unittest.mock import patch
        with patch('torch.arange', side_effect=AssertionError('allocated coordinates')):
            layout = raster((4, 6, 1, 1, 1))[0]
        self.assertEqual(layout.working_tensor_shape(c=7), (1, 24, 7))

    def test_patch_pack_and_image_output(self):
        shape, patch = (8, 12, 1, 1, 1), (2, 3, 1, 1, 1)
        image = pixel_grid(shape)
        packed = raster(shape, patch, tile_shape_tokens=(2, 2, 1, 1))[0]
        x = torch.arange(2 * 3 * 12 * 8).reshape(2, 3, 12, 8)
        expected = x.reshape(2, 3, 4, 3, 4, 2).permute(0, 2, 4, 3, 5, 1).reshape(2, 16, 18)
        x = x.unsqueeze(2).unsqueeze(3).unsqueeze(-1)
        expected = expected.index_select(-2, reference_stream((4, 4, 1, 1, 1), (2, 2, 1, 1)))
        for mode in ('permutation', 'einops'):
            actual = Rearrange(image, packed, mode=mode)(x)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(Rearrange(packed, image, mode=mode)(actual), x)
            # Reuse the same layouts after a decoder changes feature width.
            decoded = torch.randn(2, 16, 30)
            output_patches, output_image = packed, image
            output = Rearrange(output_patches, output_image, mode=mode)(decoded)
            self.assertEqual(output.shape, (2, 5, 1, 1, 12, 8, 1))
            torch.testing.assert_close(Rearrange(output_image, output_patches, mode=mode)(output), decoded)

    def test_five_axis_raster_matches_enumerated_traversal(self):
        shape = (4, 6, 2, 4, 3)
        source = raster(shape)[0]
        x = torch.arange(2 * prod(shape) * 3).reshape(2, prod(shape), 3)
        for order in ('tzyxw', 'wxtzy'):
            tile = (2, 3, 2, 2)
            destination = raster(shape, tile_shape_tokens=tile, order=order)[0]
            expected = x.index_select(-2, reference_stream(shape, tile, order))
            for mode in ('permutation', 'einops'):
                actual = Rearrange(source, destination, mode=mode)(x)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(Rearrange(destination, source, mode=mode)(actual), x)

    def test_all_pixel_axes_patch_order_and_batches(self):
        shape, patch = (4, 2, 2, 2, 4), (2, 1, 1, 2, 2)
        for batch, leading in (('b', (2,)), ('...', (2, 3)), ('... b', (2, 3))):
            image = pixel_grid(shape, batch=batch)
            packed = raster(shape, patch, batch=batch)[0]
            x = torch.arange(prod(leading) * 3 * prod(shape)).reshape(*leading, 3, shape[3], shape[2], shape[1], shape[0], shape[4])
            # Independent coordinate oracle: t,z,y,x,w tokens; pt,pz,py,px,pw,c features.
            prefix = list(range(len(leading)))
            n = len(leading)
            split = x.reshape(*leading, 3, 1, 2, 2, 1, 2, 1, 2, 2, 2, 2)
            expected = split.permute(*prefix, n+1, n+3, n+5, n+7, n+9,
                                     n+2, n+4, n+6, n+8, n+10, n)
            expected = expected.reshape(*leading, 16, 24)
            for mode in ('permutation', 'einops'):
                actual = Rearrange(image, packed, mode=mode)(x)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(Rearrange(packed, image, mode=mode)(actual), x)
        whole = raster((4, 6, 1, 1, 1), (-1, -1, 1, 1, 1))[0]
        self.assertEqual(whole.working_tensor_shape(batch_size=2, c=3), (2, 1, 72))

    def test_convolution_shapes_values_storage_and_gradients(self):
        shape, patch = (8, 6, 2, 2, 3), (2, 2, 1, 1, 1)
        token_shape = (4, 3, 2, 2, 3)
        source = raster(shape, patch)[0]
        output_source = source
        for axes, layer_type, memory_format in (
            ('x', torch.nn.Conv1d, torch.contiguous_format),
            ('yx', torch.nn.Conv2d, torch.channels_last),
            ('tyx', torch.nn.Conv3d, torch.channels_last_3d),
        ):
            grid = conv_grid(shape, patch, axes=axes)
            contiguous = conv_grid(shape, patch, axes=axes, memory_format='contiguous')
            folded = ''.join(a for a in 'tzyxw' if a not in axes)
            dims = dict(zip('xyztw', token_shape))
            output_grid, output_contiguous = grid, contiguous
            layer = layer_type(20, 28, kernel_size=1).double()
            x = torch.randn(2, prod(token_shape), 20, dtype=torch.float64, requires_grad=True)
            canonical = x.reshape(2, *(dims[a] for a in 'tzyxw'), 20)
            perm = [0] + [1 + 'tzyxw'.index(a) for a in folded] + [6]
            perm += [1 + 'tzyxw'.index(a) for a in axes]
            expected = canonical.permute(perm).reshape(
                2 * prod(dims[a] for a in folded), 20, *(dims[a] for a in axes))
            for mode in ('permutation', 'einops'):
                actual = Rearrange(source, grid, mode=mode)(x)
                torch.testing.assert_close(actual, expected)
                self.assertTrue(actual.is_contiguous(memory_format=memory_format))
                plain = Rearrange(source, contiguous, mode=mode)(x)
                self.assertTrue(plain.is_contiguous())
                output = Rearrange(output_grid, output_source, mode=mode)(layer(actual))
                reference = Rearrange(output_contiguous, output_source, mode=mode)(layer(plain))
                self.assertEqual(output.shape, (2, prod(token_shape), 28))
                torch.testing.assert_close(output, reference)
                grad, = torch.autograd.grad(output.square().sum(), x, retain_graph=True)
                ref_grad, = torch.autograd.grad(reference.square().sum(), x, retain_graph=True)
                torch.testing.assert_close(grad, ref_grad)

    def test_singletons_and_invalid_options(self):
        shape = (4, 1, 1, 1, 1)
        self.assertEqual(pixel_grid(shape).working_tensor_shape(c=3), (1, 3, 1, 1, 1, 4, 1))
        self.assertEqual(conv_grid(shape, axes='yx').working_tensor_shape(c=3), (1, 3, 1, 4))
        invalid = [
            lambda: pixel_grid((4, 1)),
            lambda: raster(shape, (3, 1, 1, 1, 1))[0],
            lambda: conv_grid(shape, axes='xx'),
            lambda: pixel_grid(shape, batch='q'),
            lambda: conv_grid(shape, axes='xyzt'),
            lambda: conv_grid(shape, axes=''),
            lambda: conv_grid(shape, axes='x', memory_format='unknown'),
            lambda: raster(shape, order='xy')[0],
            lambda: raster(shape, tile_shape_tokens=(3, 1, 1, 1))[0],
            lambda: raster(shape, tile_shape_tokens=(True, 1, 1, 1))[0],
            lambda: raster(shape, tile_shape_tokens=(1, 1, 1, 1, 1))[0],
        ]
        for call in invalid:
            with self.assertRaises(ValueError):
                call()
        with self.assertRaises(TypeError):
            conv_grid(shape)
        with self.assertRaises(TypeError):
            pixel_grid(shape, axes='yx')
        with self.assertRaises(TypeError):
            raster(shape, pack_patches=True)[0]

    def test_readme_hybrid_sketch(self):
        path = Path(__file__).resolve().parents[1] / 'src/little_engine_core/canvas/README.md'
        namespace = {}
        for block in re.findall(r'```python\n(.*?)```', path.read_text(), re.S):
            exec(compile(block, str(path), 'exec'), namespace)
        model = namespace['HybridImageModel']()
        model.conv = torch.nn.Conv2d(3, 64, 3, padding=1)
        model.attention = torch.nn.Identity()
        model.decode = torch.nn.Linear(64, 3)
        x = torch.randn(2, 3, 48, 64, requires_grad=True)
        result = model(x)
        self.assertEqual(result.shape, x.shape)
        gradient, = torch.autograd.grad(result.square().sum(), x)
        self.assertTrue(torch.isfinite(gradient).all())



if __name__ == '__main__':
    unittest.main()
