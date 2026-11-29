# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical correspondence, reference execution, and generated permutations."""

import re
from math import prod
from pathlib import Path
import unittest
from unittest.mock import patch

from einops import rearrange as einops_rearrange
import torch

from little_engine_core.canvas import Canvas, TensorLayout, Rearrange, build_permutation
from layout_reference import reference_stream


class CanvasTests(unittest.TestCase):
    def canvas(self, expression, **lengths):
        return Canvas(expression, dict(x=4, y=6, z=1, t=1, w=2) | lengths)

    def test_nullable_and_self_contained_specs(self):
        sizes = dict(x=4, y=6, z=1, t=1, w=2)
        geometry = Canvas(axes_lengths=sizes)
        sizes['x'] = 999
        self.assertEqual(geometry.canonical_shape, (1, 1, 6, 4, 2))
        for operation in (lambda: geometry.tensor_shape(), lambda: geometry.rhs,
                          lambda: TensorLayout(geometry), lambda: Rearrange(geometry, geometry)):
            with self.assertRaisesRegex(ValueError, 'geometry-only'):
                operation()
        src = self.canvas('b c () () y x w -> b (y x w) c')
        other = self.canvas(' b c () () y x w -> b ( y x w ) c ')
        self.assertEqual(src, other)
        self.assertEqual(hash(src), hash(other))
        self.assertEqual(src.tensor_shape(batch_size=2, c=3), (2, 48, 3))
        for missing in 'xyztw':
            sizes = dict(src.axes_lengths)
            del sizes[missing]
            with self.assertRaises(ValueError):
                Canvas(axes_lengths=sizes)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                Canvas(axes_lengths=dict(src.axes_lengths) | {'x': bad})

    def test_expression_validation(self):
        invalid = (
            'b c y x w', 'b c y x w -> b (y x w) c',
            'b c () () y x w -> b (y x w) c -> b c',
            'b c () () y x w -> b (y x w) c c',
            'b c () () y x w -> b (y x) c',
            'b c () () y x w -> b (y x w) c q',
            'b c () () x y w -> b (y x w) c',
            '... c () () y x w -> ( ... y ) x w c',
            '... c () () y x w -> (y x w) c',
            'b c () () (rows dy) x w -> b (rows x w) (dy c)',
        )
        for expression in invalid:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                self.canvas(expression)
        with self.assertRaises(ValueError):
            self.canvas('b c () () y x w -> b (y x w) c', b=2)
        with self.assertRaises(NotImplementedError):
            self.canvas('b c () () y x w -> b {y x w} c')
        # Factor names need not match canonical coordinate labels.
        arbitrary = Canvas('n features () () rows cols slices -> n (rows cols slices) features',
                           dict(x=3, y=2, z=1, t=1, w=1, rows=2, cols=3, slices=1))
        self.assertEqual(arbitrary.tensor_shape(batch_size=4, features=3), (4, 6, 3))

    def test_pair_validation_before_permutation(self):
        src = self.canvas('b c () () y x w -> b (y x w) c')
        same_count = self.canvas('b c () () y x w -> b (y x w) c', x=6, y=4)
        with self.assertRaisesRegex(ValueError, 'canonical'):
            Rearrange(src, same_count)
        leading = self.canvas('... c () () y x w -> ... (y x w) c')
        with self.assertRaisesRegex(ValueError, 'batch'):
            Rearrange(src, leading)
        with self.assertRaises(TypeError):
            Rearrange(src, object())
        with self.assertRaises(ValueError):
            Rearrange(src, src, mode='optimized')

    def test_literal_reference_path_builds_buffer(self):
        src = self.canvas('b c () () y x w -> b (y x w) c')
        dst = self.canvas('n c () () y x w -> n (w x y) c')
        with patch('little_engine_core.canvas.rearrange.rearrange', wraps=einops_rearrange) as call:
            indices = build_permutation(src, dst)
            self.assertEqual(call.call_count, 2)
            self.assertEqual(call.call_args_list[0].args[1], f'{src.rhs} -> {src.lhs}')
            self.assertEqual(call.call_args_list[1].args[1], dst.expression)
        self.assertEqual(indices.dtype, torch.int64)
        self.assertEqual(indices.numel(), 48)
        x = torch.arange(2 * 144).reshape(2, 48, 3)
        direct = Rearrange(src, dst, mode='einops')
        with patch('little_engine_core.canvas.rearrange.rearrange', wraps=einops_rearrange) as call:
            expected = direct(x)
            self.assertEqual(call.call_count, 2)
        torch.testing.assert_close(x.index_select(1, indices), expected)
        module = Rearrange(src, dst)
        self.assertEqual(module.state_dict(), {})
        self.assertIsNone(direct.indices)
        module.to(dtype=torch.float64)
        self.assertEqual(module.indices.dtype, torch.int64)

    def test_patch_repacking_arbitrary_names(self):
        sizes = dict(x=8, y=6, z=1, t=1, w=1)
        image = Canvas('... c t z y x w -> ... c t z y x w', sizes)
        packed = Canvas('... c () () (rows dy) (cols dx) () -> ... (rows cols) (dy dx c)',
                        sizes | dict(rows=2, dy=3, cols=4, dx=2))
        conv = Canvas('... features () () (v j) (u i) () -> ... (j i features) v u',
                      sizes | dict(v=2, j=3, u=4, i=2))
        other = Canvas('... c () () (gy iy) (gx ix) () -> ... (gx gy) (ix iy c)',
                       sizes | dict(gy=3, iy=2, gx=2, ix=4))
        x = torch.arange(2 * 3 * 6 * 8).reshape(2, 3, 1, 1, 6, 8, 1)
        expected = x.reshape(2, 3, 2, 3, 4, 2).permute(0, 2, 4, 3, 5, 1).reshape(2, 8, 18)
        for mode in ('permutation', 'einops'):
            actual = Rearrange(image, packed, mode=mode)(x)
            torch.testing.assert_close(actual, expected)
            grid = Rearrange(packed, conv, mode=mode)(actual)
            torch.testing.assert_close(grid, expected.transpose(1, 2).reshape(2, 18, 2, 4))
            restored = Rearrange(conv, image, mode=mode)(grid)
            torch.testing.assert_close(restored, x)
            repacked = Rearrange(packed, other, mode=mode)(actual)
            torch.testing.assert_close(Rearrange(other, image, mode=mode)(repacked), x)

    def test_raster_against_coordinates_with_all_axes_and_gradients(self):
        shape = (4, 6, 2, 4, 3)
        sizes = dict(zip('xyztw', shape))
        src = Canvas('... c t z y x w -> ... (t z y x w) c', sizes)
        dst = Canvas('... c (frames it) (depth iz) (rows iy) (cols ix) w -> '
                     '... (w frames depth rows cols it iz iy ix) c',
                     sizes | dict(frames=2, it=2, depth=1, iz=2, rows=2, iy=3, cols=2, ix=2))
        x = torch.randn(2, 5, prod(shape), dtype=torch.float64).transpose(1, 2).requires_grad_()
        expected = x.index_select(-2, reference_stream(shape, (2, 3, 2, 2), 'wtzyx'))
        for mode in ('permutation', 'einops'):
            actual = Rearrange(src, dst, mode=mode)(x)
            torch.testing.assert_close(actual, expected)
            upstream = torch.randn_like(actual)
            grad, = torch.autograd.grad(actual, x, upstream, retain_graph=True)
            reference, = torch.autograd.grad(expected, x, upstream, retain_graph=True)
            torch.testing.assert_close(grad, reference)

    def test_batches_folded_batches_and_empty_batches(self):
        for prefix in ('...', 'b', '... b'):
            src = self.canvas(f'{prefix} c () () y x w -> {prefix} (y x w) c')
            dst_prefix = prefix.replace('b', 'samples')
            rhs = (f'{dst_prefix} w c y x' if prefix == '...' else
                   ('... ' if prefix.startswith('...') else '') + '(samples w) c y x')
            dst = self.canvas(f'{dst_prefix} c () () y x w -> {rhs}')
            batch_shapes = ((), (2,), (2, 3), (2, 0)) if prefix == '...' else ((2,), (0,))
            if prefix == '... b':
                batch_shapes = ((2,), (2, 3, 4), (2, 0, 3), (2, 0))
            for batch_shape in batch_shapes:
                x = torch.randn(*batch_shape, 48, 3, requires_grad=True)
                for mode in ('permutation', 'einops'):
                    with self.subTest(prefix=prefix, batch_shape=batch_shape, mode=mode):
                        actual = Rearrange(src, dst, mode=mode)(x)
                        restored = Rearrange(dst, src, mode=mode)(actual)
                        torch.testing.assert_close(restored, x)
                        gradient, = torch.autograd.grad(restored.sum(), x)
                        torch.testing.assert_close(gradient, torch.ones_like(x))
        src = self.canvas('... c () () y x w -> ... (y x w) c')
        self.assertEqual(src.tensor_shape(batch_shape=(2, 0), c=3), (2, 0, 48, 3))

    def test_storage_and_variable_payload_convolution(self):
        def specs():
            sizes = dict(x=4, y=6, z=1, t=1, w=1)
            src = Canvas('... c () () y x () -> ... (y x) c', sizes)
            work = Canvas('... c () () y x () -> ... c y x', sizes)
            storage = Canvas('... c () () y x () -> ... y x c', sizes)
            return src, work, TensorLayout(work, storage)
        src, work, layout = specs()
        out, out_work, out_layout = src, work, layout
        x = torch.randn(2, 24, 5, dtype=torch.float64, requires_grad=True)
        layer = torch.nn.Conv2d(5, 7, 3, padding=1).double()
        outputs = []
        for mode in ('permutation', 'einops'):
            a = Rearrange(src, layout, mode=mode)(x)
            b = Rearrange(src, work, mode=mode)(x)
            torch.testing.assert_close(a, b)
            self.assertTrue(a.is_contiguous(memory_format=torch.channels_last))
            self.assertEqual(a.stride(), layout.working_strides(batch_shape=(2,), c=5))
            outputs.append(Rearrange(out_layout, out, mode=mode)(layer(a)))
        torch.testing.assert_close(*outputs)
        grads = [torch.autograd.grad(y.square().sum(), (x, layer.weight), retain_graph=True) for y in outputs]
        for left, right in zip(*grads):
            torch.testing.assert_close(left, right)
        self.assertEqual(Rearrange(src, work)(torch.randn(2, 24, 7)).shape, (2, 7, 6, 4))
        self.assertEqual(src, out)
        self.assertIsNone(TensorLayout(work).storage)

    def test_storage_3d_aliases_folded_and_empty_batches(self):
        sizes = dict(x=4, y=2, z=2, t=1, w=2)
        src = Canvas('... b c () z y x w -> ... b (z y x w) c', sizes)
        work = Canvas('... b c () z y x w -> ... (b w) c z y x', sizes)
        storage = Canvas('... n features () depth rows cols slices -> ... n slices depth rows cols features',
                         sizes | dict(depth=2, rows=2, cols=4, slices=2))
        layout = TensorLayout(work, storage)
        for leading, batch in (((), 1), ((), 3), ((2, 3), 2), ((2, 0), 3), ((), 0)):
            x = torch.randn(*leading, batch, 32, 3, dtype=torch.float64, requires_grad=True)
            for mode in ('permutation', 'einops'):
                module = Rearrange(src, layout, mode=mode)
                result = module(x)
                self.assertEqual(result.stride(), layout.working_strides(batch_size=batch, batch_shape=leading, c=3))
                if not leading:
                    self.assertTrue(result.is_contiguous(memory_format=torch.channels_last_3d))
                torch.testing.assert_close(result, Rearrange(src, work, mode=mode)(x))
                # A non-preferred source storage is accepted, including offset views.
                restored = Rearrange(layout, src, mode=mode)(result.contiguous())
                torch.testing.assert_close(restored, x)
                grad, = torch.autograd.grad(restored.sum(), x)
                torch.testing.assert_close(grad, torch.ones_like(x))

    def test_storage_rejects_non_affine_and_incompatible_groups(self):
        sizes = dict(x=4, y=2, z=1, t=1, w=1)
        work = Canvas('... c () () y x () -> ... (y x) c', sizes)
        transposed = Canvas('... c () () y x () -> ... x y c', sizes)
        with self.assertRaisesRegex(ValueError, 'storage strides'):
            TensorLayout(work, transposed)
        tiled = Canvas('... c () () y (a i) () -> ... y i a c', sizes | dict(a=2, i=2))
        with self.assertRaisesRegex(ValueError, 'strided view'):
            TensorLayout(work, tiled)
        # Batch size one cannot hide an incompatible fold.
        work = Canvas('b c () () y x () -> (b y) c x', sizes)
        storage = Canvas('b c () () y x () -> y b x c', sizes)
        with self.assertRaises(ValueError):
            TensorLayout(work, storage)

    def test_storage_tiled_identity_and_different_factorizations(self):
        sizes = dict(x=6, y=2, z=1, t=1, w=1)
        tiled = Canvas('... c () () y (outer inner) () -> ... (y inner outer) c',
                       sizes | dict(outer=2, inner=3))
        x = torch.randn(2, 12, 3, dtype=torch.float64, requires_grad=True)
        layout = TensorLayout(tiled, tiled)
        for mode in ('permutation', 'einops'):
            result = Rearrange(tiled, layout, mode=mode)(x)
            torch.testing.assert_close(result, x)
            self.assertTrue(result.is_contiguous())
        # Unlike intermediate canonical tensors, the final view may be valid
        # even when the two canvases use different decompositions of one axis.
        work = Canvas('... c () () y (a i) () -> ... c y a i', sizes | dict(a=3, i=2))
        storage = Canvas('... c () () y (u j) () -> ... y u j c', sizes | dict(u=2, j=3))
        layout = TensorLayout(work, storage)
        for mode in ('permutation', 'einops'):
            expected = Rearrange(tiled, work, mode=mode)(x)
            actual = Rearrange(tiled, layout, mode=mode)(x)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(actual.stride(), layout.working_strides(batch_shape=(2,), c=3))
            grad, = torch.autograd.grad(actual.sum(), x)
            torch.testing.assert_close(grad, torch.ones_like(x))

    def test_storage_batch_interleaved_and_offset_input(self):
        sizes = dict(x=4, y=2, z=1, t=1, w=1)
        src = Canvas('b c () () y x () -> b (y x) c', sizes)
        work = Canvas('b c () () y x () -> y (b x) c', sizes)
        storage = Canvas('b c () () y x () -> y b x c', sizes)
        layout = TensorLayout(work, storage)
        for batch in (0, 1, 2, 5):
            x = torch.randn(batch + 1, 8, 3)[1:]
            for mode in ('permutation', 'einops'):
                result = Rearrange(src, layout, mode=mode)(x)
                torch.testing.assert_close(result, x.reshape(batch, 2, 4, 3).permute(1, 0, 2, 3).reshape(2, batch * 4, 3))
                self.assertEqual(result.stride(), layout.working_strides(batch_size=batch, c=3))

    def test_singleton_scalar_and_runtime_shape_errors(self):
        sizes = dict.fromkeys('xyztw', 1)
        src = Canvas('... c () () () () () -> ... c', sizes)
        dst = Canvas('... c () () () () () -> ... () c ()', sizes)
        for mode in ('permutation', 'einops'):
            x = torch.tensor([4.])
            self.assertEqual(Rearrange(src, dst, mode=mode)(x).shape, (1, 1, 1))
            torch.testing.assert_close(Rearrange(dst, src, mode=mode)(torch.ones(2, 0, 1, 3, 1)), torch.ones(2, 0, 3))
        src = self.canvas('b c () () y x w -> b (y x w) c')
        for shape in ((48, 3), (2, 47, 3), (2, 48, 0)):
            for mode in ('permutation', 'einops'):
                with self.assertRaises(ValueError):
                    Rearrange(src, src, mode=mode)(torch.empty(*shape))

    def test_reuses_geometry_indices_across_payload_widths(self):
        from little_engine_core.canvas import raster
        shape = (8, 6, 1, 1, 1)
        source = raster(shape)[0]
        target = raster(shape, tile_shape_tokens=(4, 3, 1, 1))[0]
        module = Rearrange(source, target)
        indices = module.indices
        self.assertEqual(indices.numel(), 48)
        for width in (1, 3, 64):
            # Noncontiguous payload rows exercise the direct token gather too.
            x = torch.randn(2, width, 48, dtype=torch.float64).transpose(1, 2).requires_grad_()
            expected = x.index_select(-2, reference_stream(shape, (4, 3, 1, 1)))
            actual = module(x)
            torch.testing.assert_close(actual, expected)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                                       torch.autograd.grad(expected, x, upstream)[0])
            self.assertIs(module.indices, indices)
            self.assertTrue(actual.is_contiguous())

    def test_reuses_packing_and_storage_with_dynamic_payload(self):
        from little_engine_core.canvas import pixel_grid, raster, conv_grid
        shape, patch_shape = (8, 6, 1, 1, 1), (2, 3, 1, 1, 1)
        image = pixel_grid(shape)
        packed = raster(shape, patch_shape)[0]
        grid = conv_grid(shape, patch_shape, axes='yx')
        for mode in ('permutation', 'einops'):
            pack = Rearrange(image, packed, mode=mode)
            to_grid = Rearrange(packed, grid, mode=mode)
            restore = Rearrange(grid, image, mode=mode)
            for width in (1, 3, 7):
                for batch in (0, 2):
                    x = torch.randn(batch, width, 1, 1, 6, 8, 1, requires_grad=True)
                    patches = pack(x)
                    expected = x.reshape(batch, width, 2, 3, 4, 2).permute(0, 2, 4, 3, 5, 1).reshape(batch, 8, 6 * width)
                    torch.testing.assert_close(patches, expected)
                    result = to_grid(patches)
                    self.assertEqual(result.stride(), grid.working_strides(batch_size=batch, c=width))
                    reconstructed = restore(result)
                    torch.testing.assert_close(reconstructed, x)
                    torch.testing.assert_close(torch.autograd.grad(reconstructed.sum(), x)[0], torch.ones_like(x))

    def test_unbound_payload_contract(self):
        sizes = dict(x=4, y=2, z=1, t=1, w=1)
        with self.assertRaisesRegex(ValueError, 'payload must be unbound'):
            Canvas('b c () () y x () -> b (y x) c', sizes | dict(c=3))
        with self.assertRaisesRegex(ValueError, 'separate RHS'):
            Canvas('b c () () y x () -> (b c) y x', sizes)
        # At width one these layouts appear compatible; symbolic strides must
        # still reject them for a general payload extent.
        work = Canvas('b c () () y x () -> b (y c) x', sizes)
        storage = Canvas('b c () () y x () -> b c y x', sizes)
        with self.assertRaises(ValueError):
            TensorLayout(work, storage)

    def test_contract_cpu_examples(self):
        document = Path(__file__).resolve().parents[1] / 'src/little_engine_core/canvas/CONTRACT.md'
        namespace = dict(Canvas=Canvas, TensorLayout=TensorLayout, Rearrange=Rearrange)
        for block in re.findall(r'```python\n(.*?)```', document.read_text(), re.S):
            if 'if torch.cuda.is_available()' not in block:
                exec(compile(block, str(document), 'exec'), namespace)


if __name__ == '__main__':
    unittest.main()
