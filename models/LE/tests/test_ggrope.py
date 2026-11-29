# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raster-bound rotary frequencies, grouped heads, and compilation."""

from itertools import permutations
import math
import re
import unittest

import torch
from little_engine_core.position import GGRoPE
from little_engine_core.canvas import raster
from layout_reference import reference_coordinates


def coordinates_in_storage_order(layout):
    """Independent enumeration for the named factors of factory token layouts."""
    lengths = dict(layout.working.axes_lengths)
    shape = tuple(lengths[a] for a in 'xyztw')
    tile = tuple(lengths['i' + a] for a in 'xyzt')
    order = ''.join(re.findall(r'g([xyztw])', layout.working.rhs))
    return reference_coordinates(shape, tile, order).double()


def reference(model, value, spec):
    coords = coordinates_in_storage_order(spec)
    coords = coords[:, ['xyztw'.index(axis) for axis in model.axes]]
    phase = torch.einsum('lp,sfp->slf', coords, model.frequency_vectors.double())
    phase = phase.repeat_interleave(value.shape[-3] // model.n_sets, dim=0)
    real, imag = value.double().chunk(2, dim=-1)
    rotated = torch.complex(real, imag) * torch.polar(torch.ones_like(phase), phase)
    return torch.cat((rotated.real, rotated.imag), dim=-1).to(value.dtype)


class GGRoPETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)

    def test_every_raster_order_against_enumerated_coordinates(self):
        vectors = torch.randn(2, 4, 3, dtype=torch.float64)
        canvas = (4, 2, 2, 2, 2)
        value = torch.randn(2, math.prod(canvas), 2, 8, dtype=torch.float64).transpose(1, 2)
        for order in permutations('xyztw'):
            for tile in ((2, 1, 2, 1), (1, 2, 1, 2)):
                spec = raster(canvas, tile_shape_tokens=tile, order=''.join(order))[1]
                model = GGRoPE(vectors, axes='xtw', canvas=spec)
                torch.testing.assert_close(model(value), reference(model, value, spec))

    def test_checkpoint_and_new_canvas_preserve_coordinate_scale(self):
        small = raster((3, 1, 1, 1, 1))[1]
        large = raster((5, 2, 2, 2, 2), tile_shape_tokens=(1, 2, 1, 2), order='wxyzt')[1]
        vectors = torch.randn(1, 3, 1, dtype=torch.float64)
        model = GGRoPE(vectors, axes='x', canvas=small)
        vectors.zero_()
        self.assertGreater(model.frequency_vectors.abs().sum().item(), 0)
        self.assertEqual(list(model.parameters()), [])
        self.assertEqual(set(model.state_dict()), {'frequency_vectors'})
        other = GGRoPE(torch.zeros_like(vectors), axes='x', canvas=large)
        other.load_state_dict(model.state_dict())
        vector = torch.randn(6, dtype=torch.float64)
        baseline = model(vector.expand(1, small.working_tensor_shape()[-2], 6))
        actual = other(vector.expand(1, large.working_tensor_shape()[-2], 6))
        xs = coordinates_in_storage_order(large)[:, 0].long()
        torch.testing.assert_close(actual[:, xs < 3], baseline[:, xs[xs < 3]])

    def test_rotation_invariants_and_grouped_heads(self):
        spec = raster((6, 1, 1, 1, 1))[1]
        vectors = torch.randn(2, 4, 1, dtype=torch.float64)
        vectors[:, :2] = 0
        model = GGRoPE(vectors, canvas=spec, axes='x')
        q = torch.randn(2, 1, 8, dtype=torch.float64).expand(2, 6, 8)
        k = torch.randn_like(q[:, :1]).expand_as(q)
        rq, rk = model(q), model(k)
        torch.testing.assert_close(rq.norm(dim=-1), q.norm(dim=-1))
        torch.testing.assert_close((rq * rk).sum(-1), (q * k).sum(-1))
        torch.testing.assert_close((rq[:, 0] * rk[:, 2]).sum(-1),
                                   (rq[:, 3] * rk[:, 5]).sum(-1))
        torch.testing.assert_close(rq[..., [0, 1, 4, 5]], q[..., [0, 1, 4, 5]], rtol=0, atol=0)
        for group in (2, 3):
            grouped = k.repeat_interleave(group, dim=-3)
            torch.testing.assert_close(model(grouped), model(k).repeat_interleave(group, dim=-3))
            torch.testing.assert_close(model(grouped), reference(model, grouped, spec))

    def test_fullgraph_gradients_without_preparation(self):
        for height in (2, 4):
            spec = raster((4, height, 1, 1, 2), tile_shape_tokens=(2, 2, 1, 1), order='wxyzt')[1]
            model = GGRoPE(torch.randn(2, 2, 2, dtype=torch.float64), axes='xy', canvas=spec)
            compiled = torch.compile(model, backend='aot_eager', fullgraph=True)
            x = torch.randn(1, 4, spec.working_tensor_shape()[-2], 4, dtype=torch.float64, requires_grad=True)
            actual, expected = compiled(x), reference(model, x, spec)
            torch.testing.assert_close(actual, expected)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                                       torch.autograd.grad(expected, x, upstream)[0])

    def test_batch_payload_and_mixed_precision(self):
        spec = raster((4, 1, 1, 2, 1), tile_shape_tokens=(2, 1, 1, 2))[1]
        model = GGRoPE(.2 * torch.randn(1, 4, 2), axes='xt', canvas=spec)
        x = torch.randn(2, 3, 4, spec.working_tensor_shape()[-2], 8)
        torch.testing.assert_close(model(x), reference(model, x, spec))
        expected = model(x)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        low = x.bfloat16()
        torch.testing.assert_close(model(low), model(low.float()).bfloat16(), rtol=0, atol=0)

    def test_derived_buffers_load_assign_and_dtype_lifecycle(self):
        from torch import nn
        canvas = raster((4, 2, 1, 1, 1), tile_shape_tokens=(2, 1, 1, 1))[1]
        original = GGRoPE(torch.randn(1, 4, 2), canvas=canvas, axes='xy')
        frequencies = original.frequency_vectors.clone()
        original.bfloat16()
        self.assertEqual(original.cosine.dtype, torch.float32)
        torch.testing.assert_close(original.frequency_vectors, frequencies, rtol=0, atol=0)
        original.double()
        reference_rope = GGRoPE(frequencies.double(), canvas=canvas, axes='xy')
        torch.testing.assert_close(original.cosine, reference_rope.cosine, rtol=0, atol=0)
        owner = nn.Sequential(original)
        for assign in (False, True):
            restored = nn.Sequential(GGRoPE(torch.zeros(1, 4, 2, dtype=torch.float64),
                                           canvas=canvas, axes='xy'))
            restored.load_state_dict(owner.state_dict(), assign=assign)
            torch.testing.assert_close(restored[0].cosine, original.cosine, rtol=0, atol=0)
            self.assertEqual(set(restored.state_dict()), {'0.frequency_vectors'})
        meta = GGRoPE(torch.empty(1, 4, 2, device='meta'), canvas=canvas, axes='xy')
        meta.load_state_dict(original.state_dict(), assign=True)
        torch.testing.assert_close(meta.cosine, original.cosine, rtol=0, atol=0)

    def test_invalid_configuration_and_shapes(self):
        spec = raster((3, 1, 1, 1, 1))[1]
        good = torch.ones(2, 2, 1)
        for vectors, axes, extra in (
            (torch.ones(2, 1), 'x', {}), (torch.ones(1, 2, 2, 1), 'x', {}),
            (torch.ones(2, 2, 2), 'x', {}), (torch.ones(0, 2, 1), 'x', {}),
            (torch.ones(2, 0, 1), 'x', {}), (good.long(), 'x', {}),
            (torch.full_like(good, math.nan), 'x', {}),
            (torch.full_like(good, math.inf), 'x', {}),
            (good, '', {}), (good, 'xx', {}), (good, 'a', {}), (good, ['x'], {}),
            (torch.ones(2, 2, 2), 'yx', {}), (good, 'x', {'dtype': torch.int64}),
        ):
            with self.assertRaises(ValueError):
                GGRoPE(vectors, axes=axes, canvas=spec, **extra)
        with self.assertRaises(TypeError):
            GGRoPE(good, axes='x', canvas=None)
        with self.assertRaises(TypeError):
            GGRoPE(good, axes='x')
        model = GGRoPE(good, axes='x', canvas=spec)
        for shape in ((3, 4), (1, 3, 4), (3, 3, 4), (2, 4, 4), (2, 3, 6), (0, 3, 4)):
            with self.assertRaises(ValueError):
                model(torch.zeros(shape))
        with self.assertRaises(TypeError):
            model(torch.zeros(2, 3, 4, dtype=torch.int64))


if __name__ == '__main__':
    unittest.main()
