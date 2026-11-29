# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerics, layout, locality, and autograd for RMS and local centering."""

import itertools
import math
import unittest

import torch

from little_engine_core.norm import UnitRMSNorm, LocalMeanCenter


def assert_matches_with_gradients(actual_fn, expected_fn, x):
    actual, expected = actual_fn(x), expected_fn(x)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                               torch.autograd.grad(expected, x, upstream)[0])


class UnitRMSNormTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def test_unit_rms_without_parameters(self):
        x = (5 * torch.randn(3, 4, 16, dtype=torch.float64) + 2).requires_grad_()
        model = UnitRMSNorm()
        y = model(x)
        torch.testing.assert_close(y.square().mean(-1), torch.ones(3, 4, dtype=torch.float64))
        assert_matches_with_gradients(
            model, lambda v: v / v.square().mean(-1, keepdim=True).sqrt(), x)
        damped = UnitRMSNorm(eps=0.5)
        torch.testing.assert_close(damped(x), x / (x.square().mean(-1, keepdim=True) + 0.5).sqrt())
        self.assertEqual((model.eps, damped.eps), (None, 0.5))
        self.assertEqual(list(model.parameters()) + list(model.buffers()), [])
        half = torch.randn(2, 8, dtype=torch.bfloat16)
        self.assertEqual(model(half).dtype, torch.bfloat16)

    def test_invalid_configuration(self):
        with self.assertRaises(TypeError):
            UnitRMSNorm(768)
        for eps in (0, -1e-6, math.nan, math.inf, True, '1e-6'):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                UnitRMSNorm(eps=eps)


def reference_center(x, kernel, stride):
    cells = []
    for position in itertools.product(*(range(n) for n in x.shape[2:])):
        starts = tuple((p // s) * s - (k - s) // 2 for p, k, s in zip(position, kernel, stride))
        slices = tuple(slice(max(0, start), min(n, start + k))
                       for start, k, n in zip(starts, kernel, x.shape[2:]))
        mean = x[(slice(None), slice(None), *slices)].mean(tuple(range(2, x.ndim)))
        cells.append(x[(slice(None), slice(None), *position)] - mean)
    return torch.stack(cells, -1).reshape(x.shape)


class LocalMeanCenterTests(unittest.TestCase):
    def test_values_gradients_boundaries_and_storage(self):
        for shape, kernel, stride in (
            ((2, 3, 4, 5), (3, 7), (1, 1)),
            ((1, 4, 5, 7), (4, 3), (4, 3)),
            ((1, 2, 5, 6), (5, 3), (2, 2)),
            ((1, 3, 2, 4, 5), (3, 3, 7), (1, 1, 1)),
            ((1, 2, 3, 5, 7), (2, 4, 3), (2, 4, 3)),
        ):
            fmt = torch.channels_last if len(shape) == 4 else torch.channels_last_3d
            for memory_format in (torch.contiguous_format, fmt):
                for backend in ('avgpool', 'conv'):
                    with self.subTest(shape=shape, stride=stride, backend=backend, format=memory_format):
                        x = torch.randn(shape, dtype=torch.float64).contiguous(memory_format=memory_format).requires_grad_()
                        model = LocalMeanCenter(kernel, stride=stride, backend=backend)
                        assert_matches_with_gradients(model, lambda v: reference_center(v, kernel, stride), x)
                        self.assertTrue(model(x).is_contiguous(memory_format=memory_format))
                        self.assertEqual(list(model.parameters()) + list(model.buffers()), [])
                        self.assertEqual(model(x[:0]).shape, x[:0].shape)

    def test_partition_means_and_locality(self):
        for backend in ('avgpool', 'conv'):
            x = torch.randn(1, 2, 6, 8)
            model = LocalMeanCenter((3, 4), stride=(3, 4), backend=backend)
            y = model(x).reshape(1, 2, 2, 3, 2, 4)
            torch.testing.assert_close(y.mean((3, 5)), torch.zeros(1, 2, 2, 2), atol=1e-6, rtol=0)
            local = LocalMeanCenter((3, 3), backend=backend)
            a = torch.randn(1, 2, 6, 8)
            b = torch.randn(1, 2, 10, 12) * 1e6
            b[:, :, :6, :8] = a
            torch.testing.assert_close(local(a)[:, :, :5, :7], local(b)[:, :, :5, :7])

    def test_dtype_dynamic_channels_and_noncontiguous(self):
        for backend in ('avgpool', 'conv'):
            model = LocalMeanCenter((3, 3), stride=2, backend=backend)
            for channels in (1, 3, 7):
                x = torch.randn(2, channels, 5, 7).transpose(-1, -2)
                for dtype in (torch.float32, torch.bfloat16):
                    value = x.to(dtype)
                    expected = reference_center(value.float(), (3, 3), (2, 2)).to(dtype)
                    torch.testing.assert_close(model(value), expected, atol=.02 if dtype == torch.bfloat16 else 1e-6, rtol=.01 if dtype == torch.bfloat16 else 1e-5)

    def test_fullgraph(self):
        for rank in (2, 3):
            for backend in ('avgpool', 'conv'):
                model = LocalMeanCenter((3,) * rank, stride=2, backend=backend)
                compiled = torch.compile(model, backend='aot_eager', fullgraph=True)
                for channels in (2, 4):
                    x = torch.randn((1, channels, *((4,) * rank)), requires_grad=True)
                    assert_matches_with_gradients(compiled, model, x)

    def test_invalid(self):
        for kernel, opts in ((3, {}), ((3,), {}), ((True, 3), {}), ((0, 3), {}),
                             ((3, 3), {'stride': 0}), ((3, 3), {'stride': 4}),
                             ((3, 3), {'stride': (1,)}), ((3, 3), {'backend': 'bad'})):
            with self.assertRaises(ValueError):
                LocalMeanCenter(kernel, **opts)
        model = LocalMeanCenter((3, 3))
        for x in (torch.randn(2, 3, 4), torch.randn(2, 0, 4, 5)):
            with self.assertRaises(ValueError):
                model(x)
        with self.assertRaises(TypeError):
            model(torch.ones(1, 2, 3, 4, dtype=torch.int64))


if __name__ == '__main__':
    unittest.main()
