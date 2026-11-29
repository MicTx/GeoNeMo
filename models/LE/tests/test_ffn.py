# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feed-forward numerics, initialization, parameter declarations, and compilation."""

import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from little_engine_core.ffn import MLP, ReLUSquaredMLP, SwiGLU
from little_engine_core.params import Projection, collect_metadata, resolved


def reference(model, x):
    if isinstance(model, SwiGLU):
        hidden = (x @ model.W_linear.T) * F.silu(x @ model.W_gate.T)
    elif isinstance(model, ReLUSquaredMLP):
        hidden = F.relu(x @ model.W_up.T) ** 2
    elif isinstance(model.act, nn.GELU):
        hidden = F.gelu(x @ model.W_up.T)
    else:
        hidden = F.silu(x @ model.W_up.T)
    return hidden @ model.W_down.T


def variants(d_in, d_out, **kwargs):
    return {
        'mlp': MLP(d_in, d_out, **kwargs),
        'mlp_gelu': MLP(d_in, d_out, activation=nn.GELU, **kwargs),
        'relu_squared': ReLUSquaredMLP(d_in, d_out, **kwargs),
        'swiglu': SwiGLU(d_in, d_out, **kwargs),
    }


class FFNTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(59)

    def test_reference_forward_and_gradients(self):
        for name, model in variants(6, 5, expansion=2.5, dtype=torch.float64).items():
            with self.subTest(name=name):
                self.assertEqual((model.d_in, model.d_hidden, model.d_out), (6, 15, 5))
                self.assertEqual(model.W_down.shape, (5, 15))
                x = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
                actual, expected = model(x), reference(model, x)
                torch.testing.assert_close(actual, expected)
                variables = (x, *model.parameters())
                upstream = torch.randn_like(actual)
                for got, want in zip(torch.autograd.grad(actual, variables, upstream),
                                     torch.autograd.grad(expected, variables, upstream)):
                    torch.testing.assert_close(got, want)

    def test_initialization_and_reset(self):
        d_in, d_out = 64, 48
        kaiming = math.sqrt(6 / d_in)
        for scale in (0.1, 1.0, 0.0):
            for name, model in variants(d_in, d_out, proj_down_init_scale=scale).items():
                with self.subTest(name=name, scale=scale):
                    xavier = scale * math.sqrt(6 / (model.d_hidden + d_out))
                    inputs = ((model.W_gate, model.W_linear) if isinstance(model, SwiGLU)
                              else (model.W_up,))
                    for weight in inputs:
                        self.assertLessEqual(weight.abs().max().item(), kaiming)
                        self.assertGreater(weight.abs().max().item(), 0.95 * kaiming)
                    if scale == 0.0:
                        self.assertEqual(torch.count_nonzero(model.W_down), 0)
                        x = torch.randn(4, d_in)
                        torch.testing.assert_close(model(x), torch.zeros(4, d_out))
                    else:
                        self.assertLessEqual(model.W_down.abs().max().item(), xavier)
                        self.assertGreater(model.W_down.abs().max().item(), 0.95 * xavier)
        swiglu = SwiGLU(d_in, d_out)
        self.assertFalse(torch.equal(swiglu.W_gate, swiglu.W_linear))

        for cls in (MLP, ReLUSquaredMLP, SwiGLU):
            with self.subTest(cls=cls.__name__):
                torch.manual_seed(3)
                fresh = cls(d_in, d_out)
                model = cls(d_in, d_out)
                torch.manual_seed(3)
                model.reset_parameters()
                for got, want in zip(model.parameters(), fresh.parameters()):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_declared_parameters(self):
        expected_names = {
            'mlp': {'W_up', 'W_down'}, 'mlp_gelu': {'W_up', 'W_down'},
            'relu_squared': {'W_up', 'W_down'}, 'swiglu': {'W_gate', 'W_linear', 'W_down'},
        }
        for name, model in variants(8, 8).items():
            with self.subTest(name=name):
                self.assertEqual(set(model.state_dict()), expected_names[name])
                rows = resolved(collect_metadata(model))
                for address in expected_names[name]:
                    self.assertEqual(rows.at[address, 'role'], Projection)
                    self.assertTrue(rows.at[address, 'muon_eligible'])
                    self.assertEqual(rows.at[address, 'matrix_count'], 1)
        self.assertIsInstance(MLP(8, 8).act, nn.SiLU)
        self.assertIsInstance(ReLUSquaredMLP(8, 8).act, nn.Module)

    def test_compiled_fullgraph_matches_eager(self):
        for name, model in variants(8, 6, dtype=torch.float64).items():
            with self.subTest(name=name):
                compiled = torch.compile(model, backend='aot_eager', fullgraph=True)
                x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
                expected, actual = model(x), compiled(x)
                torch.testing.assert_close(actual, expected)
                variables = (x, *model.parameters())
                upstream = torch.randn_like(actual)
                for got, want in zip(torch.autograd.grad(actual, variables, upstream),
                                     torch.autograd.grad(expected, variables, upstream)):
                    torch.testing.assert_close(got, want)

    def test_invalid_configuration(self):
        for cls in (MLP, ReLUSquaredMLP, SwiGLU):
            for args, kwargs in (
                ((0, 4), {}), ((4, True), {}), ((4, 4), {'expansion': 0}),
                ((4, 4), {'expansion': True}), ((4, 4), {'expansion': 0.1}),
                ((4, 4), {'proj_down_init_scale': math.nan}),
                ((4, 4), {'proj_down_init_scale': math.inf}),
            ):
                with self.subTest(cls=cls.__name__, args=args, kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        cls(*args, **kwargs)
        with self.assertRaises(TypeError):
            MLP(4, 4, activation=3)


if __name__ == '__main__':
    unittest.main()
