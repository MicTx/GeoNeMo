# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resource ownership, heterogeneous layers, helper dispatch, and compilation."""

import unittest
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F

from little_engine_core.attn import Attention, AttentionLayers, make_dense_attention, make_sta_attention
from little_engine_core.position import GGRoPE, ggrope_for_window
from little_engine_core.canvas import raster, Canvas, canvas_coordinates


GLOBAL = (-1, -1, -1, -1)
SMALL = dict(d_model=8, n_q_heads=4, n_kv_heads=2, d_head_qk=4, d_head_v=3)


class Owner(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, query, context):
        return self.attention.forward_layer(0, query, context)


class AttentionFactoryTests(unittest.TestCase):
    def test_dense_single_assignment_and_fresh_lookup(self):
        setup = make_dense_attention(3, canvas_shape_tokens=(4, 2, 1, 1, 1),
                                     rope={'axes': 'xy'}, clifford={'axes': 'xy'}, **SMALL)
        self.assertIsInstance(setup, AttentionLayers)
        self.assertEqual((len(setup.layers), len(setup.ropes), len(setup.masks)), (3, 1, 0))
        self.assertEqual(setup.rope_indices, (0, 0, 0))
        self.assertEqual(setup.mask_indices, (None, None, None))
        owner = Owner(setup).double()
        self.assertTrue(all(p.dtype == torch.float64 for p in owner.parameters()))
        self.assertEqual(setup.ropes[0].frequency_vectors.dtype, torch.float64)
        self.assertEqual([k for k in owner.state_dict() if 'frequency_vectors' in k],
                         ['attention.ropes.0.frequency_vectors', 'attention.clifford.frequency_vectors'])
        self.assertTrue(all(not list(layer.children()) for layer in setup.layers))
        args = setup.attention_args(0)
        self.assertIs(args['attention_op'], F.scaled_dot_product_attention)
        args.clear()
        self.assertIn('rope', setup.attention_args(0))
        x = torch.randn(2, 8, 8, dtype=torch.float64)
        torch.testing.assert_close(owner(x, x), setup.layers[0](x, x, **setup.attention_args(0)))

    def test_heterogeneous_heads_projections_and_rasters(self):
        spec = raster((4, 2, 1, 1, 1))[0]
        tiled = raster((4, 2, 1, 1, 1), tile_shape_tokens=(2, 1, 1, 1))[0]
        layers = [
            Attention(8, n_q_heads=4, n_kv_heads=2, d_head_qk=4),
            Attention(12, n_q_heads=6, n_kv_heads=3, d_head_qk=4, project_o=False),
            Attention(16, n_q_heads=2, n_kv_heads=1, d_head_qk=8,
                      project_q=False, project_k=False, project_v=False),
            Attention(8, n_q_heads=4, n_kv_heads=2, d_head_qk=4),
        ]
        setup = make_dense_attention(layers=layers, canvas=[spec, spec, spec, tiled],
                                     rope={'axes': 'xy', 'per_head': True})
        self.assertEqual(len(setup.ropes), 4)
        for i, layer in enumerate(layers):
            self.assertIs(setup.layers[i], layer)
            q = torch.randn(1, 8, layer.d_model if layer.W_q is not None else layer.d_q)
            k = torch.randn(1, 8, layer.d_context if layer.W_k is not None else layer.d_k)
            v = torch.randn(1, 8, layer.d_context if layer.W_v is not None else layer.d_v)
            actual = setup.forward_layer(i, q, k, v)
            self.assertEqual(actual.shape[-1], layer.d_model if layer.W_o is not None else layer.d_o)

    def test_mask_deduplication_and_live_lookup(self):
        spec = raster((8, 2, 1, 1, 1), tile_shape_tokens=(2, 1, 1, 1))[0]
        setup = make_sta_attention([(2, 1, 1, 1), GLOBAL, (2, 1, 1, 1)], spec, tile_shape_tokens=(2, 1, 1, 1),
                                   rope={'axes': 'xy'}, kernel_options={'BLOCK_M': 32}, **SMALL)
        self.assertEqual(len(setup.masks), 1)
        self.assertEqual(setup.mask_indices, (0, None, 0))
        self.assertIs(setup.attention_args(0)['block_mask'], setup.attention_args(2)['block_mask'])
        self.assertNotIn('kernel_options', setup.attention_args(1))
        self.assertNotIn('block_mask', setup.attention_args(1))
        setup.attention_args(0)['kernel_options']['BLOCK_M'] = 64
        self.assertEqual(setup.attention_args(0)['kernel_options']['BLOCK_M'], 32)
        previous = setup.masks[0].block_mask
        setup.masks[0].block_mask = previous.to('cpu')
        self.assertIsNot(previous, setup.attention_args(0)['block_mask'])
        self.assertFalse(any('masks' in k for k in setup.state_dict()))
        # Sparse readouts still require a mask for global windows.
        sparse = make_sta_attention([GLOBAL], raster((4, 1, 1, 1, 2))[0],
                                    readout_w_start=1, readout_tokens_per_window=1, **SMALL)
        self.assertEqual(len(sparse.masks), 1)

    def test_generated_frequencies_and_explicit_resources(self):
        spec = raster((8, 2, 1, 1, 1), tile_shape_tokens=(2, 1, 1, 1))[0]
        setup = make_sta_attention([(2, 1, 1, 1)], spec, tile_shape_tokens=(2, 1, 1, 1), rope={'axes': 'xy'}, **SMALL)
        expected = ggrope_for_window(1, 4, {'x': 4, 'y': 1, 'z': 1, 't': 1, 'w': 1},
                                     axes='xy', canvas=spec)
        torch.testing.assert_close(setup.ropes[0].frequency_vectors, expected.frequency_vectors)
        supplied = make_dense_attention(2, spec, rope=expected, **SMALL)
        self.assertIs(supplied.ropes[0], expected)
        low = make_dense_attention(1, spec, rope={'axes': 'xy'}, dtype=torch.bfloat16, **SMALL)
        self.assertEqual(low.layers[0].W_q.dtype, torch.bfloat16)
        self.assertEqual(low.ropes[0].frequency_vectors.dtype, torch.float32)

    def test_fullgraph_cross_attention_and_gradients(self):
        qspec, kspec = raster((4, 2, 1, 1, 1))[0], raster((3, 1, 1, 1, 1))[0]
        setup = make_dense_attention(1, qspec, rope={'axes': 'xy'}, dtype=torch.float64, **SMALL)
        nn.init.normal_(setup.layers[0].W_o, std=.1)
        class Cross(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = setup
                self.key_rope = GGRoPE(setup.ropes[0].frequency_vectors, canvas=kspec, axes='xy')

            def forward(self, q, k):
                args = self.attention.attention_args(0)
                args['rope_q'] = args.pop('rope')
                args['rope_k'] = self.key_rope
                return self.attention.layers[0](q, k, **args)

        for owner, lengths in ((Owner(setup), (8, 8)), (Cross(), (8, 3))):
            compiled = torch.compile(owner, backend='aot_eager', fullgraph=True)
            q, k = [torch.randn(2, n, 8, dtype=torch.float64, requires_grad=True) for n in lengths]
            actual, expected = compiled(q, k), owner(q, k)
            torch.testing.assert_close(actual, expected)
            variables = (q, k, *owner.parameters())
            upstream = torch.randn_like(actual)
            for got, want in zip(torch.autograd.grad(actual, variables, upstream),
                                 torch.autograd.grad(expected, variables, upstream)):
                torch.testing.assert_close(got, want)

    def test_forward_layer_uses_public_lookup(self):
        setup = make_dense_attention(1, canvas_shape_tokens=(2, 1, 1, 1, 1), **SMALL)
        x = torch.randn(1, 2, 8)
        with patch.object(setup, 'attention_args', wraps=setup.attention_args) as lookup:
            setup.forward_layer(0, x, x)
            lookup.assert_called_once_with(0)

    def test_self_attention_head_shortcut(self):
        spec = raster((4, 2, 1, 1, 1))[0]
        heads = lambda setup: [(layer.n_q_heads, layer.n_kv_heads, layer.d_head_qk, layer.d_q)
                               for layer in setup.layers]
        self.assertEqual(heads(make_dense_attention(2, spec, d_model=384, n_heads=6)),
                         [(6, 6, 64, 384)] * 2)
        # Over-complete heads stay multi-head; Attention alone would infer GQA here.
        self.assertEqual(heads(make_dense_attention(1, spec, d_model=384, n_heads=6, d_head=128)),
                         [(6, 6, 128, 768)])
        self.assertEqual(heads(make_dense_attention(1, spec, d_model=128, d_head=32)),
                         [(4, 4, 32, 128)])
        with self.assertRaisesRegex(ValueError, 'multiple of 64'):
            make_dense_attention(1, spec, d_model=32, n_heads=2)
        with self.assertRaisesRegex(ValueError, 'n_heads must be a positive integer'):
            make_dense_attention(1, spec, d_model=384, n_heads=0)
        for conflict in ({'n_q_heads': 6}, {'n_kv_heads': 2}, {'d_head_qk': 64}, {'d_context': 192}):
            with self.subTest(conflict=conflict), self.assertRaisesRegex(TypeError, next(iter(conflict))):
                make_dense_attention(1, spec, d_model=384, n_heads=6, **conflict)
        with self.assertRaisesRegex(TypeError, 'supplied layers'):
            make_dense_attention(canvas=spec, layers=[Attention(8)], n_heads=1)

    def test_explicit_layout_transitions_and_independent_mask_geometry(self):
        source = raster((8, 4, 1, 1, 1), order='wxyzt')[0]
        geometry = raster((4, 8, 1, 1, 1))[0]
        setup = make_sta_attention(
            [(2, 2, 1, 1), GLOBAL, (1, 2, 1, 1)], source,
            tile_shape_tokens=[(2, 2, 1, 1), (1, 1, 1, 1), (4, 1, 1, 1)],
            mask_canvas=geometry, position_window={'x': 7, 'y': 5},
            rope={'axes': 'xy'}, clifford={'axes': 'xy'}, **SMALL,
        )
        x = torch.randn(2, 32, 8)
        self.assertIsInstance(setup.to_attention[1], nn.Identity)
        for i in range(3):
            y = setup.to_attention[i](x)
            torch.testing.assert_close(setup.from_attention[i](y), x)
            coords = canvas_coordinates(source, 'xy').float().unsqueeze(0)
            torch.testing.assert_close(setup.to_attention[i](coords).squeeze(0),
                                       canvas_coordinates(setup.canvases[i], 'xy').float())
            # forward_layer does not invoke either transition module.
            with patch.object(setup.to_attention[i], 'forward', side_effect=AssertionError):
                args = setup.attention_args(i)
                args['attention_op'] = F.scaled_dot_product_attention
                args.pop('block_mask', None)
                with patch.object(setup, 'attention_args', return_value=args):
                    setup.forward_layer(i, y, y)
        expected = ggrope_for_window(1, 4, {'x': 7, 'y': 5},
                                     axes='xy', canvas=setup.canvases[0])
        torch.testing.assert_close(setup.ropes[0].frequency_vectors, expected.frequency_vectors)
        from little_engine_core.attn.block_masks import _sta_xyztw_mask_mod
        idx = torch.arange(32)
        expected_mask = _sta_xyztw_mask_mod((2, 4, 1, 1, 1), (2, 2, 1, 1), 4)
        torch.testing.assert_close(setup.masks[0].block_mask.mask_mod(0, 0, idx[:, None], idx[None, :]),
                                   expected_mask(0, 0, idx[:, None], idx[None, :]))

    def test_validation(self):
        spec = raster((4, 1, 1, 1, 1))[0]
        for kwargs in ({}, {'canvas': spec, 'canvas_shape_tokens': (4, 1, 1, 1, 1)}):
            with self.assertRaises(ValueError):
                make_dense_attention(1, **kwargs, **SMALL)
        for rope in ({}, {'axes': 'x', 'unknown': True}, {'axes': 'x', 'per_head': 1}):
            with self.assertRaises(TypeError):
                make_dense_attention(1, spec, rope=rope, **SMALL)
        with self.assertRaises(TypeError):
            make_dense_attention(1, spec, layers=[Attention(8)], d_model=8)
        with self.assertRaises(ValueError):
            make_sta_attention([(2, 1, 1, 1)], spec, tile_shape_tokens=(3, 1, 1, 1), **SMALL)
        with self.assertRaises(ValueError):
            make_dense_attention(2, spec, layers=[Attention(8)])


if __name__ == '__main__':
    unittest.main()
