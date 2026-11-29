# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention numerics, parameter declarations, gating, and compilation."""

from dataclasses import fields
import math
from itertools import product
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from little_engine_core.attn import Attention, AttentionDims, resolve_attention_dims
from little_engine_core.params import (
    AttnK, AttnO, AttnQ, AttnV, Projection, collect_metadata, resolved,
)


def reference(model, query, context, value=None):
    """Compute one query head at a time, explicitly selecting its KV head."""
    value = context if value is None else value
    outputs = []
    for head in range(model.n_q_heads):
        kv_head = head // (model.n_q_heads // model.n_kv_heads)
        q_rows = slice(head * model.d_head_qk, (head + 1) * model.d_head_qk)
        k_rows = slice(kv_head * model.d_head_qk, (kv_head + 1) * model.d_head_qk)
        v_rows = slice(kv_head * model.d_head_v, (kv_head + 1) * model.d_head_v)
        q = query[..., q_rows] if model.W_q is None else query @ model.W_q[q_rows].T
        k = context[..., k_rows] if model.W_k is None else context @ model.W_k[k_rows].T
        v = value[..., v_rows] if model.W_v is None else value @ model.W_v[v_rows].T
        if model.use_qk_norm:
            eps = torch.finfo(q.dtype).eps
            q = q / (q.square().mean(-1, keepdim=True) + eps).sqrt()
            k = k / (k.square().mean(-1, keepdim=True) + eps).sqrt()
        scores = q @ k.transpose(-2, -1) / math.sqrt(model.d_head_qk)
        output = scores.softmax(-1) @ v
        if model.gate is not None:
            width = 1 if model.gate == 'head' else model.d_head_v
            z = query @ model.W_gate[head * width:(head + 1) * width].T
            if model.gate_nonlinearity == 'sigmoid':
                gain = 2 / (1 + torch.exp(-z))
            elif model.gate_nonlinearity == 'linear':
                gain = 1 + z
            else:
                gain = 1 + z / (1 + torch.exp(-z))
            output = output * gain
        outputs.append(output)
    merged = torch.cat(outputs, dim=-1)
    return merged if model.W_o is None else merged @ model.W_o.T


class KeywordKernel(nn.Module):
    """An injected kernel with state and an explicit, non-SDPA keyword."""

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(0.5))

    def forward(self, q, k, v, *, score_bias):
        repeat = q.shape[-3] // k.shape[-3]
        k = k.repeat_interleave(repeat, dim=-3)
        v = v.repeat_interleave(repeat, dim=-3)
        scores = (q @ k.transpose(-2, -1)) * self.temperature + score_bias
        return scores.softmax(-1) @ v


class ShiftedAttention(Attention):
    def _qk_norm(self, q, k):
        q, k = super()._qk_norm(q, k)
        return q + 0.1, k


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_initialization_and_roles(self):
        plain = Attention(12, n_q_heads=4, n_kv_heads=4, d_head_qk=6, d_head_v=3)
        self.assertEqual(set(plain.state_dict()), {'W_q', 'W_k', 'W_v', 'W_o'})
        self.assertIsNone(plain.W_gate)
        self.assertTrue(plain.use_qk_norm)
        self.assertEqual(plain.d_head_v, 3)
        self.assertEqual(torch.count_nonzero(plain.W_o), 0)
        rows = resolved(collect_metadata(plain))
        for name, role in zip(('W_q', 'W_k', 'W_v', 'W_o'), (AttnQ, AttnK, AttnV, AttnO)):
            self.assertEqual(rows.at[name, 'role'], role)
            self.assertTrue(rows.at[name, 'muon_eligible'])
            self.assertEqual(rows.at[name, 'matrix_count'], 1)
        query = torch.randn(2, 5, 12)
        torch.testing.assert_close(plain(query, query, attention_op=F.scaled_dot_product_attention, enable_gqa=True), torch.zeros_like(query))

        # A nonzero output projection makes identity-gate checks meaningful.
        nn.init.normal_(plain.W_o)
        baseline = plain(query, query, attention_op=F.scaled_dot_product_attention, enable_gqa=True)
        for gate in ('head', 'channel'):
            for nonlinearity in ('sigmoid', 'linear', 'silu'):
                with self.subTest(gate=gate, nonlinearity=nonlinearity):
                    model = Attention(
                        12, n_q_heads=4, n_kv_heads=4, d_head_qk=6, d_head_v=3,
                        gate=gate, gate_nonlinearity=nonlinearity,
                    )
                    model.load_state_dict(plain.state_dict(), strict=False)
                    torch.testing.assert_close(model(query, query, attention_op=F.scaled_dot_product_attention, enable_gqa=True), baseline)
                    self.assertEqual(torch.count_nonzero(model.W_gate), 0)
                    expected_width = 4 if gate == 'head' else 12
                    self.assertEqual(model.W_gate.shape, (expected_width, 12))
                    rows = resolved(collect_metadata(model))
                    self.assertEqual(rows.at['W_gate', 'role'], Projection)

    def test_dense_reference_and_gradients(self):
        modes = [(None, 'sigmoid')] + [
            (gate, nonlinearity)
            for gate in ('head', 'channel')
            for nonlinearity in ('sigmoid', 'linear', 'silu')
        ]
        for self_attention in (False, True):
            for normalize in (False, True):
                for gate, nonlinearity in modes:
                    with self.subTest(self_attention=self_attention, normalize=normalize,
                                      gate=gate, nonlinearity=nonlinearity):
                        model = Attention(
                            9, d_context=9 if self_attention else 7,
                            n_q_heads=4, n_kv_heads=2, d_head_qk=3, d_head_v=2,
                            use_qk_norm=normalize, gate=gate,
                            gate_nonlinearity=nonlinearity, dtype=torch.float64,
                        )
                        # Exercise real attention and nonuniform gates, not just zero O.
                        nn.init.normal_(model.W_o, std=0.2)
                        if model.W_gate is not None:
                            nn.init.normal_(model.W_gate, std=0.3)
                        query = torch.randn(2, 3, 9, dtype=torch.float64, requires_grad=True)
                        context = query if self_attention else torch.randn(
                            2, 5, 7, dtype=torch.float64, requires_grad=True,
                        )
                        actual = model(query, context, attention_op=F.scaled_dot_product_attention, enable_gqa=True)
                        expected = reference(model, query, context)
                        torch.testing.assert_close(actual, expected)
                        inputs = (query,) if self_attention else (query, context)
                        variables = (*inputs, *model.parameters())
                        upstream = torch.randn_like(actual)
                        actual_grads = torch.autograd.grad(actual, variables, upstream)
                        expected_grads = torch.autograd.grad(expected, variables, upstream)
                        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                            torch.testing.assert_close(actual_grad, expected_grad)

    def test_custom_callable_keywords_and_subclass_compile(self):
        model = ShiftedAttention(
            8, d_context=6, n_q_heads=4, n_kv_heads=2, d_head_qk=4, d_head_v=3,
            gate='channel', gate_nonlinearity='silu',
        )
        kernel = KeywordKernel()
        self.assertEqual(list(model.children()), [])
        nn.init.normal_(model.W_o, std=0.1)
        nn.init.normal_(model.W_gate, std=0.2)
        query = torch.randn(2, 3, 8, requires_grad=True)
        context = torch.randn(2, 5, 6, requires_grad=True)
        bias = torch.randn(3, 5)
        expected = model(query, context, score_bias=bias, attention_op=kernel)
        # Captures and differentiates the complete subclass + injected callable.
        compiled = torch.compile(model, backend='aot_eager', fullgraph=True)
        actual = compiled(query, context, score_bias=bias, attention_op=kernel)
        torch.testing.assert_close(actual, expected)
        variables = (query, context, *model.parameters(), *kernel.parameters())
        upstream = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, variables, upstream)
        expected_grads = torch.autograd.grad(expected, variables, upstream)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_inferred_widths_and_gqa(self):
        cases = (
            ({'d_model': 256}, (4, 4), (256, 256, 256, 256)),
            ({'d_model': 250, 'd_context': 130}, (4, 2), (256, 128, 128, 256)),
            ({'d_model': 384, 'd_context': 192}, (6, 3), (384, 192, 192, 384)),
            # Prime query count: KV inference must pick a divisor, ties upward.
            ({'d_model': 320, 'd_context': 192}, (5, 5), (320, 320, 320, 320)),
            ({'d_model': 192, 'd_context': 384}, (3, 3), (192, 192, 192, 192)),
            ({'d_model': 96}, (2, 2), (128, 128, 128, 128)),
            ({'d_model': 1}, (1, 1), (64, 64, 64, 64)),
            # Non-64 head sizes need counts that align both QK and V widths.
            ({'d_model': 240, 'd_head_qk': 80}, (4, 4), (320, 320, 320, 320)),
            ({'d_model': 192, 'd_context': 96, 'd_head_qk': 96, 'd_head_v': 32},
             (2, 2), (192, 192, 64, 64)),
            ({'d_model': 192, 'd_head_qk': 32, 'd_head_v': 48},
             (8, 8), (256, 256, 384, 384)),
            ({'d_model': 256, 'n_kv_heads': 3}, (3, 3), (192, 192, 192, 192)),
            ({'d_model': 384, 'd_context': 256}, (6, 3), (384, 192, 192, 384)),
            # A query count alone splits d_model; KV heads still track d_context.
            ({'d_model': 384, 'n_q_heads': 6}, (6, 6), (384, 384, 384, 384)),
            ({'d_model': 256, 'n_q_heads': 2}, (2, 2), (256, 256, 256, 256)),
            ({'d_model': 768, 'd_context': 384, 'n_q_heads': 12},
             (12, 6), (768, 384, 384, 768)),
            # Explicit counts and widths are preserved, even when unaligned.
            ({'d_model': 384, 'n_q_heads': 6, 'd_head_qk': 128},
             (6, 3), (768, 384, 384, 768)),
            ({'d_model': 1024, 'n_q_heads': 2, 'd_head_qk': 512},
             (2, 2), (1024, 1024, 1024, 1024)),
            ({'d_model': 160, 'd_head_qk': 32, 'n_kv_heads': 3},
             (6, 3), (192, 96, 96, 192)),
            ({'d_model': 96, 'd_context': 16, 'd_head_qk': 32, 'n_q_heads': 3},
             (3, 1), (96, 32, 32, 96)),
            ({'d_model': 16, 'd_head_qk': 3, 'd_head_v': 2,
              'n_q_heads': 6, 'n_kv_heads': 2}, (6, 2), (18, 6, 4, 12)),
        )
        for kwargs, counts, widths in cases:
            with self.subTest(kwargs=kwargs):
                dims = resolve_attention_dims(**kwargs)
                self.assertEqual((dims.n_q_heads, dims.n_kv_heads), counts)
                self.assertEqual((dims.d_q, dims.d_k, dims.d_v, dims.d_o), widths)
                if 'n_q_heads' not in kwargs and 'n_kv_heads' not in kwargs:
                    self.assertTrue(all(width % 64 == 0 for width in widths))
                if 'd_head_v' not in kwargs:
                    self.assertEqual(dims.d_head_v, dims.d_head_qk)
                model = Attention(**kwargs, device='meta')
                self.assertEqual(AttentionDims(*(getattr(model, f.name) for f in fields(dims))), dims)
                self.assertEqual((model.d_q, model.d_k, model.d_v, model.d_o), widths)

    def test_derived_head_width_guards(self):
        for kwargs, message in (
            ({'d_model': 385, 'n_q_heads': 6}, '385 / 6 is not a whole number'),
            ({'d_model': 1280, 'n_q_heads': 16}, '= 80 is not a multiple of 64'),
            ({'d_model': 256, 'n_q_heads': 8}, '= 32 is not a multiple of 64'),
            ({'d_model': 1024, 'n_q_heads': 2}, '= 512 exceeds 256'),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    resolve_attention_dims(**kwargs)
                with self.assertRaisesRegex(ValueError, message):
                    Attention(**kwargs, device='meta')
                # An explicit head width opts out of the guards.
                n = kwargs['n_q_heads']
                dims = resolve_attention_dims(**kwargs, d_head_qk=kwargs['d_model'] // n)
                self.assertEqual((dims.n_q_heads, dims.n_kv_heads), (n, n))

    def test_self_attention_resolves_to_multi_head(self):
        for d_model in (1, 64, 96, 160, 250, 352, 384, 1000, 1536):
            for kwargs in ({}, {'d_head_qk': 32}, {'d_head_qk': 80},
                           {'d_head_qk': 128, 'd_head_v': 48}):
                with self.subTest(d_model=d_model, **kwargs):
                    dims = resolve_attention_dims(d_model, **kwargs)
                    self.assertEqual(dims.n_kv_heads, dims.n_q_heads)
            for n_q_heads in range(1, 25):
                width, remainder = divmod(d_model, n_q_heads)
                if remainder or width % 64 or width > 256:
                    continue
                with self.subTest(d_model=d_model, n_q_heads=n_q_heads):
                    dims = resolve_attention_dims(d_model, n_q_heads=n_q_heads)
                    self.assertEqual((dims.n_kv_heads, dims.d_q), (n_q_heads, d_model))

    def test_inferred_cross_attention_reference(self):
        model = Attention(250, d_context=130, gate='head', dtype=torch.float64)
        nn.init.normal_(model.W_o, std=0.05)
        nn.init.normal_(model.W_gate, std=0.1)
        query = torch.randn(1, 2, 250, dtype=torch.float64, requires_grad=True)
        context = torch.randn(1, 3, 130, dtype=torch.float64, requires_grad=True)
        actual = model(query, context, attention_op=F.scaled_dot_product_attention, enable_gqa=True)
        expected = reference(model, query, context)
        self.assertEqual(actual.shape, query.shape)
        torch.testing.assert_close(actual, expected)
        variables = (query, context, *model.parameters())
        upstream = torch.randn_like(actual)
        for got, want in zip(
            torch.autograd.grad(actual, variables, upstream),
            torch.autograd.grad(expected, variables, upstream),
        ):
            torch.testing.assert_close(got, want)

    def test_invalid_configuration(self):
        base = {'d_model': 8, 'n_q_heads': 2, 'd_head_qk': 4}
        Attention(**base)  # Each failure below is caused by its change alone.
        dims_changes = (
            {'d_model': 0}, {'d_context': 0}, {'n_q_heads': True}, {'n_kv_heads': 0},
            {'n_q_heads': 4, 'n_kv_heads': 3}, {'d_head_qk': 0}, {'d_head_qk': True},
            {'d_head_v': 1.5},
        )
        for changes in (*dims_changes, {'gate': 'value'}, {'gate_nonlinearity': 'relu'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Attention(**(base | changes))
        for changes in dims_changes:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                resolve_attention_dims(**(base | changes))
        with self.assertRaisesRegex(ValueError, 'n_q_heads=4 must be divisible by n_kv_heads=3'):
            AttentionDims(8, 8, 4, 3, 2, 2)
        with self.assertRaisesRegex(ValueError, 'd_head_v must be a positive integer'):
            AttentionDims(8, 8, 4, 2, 2, 0)
        with self.assertRaises(TypeError):
            Attention(8, sdpa=3)

    def test_independent_projections_reference_and_gradients(self):
        for flags in product((False, True), repeat=4):
            for gate in (None, 'head', 'channel'):
                with self.subTest(flags=flags, gate=gate):
                    model = Attention(
                        9, d_context=7, n_q_heads=4, n_kv_heads=2,
                        d_head_qk=3, d_head_v=2, gate=gate,
                        project_q=flags[0], project_k=flags[1],
                        project_v=flags[2], project_o=flags[3], dtype=torch.float64,
                        use_qk_norm=gate is not None,
                    )
                    expected_params = {name for name, enabled in zip(
                        ('W_q', 'W_k', 'W_v', 'W_o'), flags,
                    ) if enabled}
                    if gate is not None:
                        expected_params.add('W_gate')
                        nn.init.normal_(model.W_gate, std=.2)
                    self.assertEqual(set(model.state_dict()), expected_params)
                    if model.W_o is not None:
                        nn.init.normal_(model.W_o, std=.2)
                    query, key, value = (
                        torch.randn(2, length, width, dtype=torch.float64, requires_grad=True)
                        for length, width in ((3, 9 if flags[0] else 12),
                                              (5, 7 if flags[1] else 6),
                                              (5, 7 if flags[2] else 4))
                    )
                    actual = model(query, key, value, attention_op=F.scaled_dot_product_attention, enable_gqa=True)
                    expected = reference(model, query, key, value)
                    self.assertEqual(actual.shape, (2, 3, 9 if flags[3] else 8))
                    torch.testing.assert_close(actual, expected)
                    variables = (query, key, value, *model.parameters())
                    upstream = torch.randn_like(actual)
                    for got, want in zip(torch.autograd.grad(actual, variables, upstream),
                                         torch.autograd.grad(expected, variables, upstream)):
                        torch.testing.assert_close(got, want)
                    model.reset_parameters()  # Disabled parameters remain absent.
                    self.assertEqual(set(model.state_dict()), expected_params)

    def test_external_projections_compile_and_positions(self):
        def query_rope(tensor):
            return tensor + .2

        def key_rope(tensor):
            return tensor - .3

        full = Attention(
            9, d_context=7, n_q_heads=4, n_kv_heads=2, d_head_qk=3, d_head_v=2,
            project_o=False, dtype=torch.float64,
        )
        external = Attention(
            9, d_context=7, n_q_heads=4, n_kv_heads=2, d_head_qk=3, d_head_v=2,
            project_q=False, project_k=False, project_v=False,
            project_o=False, dtype=torch.float64,
        )
        self.assertEqual(list(external.parameters()), [])
        # Keep gradients through all three externally owned projection maps.
        query = torch.randn(2, 3, 9, dtype=torch.float64, requires_grad=True)
        context = torch.randn(2, 5, 7, dtype=torch.float64, requires_grad=True)
        positions = dict(rope_q=query_rope, rope_k=key_rope)

        def composed(query, context):
            return external(query @ full.W_q.T, context @ full.W_k.T,
                            context @ full.W_v.T, **positions, attention_op=F.scaled_dot_product_attention, enable_gqa=True)

        actual = torch.compile(composed, backend='aot_eager', fullgraph=True)(query, context)
        expected = full(query, context, **positions, attention_op=F.scaled_dot_product_attention, enable_gqa=True)
        torch.testing.assert_close(actual, expected)
        variables = (query, context, *full.parameters())
        upstream = torch.randn_like(actual)
        for got, want in zip(torch.autograd.grad(actual, variables, upstream),
                             torch.autograd.grad(expected, variables, upstream)):
            torch.testing.assert_close(got, want)

    def test_identity_projection_input_validation_and_shared_context(self):
        model = Attention(8, n_q_heads=2, n_kv_heads=1, d_head_qk=4,
                          project_q=False, project_k=False, project_v=False, project_o=False)
        q, kv = torch.randn(2, 3, 8), torch.randn(2, 5, 4)
        torch.testing.assert_close(model(q, kv, attention_op=F.scaled_dot_product_attention, enable_gqa=True), reference(model, q, kv))
        for inputs, message in (
            ((q[..., :7], kv), 'query_sequence'),
            ((q, kv[..., :3], kv), 'context_sequence'),
            ((q, kv, kv[..., :3]), 'value_sequence'),
            ((q, kv, kv[:, :4]), 'same token count'),
            ((q[0, 0], kv), 'query_sequence'),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                model(*inputs, attention_op=F.scaled_dot_product_attention, enable_gqa=True)
        for name in ('project_q', 'project_k', 'project_v', 'project_o'):
            with self.assertRaisesRegex(TypeError, name):
                Attention(8, **{name: 0})

    def test_extrinsic_rope_aliases_and_mask_keyword_contract(self):
        layer = Attention(8, n_q_heads=2, n_kv_heads=1, d_head_qk=4, project_o=False)
        q, k = torch.randn(1, 3, 8), torch.randn(1, 5, 8)

        def rotate(x):
            return -x

        def backend(q, k, v, **kwargs):
            self.assertEqual(kwargs, {})  # None must not be forwarded.
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        shared = layer(q, k, rope=rotate, attention_op=backend)
        split = layer(q, k, rope_q=rotate, rope_k=rotate, attention_op=backend)
        torch.testing.assert_close(shared, split)
        for kwargs in ({'rope_q': rotate}, {'rope_k': rotate}):
            with self.assertRaisesRegex(ValueError, 'cannot be combined'):
                layer(q, k, rope=rotate, attention_op=backend, **kwargs)
        mask = object()

        def masked(q, k, v, *, block_mask):
            self.assertIs(block_mask, mask)
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        layer(q, k, attention_op=masked, block_mask=mask)
        with self.assertRaises(TypeError):
            layer(q, k, attention_op=F.scaled_dot_product_attention, block_mask=mask)
        with self.assertRaises(TypeError):
            layer(q, k)  # Backend choice is required.
        self.assertEqual(list(layer.children()), [])


if __name__ == '__main__':
    unittest.main()
