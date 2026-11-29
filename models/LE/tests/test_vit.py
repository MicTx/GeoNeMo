# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViT backbone structure, token order, rotary attention, routing, and compilation."""

import math
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from little_engine_core.norm import UnitRMSNorm
from little_engine_core.optim import MuonAdam
from little_engine_core.params import Logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from vit import ViTBackbone, vit_small_patch16


def small(**kwargs):
    options = dict(d_model=32, depth=2, n_heads=2, d_head=16, patch_size=4, img_size=(12, 16),
                   dtype=torch.float64)
    return ViTBackbone(**(options | kwargs))


def grid_coordinates(grid_height, grid_width):
    """(x, y) per token in row-major order, matching a flattened conv feature map."""
    return torch.tensor([[x, y] for y in range(grid_height) for x in range(grid_width)])


def reference_rotation(rope, value, coords):
    phase = torch.einsum('lp,sfp->slf', coords.double(), rope.frequency_vectors.double())
    phase = phase.repeat_interleave(value.shape[-3] // rope.n_sets, dim=0)
    first, second = value.chunk(2, dim=-1)
    return torch.cat((first * phase.cos() - second * phase.sin(),
                      first * phase.sin() + second * phase.cos()), dim=-1)


class ViTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)

    def test_vit_small_dimensions(self):
        model = vit_small_patch16(device='meta')
        self.assertEqual((model.d_model, model.patch_size, len(model.attention.layers)), (384, 16, 12))
        attn, mlp = model.attention.layers[0], model.mlps[0]
        self.assertEqual((attn.n_q_heads, attn.n_kv_heads, attn.d_head_qk, attn.d_head_v),
                         (6, 6, 64, 64))
        self.assertEqual(mlp.d_hidden, 1536)
        self.assertIsInstance(mlp.act, nn.GELU)
        with self.assertRaisesRegex(ValueError, 'multiple of 64'):
            small(d_head=None)  # 32 / 2 = 16-wide heads must be requested explicitly.
        self.assertEqual(tuple(dict(model.attention.canvases[0].working.axes_lengths)[a] for a in 'xyztw'), (14, 14, 1, 1, 1))
        self.assertIs(type(model.norm), UnitRMSNorm)
        self.assertEqual(model.norm.eps, 1e-6)
        # timm's ViT-S/16 trunk has 21,665,664: it adds qkv/proj biases
        # (18,432), MLP biases (23,040), LayerNorm affines (19,200), a class
        # token (384), and a learned 197-row position table (75,648) in place
        # of CliffordEmbed's 384x8 projection.
        self.assertEqual(sum(p.numel() for p in model.parameters()), 21_532_032)

        (rope,) = model.attention.ropes
        self.assertEqual((rope.n_sets, rope.d_head, rope.axes), (6, 64, ('x', 'y')))
        self.assertEqual(rope.frequency_vectors.shape, (6, 32, 2))
        self.assertEqual(rope.frequency_vectors.dtype, torch.float32)
        for i in range(len(model.attention.layers)):
            args = model.attention.attention_args(i)
            self.assertIs(args['rope'], rope)
            self.assertIs(args['attention_op'], F.scaled_dot_product_attention)
        self.assertEqual([key for key in model.state_dict() if 'frequency_vectors' in key],
                         ['attention.ropes.0.frequency_vectors', 'attention.clifford.frequency_vectors'])

    def test_token_order_and_resolution(self):
        model = small()
        checkpoint = model.state_dict()
        for height, width in ((12, 16), (20, 8)):
            model = small(img_size=(height, width))
            model.load_state_dict(checkpoint)
            with self.subTest(height=height, width=width):
                images = torch.randn(2, 3, height, width, dtype=torch.float64)
                grid_height, grid_width = height // 4, width // 4
                spec = model.attention.canvases[0].working
                self.assertEqual(tuple(dict(spec.axes_lengths)[a] for a in 'xyztw'), (grid_width, grid_height, 1, 1, 1))
                feature_map = F.conv2d(images, model.patch_embed.weight.reshape(32, 4, 4, 3).permute(0, 3, 1, 2),
                                       model.patch_embed.bias, stride=4).permute(0, 2, 3, 1)
                positions = model.attention.clifford(coordinates=grid_coordinates(grid_height, grid_width))
                output = model(images)
                self.assertEqual(output.shape, (2, grid_height * grid_width, 32))
                restored = output.unflatten(1, (grid_height, grid_width))
                torch.testing.assert_close(restored, model.norm(
                    feature_map + positions.unflatten(0, (grid_height, grid_width))
                ))

        bare = small(abs_pos_embed=False)
        self.assertIsNone(bare.attention.clifford)
        images = torch.randn(1, 3, 12, 16, dtype=torch.float64)
        expected = bare.patch_embed(bare.patchify(images.unsqueeze(2).unsqueeze(3).unsqueeze(-1)))
        torch.testing.assert_close(bare(images), bare.norm(expected))

    def test_rotary_attention_reference(self):
        model = small()
        spec = model.attention.canvases[0].working
        # One frequency set per head; a quarter of each set's 8 pairs is unrotated.
        norms = model.attention.ropes[0].frequency_vectors.norm(dim=-1)
        self.assertEqual((norms == 0).sum(-1).tolist(), [2, 2])
        attn = model.attention.layers[0]
        nn.init.normal_(attn.W_o, std=0.2)
        x = torch.randn(2, math.prod(spec.canonical_shape), 32, dtype=torch.float64)
        q, k, v = (
            (x @ weight.T).unflatten(-1, (2, 16)).transpose(1, 2)
            for weight in (attn.W_q, attn.W_k, attn.W_v)
        )
        q, k = (reference_rotation(model.attention.ropes[0], F.rms_norm(t, (16,)), grid_coordinates(3, 4))
                for t in (q, k))
        weights = (q @ k.transpose(-2, -1) / math.sqrt(16)).softmax(-1)
        expected = (weights @ v).transpose(1, 2).flatten(2) @ attn.W_o.T
        torch.testing.assert_close(model.attention.forward_layer(0, x, x), expected)
        with self.assertRaises(ValueError):
            model.attention.forward_layer(0, x[:, :5], x[:, :5])

        unrotated = small(rope=False)
        self.assertEqual(len(unrotated.attention.ropes), 0)
        self.assertTrue(all('rope' not in unrotated.attention.attention_args(i) for i in range(2)))

    def test_fresh_residual_branches_are_zero_and_canvas_is_fixed(self):
        model = small()
        x = torch.randn(2, 12, 32, dtype=torch.float64)
        for i, mlp in enumerate(model.mlps):
            torch.testing.assert_close(model.attention.forward_layer(i, x, x), torch.zeros_like(x))
            torch.testing.assert_close(mlp(x), torch.zeros_like(x))
        with self.assertRaisesRegex(ValueError, 'geometry'):
            model(torch.randn(1, 3, 8, 8, dtype=torch.float64))
        with self.assertRaises(ValueError):
            small(img_size=(13, 16))

    def test_optimizer_routing_and_training(self):
        backbone = small(dtype=torch.float32)
        head = nn.Linear(32, 5)
        head.weight = Logit(head.weight)
        model = nn.ModuleDict({'backbone': backbone, 'head': head})
        optimizer = MuonAdam(model, lr_muon=0.02, lr_adam=3e-3)
        routing = optimizer.overview()['optimizer'].map(lambda cls: cls.__name__)
        on_muon = {address for address, name in routing.items() if name == 'Muon'}
        expected = {
            address for address, parameter in model.named_parameters()
            if parameter.ndim >= 2 and address != 'head.weight'
        }
        self.assertEqual(on_muon, expected)

        images, labels = torch.randn(8, 3, 12, 16), torch.arange(8) % 5
        losses = []
        for _ in range(25):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(backbone(images).mean(1)), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], 0.25 * losses[0])

    def test_compiled_fullgraph_matches_eager(self):
        model = small()
        for attn, mlp in zip(model.attention.layers, model.mlps):
            nn.init.normal_(attn.W_o, std=0.1)
            nn.init.normal_(mlp.W_down, std=0.1)
        checkpoint = model.state_dict()
        for height, width in ((12, 16), (8, 8)):
            model = small(img_size=(height, width))
            model.load_state_dict(checkpoint)
            compiled = torch.compile(model, backend='aot_eager', fullgraph=True)
            with self.subTest(height=height, width=width):
                images = torch.randn(2, 3, height, width, dtype=torch.float64, requires_grad=True)
                expected = model(images)
                actual = compiled(images)
                torch.testing.assert_close(actual, expected)
                variables = (images, *model.parameters())
                upstream = torch.randn_like(actual)
                for got, want in zip(torch.autograd.grad(actual, variables, upstream),
                                     torch.autograd.grad(expected, variables, upstream)):
                    torch.testing.assert_close(got, want)


if __name__ == '__main__':
    unittest.main()
