# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA device conversion, fullgraph attention, and persistent resource storage.

Run .venv/bin/python tests/smoke_resources_cuda.py outside the sandbox if needed.
"""

import unittest
import torch
from torch import nn
from torch.nn import functional as F
from torch._dynamo.utils import counters

from little_engine_core.attn import make_sta_attention
from little_engine_core.canvas import raster, pixel_grid, Rearrange

from layout_reference import reference_stream


class Owner(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = make_sta_attention(
            [(2, 1, 1, 1)] * 2, raster((256, 1, 1, 1, 1))[0],
            tile_shape_tokens=(64, 1, 1, 1),
            d_model=64, n_q_heads=2, n_kv_heads=1, d_head_qk=32,
            rope={'axes': 'x'},
        )
        for layer in self.attention.layers:
            nn.init.normal_(layer.W_o, std=.1)

    def forward(self, x):
        return (self.attention.forward_layer(0, x, x)
                + self.attention.forward_layer(1, x, x))


class ResourceCudaTests(unittest.TestCase):
    def setUp(self):
        torch.compiler.reset()
        counters.clear()
        torch.manual_seed(73)

    def reference(self, owner, x):
        mask = owner.attention.masks[0].block_mask
        idx = torch.arange(x.shape[-2], device=x.device)
        allowed = mask.mask_mod(0, 0, idx[:, None], idx[None, :])
        outputs = []
        for i, layer in enumerate(owner.attention.layers):
            args = owner.attention.attention_args(i)
            args.pop('block_mask')
            args['attention_op'] = F.scaled_dot_product_attention
            outputs.append(layer(x, x, attn_mask=allowed, **args))
        return sum(outputs)

    def test_parent_moves_masks_and_fullgraph_gradients(self):
        owner = Owner()
        old = owner.attention.masks[0].block_mask
        # Compile before the first device conversion to exercise deferred tracing.
        compiled = torch.compile(owner, fullgraph=True)
        devices = ['cuda:0', 'cpu', 'cuda:0']
        if torch.cuda.device_count() > 1:
            devices.append('cuda:1')
        for device in devices:
            owner.to(device)
            current = owner.attention.masks[0].block_mask
            self.assertEqual(current.kv_indices.device, torch.device(device))
            self.assertIs(owner.attention.attention_args(0)['block_mask'],
                          owner.attention.attention_args(1)['block_mask'])
            if device == 'cpu':
                continue
            self.assertIsNot(current, old)
            x = torch.randn(2, 256, 64, device=device, requires_grad=True)
            expected = self.reference(owner, x)
            actual = compiled(x)
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
            variables = (x, *owner.parameters())
            upstream = torch.randn_like(actual)
            for got, want in zip(torch.autograd.grad(actual, variables, upstream),
                                 torch.autograd.grad(expected, variables, upstream)):
                torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3)
        self.assertEqual(dict(counters['graph_break']), {})

    def test_cuda_graph_replay_preserves_mask_storage(self):
        owner = Owner().cuda()
        mask = owner.attention.masks[0].block_mask
        snapshots = [(t, t.clone()) for t in mask.as_tuple() if isinstance(t, torch.Tensor)]
        compiled = torch.compile(owner, fullgraph=True, mode='reduce-overhead')
        with torch.no_grad():
            x = torch.randn(2, 256, 64, device='cuda')
            expected = self.reference(owner, x)
            for _ in range(4):
                torch.compiler.cudagraph_mark_step_begin()
                actual = compiled(x)
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
            torch.compiler.cudagraph_mark_step_begin()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as profile:
                compiled(x)
                torch.cuda.synchronize()
            self.assertTrue(any('cudaGraphLaunch' in e.key for e in profile.key_averages()))
        for tensor, snapshot in snapshots:
            torch.testing.assert_close(tensor, snapshot)
        self.assertIs(owner.attention.attention_args(0)['block_mask'], mask)
        self.assertEqual(dict(counters['graph_break']), {})

    def test_rearrange_parent_move_and_compiled_gradients(self):
        shape = (8, 6, 1, 1, 2)
        src = raster(shape)[1]
        dst = raster(shape, tile_shape_tokens=(2, 3, 1, 1), order='wxyzt')[1]
        owner = nn.Sequential(Rearrange(src, dst)).cuda().bfloat16()
        self.assertEqual(owner[0].indices.dtype, torch.int64)
        indices = owner[0].indices
        compiled = torch.compile(owner, fullgraph=True, mode='reduce-overhead')
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            x = torch.randn(2, src.working_tensor_shape()[-2], 8, device='cuda', requires_grad=True)
            actual = compiled(x)
            expected = x.index_select(-2, reference_stream(shape, (2, 3, 1, 1), 'wxyzt').cuda())
            torch.testing.assert_close(actual, expected)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                                       torch.autograd.grad(expected, x, upstream)[0])
        self.assertIs(owner[0].indices, indices)
        self.assertEqual(dict(counters['graph_break']), {})

    def test_explicit_canvas_transitions_with_compiled_sta(self):
        class Tiled(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = make_sta_attention(
                    [(2, 1, 1, 1)], raster((32, 16, 1, 1, 1))[0],
                    tile_shape_tokens=(8, 8, 1, 1), d_model=64,
                    rope={'axes': 'xy'}, device='cuda',
                )
                nn.init.normal_(self.attention.layers[0].W_o, std=.1)

            def forward(self, x):
                h = self.attention.to_attention[0](x)
                h = self.attention.forward_layer(0, h, h)
                return self.attention.from_attention[0](h)

        owner = Tiled()
        compiled = torch.compile(owner, fullgraph=True)
        x = torch.randn(2, 512, 64, device='cuda', requires_grad=True)
        actual = compiled(x)
        setup = owner.attention
        idx = torch.arange(512, device='cuda')
        allowed = setup.masks[0].block_mask.mask_mod(0, 0, idx[:, None], idx[None, :])
        h = setup.to_attention[0](x)
        args = setup.attention_args(0)
        args.pop('block_mask')
        args['attention_op'] = F.scaled_dot_product_attention
        expected = setup.from_attention[0](setup.layers[0](h, h, attn_mask=allowed, **args))
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
        upstream = torch.randn_like(actual)
        variables = (x, *owner.parameters())
        for got, want in zip(torch.autograd.grad(actual, variables, upstream),
                             torch.autograd.grad(expected, variables, upstream)):
            torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3)
        self.assertEqual(dict(counters['graph_break']), {})

    def test_patch_packing_inverse_cuda_fullgraph(self):
        image = pixel_grid((12, 8, 1, 1, 1))
        patches, _ = raster((12, 8, 1, 1, 1), (3, 2, 1, 1, 1),
                            tile_shape_tokens=(2, 2, 1, 1), order='xytzw')
        patchify = Rearrange(image, patches, mode='einops')
        unpatchify = Rearrange(patches, image, mode='einops')
        owner = nn.Sequential(patchify, nn.SiLU(), unpatchify).cuda()
        compiled = torch.compile(owner, fullgraph=True)
        x = torch.randn(2, 3, 1, 1, 8, 12, 1, device='cuda', requires_grad=True)
        torch.testing.assert_close(unpatchify(patchify(x)), x, rtol=0, atol=0)
        actual, expected = compiled(x), F.silu(x)
        torch.testing.assert_close(actual, expected)
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                                   torch.autograd.grad(expected, x, upstream)[0])
        self.assertEqual(dict(counters['graph_break']), {})


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required.')
    unittest.main(verbosity=2)
