# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA/Inductor checks for CliffordEmbed and raster-aware GGRoPE.

Run with ``CUDA_VISIBLE_DEVICES=1 .venv/bin/python tests/smoke_position_cuda.py``
outside the sandbox when necessary. CUDA absence is an error.
"""

import unittest

import torch
from torch._dynamo.utils import counters

from little_engine_core.position import GGRoPE, clifford_for_window, ggrope_for_window
from little_engine_core.canvas import raster
from test_ggrope import reference


class PositionCudaTests(unittest.TestCase):
    def setUp(self):
        torch.compiler.reset()
        counters.clear()
        torch.manual_seed(91)
        self.specs = [
            raster((8, height, 2, 2, 2), tile_shape_tokens=(2, 2, 1, 2), order='wxyzt')[1]
            for height in (4, 6)
        ]
        # Two frequency sets over four heads exercise grouped (GQA) rotations.
        self.frequencies = 0.3 * torch.randn(2, 32, 4, dtype=torch.float64)
        self.frequencies[:, :8] = 0
        self.options = dict(axes='xytw', canvas=self.specs[0])

    def check_rope(self, compiled, cpu, spec, dtype, training=False):
        torch.compiler.cudagraph_mark_step_begin()
        with torch.set_grad_enabled(training):
            # Transposed input also exercises the actual projected-Q/K layout.
            x = torch.randn(2, spec.working_tensor_shape()[-2], 4, 64, device='cuda', dtype=dtype)
            x = x.transpose(1, 2).requires_grad_(training)
            ref_x = x.detach().cpu().requires_grad_(training)
            expected = reference(cpu, ref_x, spec)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                actual = compiled(x)
            self.assertEqual(actual.dtype, dtype)
            tolerance = dict(rtol=2e-5, atol=2e-5) if dtype == torch.float32 else dict(rtol=1e-2, atol=2e-2)
            if dtype == torch.float64:
                tolerance = dict(rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(actual.cpu(), expected, **tolerance)
            if training:
                upstream = torch.randn_like(actual)
                expected_grad, = torch.autograd.grad(expected, ref_x, upstream.cpu())
                actual_grad, = torch.autograd.grad(actual, x, upstream)
                torch.testing.assert_close(actual_grad.cpu(), expected_grad, **tolerance)
        torch.cuda.synchronize()

    def test_ggrope_eager_dtypes_and_autocast(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float64):
            with self.subTest(dtype=dtype):
                # Keep frequency buffers in FP32 for BF16 activations.
                buffer_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                cpu = GGRoPE(self.frequencies, **self.options, dtype=buffer_dtype)
                gpu = GGRoPE(self.frequencies, **self.options, dtype=buffer_dtype, device='cuda')
                self.check_rope(gpu, cpu, self.specs[0], dtype, training=True)

    def test_window_helpers_cuda(self):
        window = {'x': 9, 'y': 33, 'z': 2, 't': 1, 'w': 2}
        rope = ggrope_for_window(2, 64, window, axes='xyt', canvas=self.specs[0], device='cuda')
        cpu_rope = ggrope_for_window(2, 64, window, axes='xyt', canvas=self.specs[0])
        torch.testing.assert_close(rope.frequency_vectors.cpu(), cpu_rope.frequency_vectors,
                                   rtol=0, atol=0)
        for dtype in (torch.float32, torch.bfloat16):
            self.check_rope(rope, cpu_rope, self.specs[0], dtype, training=True)

        options = dict(axes='xyt', phase_span=2, diagonals='pairwise')
        clifford = clifford_for_window(64, window, **options, device='cuda')
        cpu_clifford = clifford_for_window(64, window, **options)
        cpu_clifford.load_state_dict({name: value.cpu() for name, value in clifford.state_dict().items()})
        coords = torch.randn(2, 128, 3, device='cuda')
        torch.testing.assert_close(clifford(coordinates=coords).cpu(), cpu_clifford(coordinates=coords.cpu()))

    def test_ggrope_fullgraph_forward_backward(self):
        for spec in self.specs:
            for dtype in (torch.float32, torch.bfloat16):
                torch.compiler.reset()
                counters.clear()
                options = dict(axes='xytw', canvas=spec, dtype=torch.float32)
                cpu = GGRoPE(self.frequencies, **options)
                gpu = GGRoPE(self.frequencies, **options).cuda()
                compiled = torch.compile(gpu, fullgraph=True, mode='reduce-overhead')
                for training in (False, True):
                    for _ in range(3):
                        self.check_rope(compiled, cpu, spec, dtype, training)
                self.assertEqual(dict(counters['graph_break']), {})
                self.assertEqual(counters['inductor']['cudagraph_skips'], 0)

    def test_clifford_compiled_forward_backward_and_autocast(self):
        # Two-token windows with unit phase span give per-token frequencies.
        options = dict(d_model=64, window_tokens={'x': 2, 'y': 2, 't': 2}, axes='xyt',
                       phase_span=1, axis_frequency_multipliers={'x': 0.2, 'y': 0.3, 't': 0.1},
                       diagonals='full')
        gpu = clifford_for_window(**options, device='cuda')
        cpu = clifford_for_window(**options)
        cpu.load_state_dict({name: value.cpu() for name, value in gpu.state_dict().items()})
        compiled = torch.compile(gpu, fullgraph=True, mode='reduce-overhead')
        for autocast in (False, True):
            for length in (128, 128, 256, 256, 128):
                torch.compiler.cudagraph_mark_step_begin()
                coords = (torch.randn(2, length, 3, device='cuda') * 10).requires_grad_()
                ref_coords = coords.detach().cpu().requires_grad_()
                with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
                    expected = cpu(coordinates=ref_coords)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=autocast):
                    actual = compiled(coordinates=coords)
                tolerance = dict(rtol=2e-5, atol=2e-5) if not autocast else dict(rtol=2e-2, atol=2e-3)
                torch.testing.assert_close(actual.cpu(), expected, **tolerance)
                upstream = torch.randn_like(actual)
                actual_grads = torch.autograd.grad(actual, (coords, gpu.W), upstream)
                expected_grads = torch.autograd.grad(expected, (ref_coords, cpu.W), upstream.cpu())
                for got, want in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(got.cpu(), want, **tolerance)
        self.assertEqual(dict(counters['graph_break']), {})


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; run outside the sandbox if necessary.')
    print(f'PyTorch {torch.__version__}; {torch.cuda.get_device_name(0)}', flush=True)
    unittest.main(verbosity=2)
