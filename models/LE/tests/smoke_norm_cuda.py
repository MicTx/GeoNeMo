# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA numerical and fullgraph checks for the local-centering bakeoff."""

import unittest

import torch
from torch._dynamo.utils import counters

from little_engine_core.norm import LocalMeanCenter
from test_norm import reference_center


class CenterCudaTests(unittest.TestCase):
    def test_values_gradients_and_compilation(self):
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(79)
        for rank in (2, 3):
            fmt = torch.channels_last if rank == 2 else torch.channels_last_3d
            shape = (2, 4, 5, 7) if rank == 2 else (2, 4, 2, 5, 7)
            for size in (3, 7):
                for stride in (1, size):
                    for backend in ('avgpool', 'conv', 'conv_bf16'):
                        for dtype in (torch.float32, torch.bfloat16):
                            with self.subTest(rank=rank, size=size, stride=stride, backend=backend, dtype=dtype):
                                torch.compiler.reset()
                                counters.clear()
                                kernel = (size,) * rank
                                model = LocalMeanCenter(kernel, stride=stride, backend=backend)
                                x = torch.randn(shape, device='cuda', dtype=dtype).contiguous(memory_format=fmt).requires_grad_()
                                cpu = x.detach().cpu().double().requires_grad_()
                                expected = reference_center(cpu, kernel, (stride,) * rank)
                                upstream = torch.randn_like(x)
                                expected_grad, = torch.autograd.grad(expected, cpu, upstream.cpu().double())
                                compiled = torch.compile(model, fullgraph=True, mode='reduce-overhead')
                                for call in (model, compiled):
                                    torch.compiler.cudagraph_mark_step_begin()
                                    with torch.autocast('cuda', dtype=torch.bfloat16):
                                        actual = call(x)
                                    grad, = torch.autograd.grad(actual, x, upstream)
                                    tol = dict(rtol=.01, atol=.016) if dtype == torch.bfloat16 or backend == 'conv_bf16' else dict(rtol=2e-5, atol=2e-6)
                                    torch.testing.assert_close(actual.cpu(), expected.to(dtype), **tol)
                                    torch.testing.assert_close(grad.cpu(), expected_grad.to(dtype), **tol)
                                    self.assertTrue(actual.is_contiguous(memory_format=fmt))
                                    del actual, grad
                                self.assertEqual(dict(counters['graph_break']), {})


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    unittest.main(verbosity=2)
