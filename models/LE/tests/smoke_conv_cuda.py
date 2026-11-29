# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA GCU layout, autocast, gradients and fullgraph compilation checks."""
import unittest
import torch
from torch import nn
from little_engine_core.conv import GatedConvUnit


class GcuCudaTests(unittest.TestCase):
    def test_compile_and_autocast(self):
        torch.manual_seed(731)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        for rank in (1,2,3):
            for mode in ('linear','bilinear','default'):
                with self.subTest(rank=rank,mode=mode):
                    if mode == 'default':
                        model=GatedConvUnit(192,kernel_stage_1_shape=(3,)*rank).cuda()
                    else:
                        model=GatedConvUnit(8,kernel_stage_1_shape=(3,)*rank,
                            kernel_stage_2_shape=(3,)*rank,d_mix=8,d_mid=16,
                            d_gate=8,d_out=4,pad_out=True,project_out=True,groups=8,n_heads=2,
                            gate_mode=mode,head_dim=3 if mode=='bilinear' else None,
                            norm=nn.GroupNorm(2,8)).cuda()
                    fmt=(torch.contiguous_format,torch.channels_last,torch.channels_last_3d)[rank-1]
                    x=torch.randn(2,model.d_model,*((5,)*rank),device='cuda').contiguous(memory_format=fmt).requires_grad_()
                    compiled=torch.compile(model,mode='reduce-overhead',fullgraph=True)
                    for dtype in (torch.float32,torch.bfloat16):
                        torch.compiler.cudagraph_mark_step_begin()
                        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):
                            expected=model(x)
                            actual=compiled(x)
                        # The default returns unit-scale normalized values rather than
                        # passing through the 0.1-scaled learned output projection.
                        atol = .016 if mode == 'default' else .004
                        tolerance=dict(atol=atol,rtol=.04) if dtype==torch.bfloat16 else dict(atol=1e-5,rtol=1e-4)
                        torch.testing.assert_close(actual,expected,**tolerance)
                        self.assertTrue(actual.is_contiguous(memory_format=fmt))
                        self.assertEqual(torch.count_nonzero(actual[:,model.d_out:]),0)
                        u=torch.randn_like(actual)
                        variables=(x,*model.parameters())
                        for a,b in zip(torch.autograd.grad(actual,variables,u),torch.autograd.grad(expected,variables,u)):
                            if dtype == torch.bfloat16:
                                # Parameter reductions can cancel near zero; compare
                                # aggregate and peak error rather than elementwise
                                # relative error at those cancellation points.
                                error=(a-b).float()
                                scale=b.float()
                                self.assertLessEqual(error.norm().item(), .03*scale.norm().item()+1e-4)
                                self.assertLessEqual(error.abs().max().item(), .04*scale.abs().max().item()+.004)
                            else:
                                grad_tol = dict(atol=2e-5,rtol=2e-4) if mode == 'default' else tolerance
                                torch.testing.assert_close(a,b,**grad_tol)
                        del actual,expected
                    torch.compiler.reset()


if __name__=='__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    unittest.main(verbosity=2)
