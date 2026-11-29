# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA/Inductor checks for the ViT-S/16 backbone with MuonAdam.

Run with ``CUDA_VISIBLE_DEVICES=1 .venv/bin/python tests/smoke_vit_cuda.py``
outside the sandbox when necessary. CUDA absence is an error.
"""

from pathlib import Path
import sys
import time
import unittest

import torch
from torch import nn
from torch._dynamo.utils import counters
from torch.nn import functional as F

from little_engine_core.optim import MuonAdam
from little_engine_core.params import Logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from vit import vit_small_patch16


def classifier(img_size=224):
    backbone = vit_small_patch16(device='cuda', img_size=img_size)
    for attn, mlp in zip(backbone.attention.layers, backbone.mlps):
        # Nonzero residual outputs make every block contribute to the comparison.
        nn.init.normal_(attn.W_o, std=0.02)
        nn.init.normal_(mlp.W_down, std=0.02)
    head = nn.Linear(384, 1000, device='cuda')
    head.weight = Logit(head.weight)
    return nn.ModuleDict({'backbone': backbone, 'head': head})


class ViTCudaTests(unittest.TestCase):
    def setUp(self):
        torch.compiler.reset()
        counters.clear()
        torch.manual_seed(97)

    def test_compiled_bf16_matches_fp32_eager(self):
        model = classifier()
        checkpoint = model.state_dict()
        for height, width in ((224, 224), (160, 256)):
            model = classifier(img_size=(height, width))
            model.load_state_dict(checkpoint)
            compiled = torch.compile(model['backbone'], fullgraph=True)
            with self.subTest(height=height, width=width):
                images = torch.randn(4, 3, height, width, device='cuda')
                expected = model['backbone'](images)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    actual = compiled(images)
                self.assertEqual(actual.shape, (4, height * width // 256, 384))
                relative = ((actual.float() - expected).norm() / expected.norm()).item()
                self.assertLess(relative, 2e-2)
                grads = torch.autograd.grad(actual.float().square().mean(),
                                            list(model['backbone'].parameters()))
                self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        self.assertEqual(dict(counters['graph_break']), {})

    def test_muon_adam_training_steps(self):
        model = classifier()
        optimizer = MuonAdam(model, lr_muon=0.02, lr_adam=1e-3)
        compiled = torch.compile(model['backbone'], fullgraph=True)
        images = torch.randn(32, 3, 224, 224, device='cuda')
        labels = torch.randint(0, 1000, (32,), device='cuda')
        losses = []
        for step in range(30):
            if step == 10:
                torch.cuda.synchronize()
                start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = F.cross_entropy(model['head'](compiled(images).mean(1)), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        torch.cuda.synchronize()
        rate = 20 * images.shape[0] / (time.perf_counter() - start)
        print(f'\n  ViT-S/16 train step at batch 32: {rate:.0f} img/s; '
              f'loss {losses[0]:.3f} -> {losses[-1]:.3f}', flush=True)
        self.assertLess(losses[-1], 0.5 * losses[0])
        self.assertEqual(dict(counters['graph_break']), {})


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; run outside the sandbox if necessary.')
    print(f'PyTorch {torch.__version__}; {torch.cuda.get_device_name(0)}', flush=True)
    unittest.main(verbosity=2)
