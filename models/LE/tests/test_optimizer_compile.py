# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muon compilation preserves lazy state, checkpointing, and CUDA graph replay.

CPU: python tests/test_optimizer_compile.py MuonCompileTests
CUDA (select an idle GPU):
    CUDA_VISIBLE_DEVICES=1 LITTLE_ENGINE_TEST_CUDA_COMPILE=1 \\
        python tests/test_optimizer_compile.py MuonCudaCompileTests
"""

from copy import deepcopy
import os
import unittest
from unittest.mock import patch

import torch

from little_engine_core.optim import Muon, NorMuon


def make_optimizer(kind, params, *, batch_parallel=True):
    # Cover equal-shape batching, a wide matrix, and an explicit matrix stack.
    return kind([
        {'params': params[:3]},
        {'params': params[3:], 'fan_out_axes': (1,), 'fan_in_axes': (2,)},
    ], lr=.003, weight_decay=.1, matrix_batch_size=2,
        batch_parallel=batch_parallel)


def make_parameters(device='cpu'):
    return [torch.nn.Parameter(torch.randn(shape, device=device))
            for shape in ((8, 4), (8, 4), (4, 8), (2, 8, 4))]


def assign_gradients(expected, actual, active):
    for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
        grad = torch.randn_like(left) if index in active else None
        left.grad = grad
        right.grad = None if grad is None else grad.clone()


def assert_matches(test, expected, actual, expected_opt, actual_opt):
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right)
        test.assertEqual(left in expected_opt.state, right in actual_opt.state)
        if left not in expected_opt.state:
            continue
        expected_state, actual_state = expected_opt.state[left], actual_opt.state[right]
        test.assertEqual(expected_state.keys(), actual_state.keys())
        for name, value in expected_state.items():
            torch.testing.assert_close(value, actual_state[name])


class MuonCompileTests(unittest.TestCase):
    def tearDown(self):
        torch.compiler.reset()

    def test_eager_closure_and_sparse_gradient_contract(self):
        for kind in (Muon, NorMuon):
            with self.subTest(optimizer=kind.__name__):
                param = torch.nn.Parameter(torch.randn(8, 4))
                optimizer = kind([param], lr=.003)
                before = param.detach().clone()
                losses = []

                def closure():
                    optimizer.zero_grad(set_to_none=True)
                    loss = param.square().sum()
                    loss.backward()
                    losses.append(loss)
                    return loss

                self.assertIs(optimizer.step(closure), losses[0])
                self.assertEqual(len(losses), 1)
                self.assertFalse(torch.equal(param, before))
                sparse_param = torch.nn.Parameter(torch.ones(8, 4))
                sparse_param.grad = torch.ones_like(sparse_param).to_sparse()
                sparse_optimizer = kind([sparse_param])
                with self.assertRaisesRegex(RuntimeError, 'sparse gradients'):
                    sparse_optimizer.step()
                self.assertEqual(len(sparse_optimizer.state), 0)

    def test_fullgraph_fresh_state_and_missing_gradients(self):
        for kind in (Muon, NorMuon):
            for batched in (False, True):
                with self.subTest(optimizer=kind.__name__, batched=batched):
                    torch.compiler.reset()
                    torch.manual_seed(31)
                    expected = make_parameters()
                    actual = deepcopy(expected)
                    expected_opt = make_optimizer(kind, expected, batch_parallel=batched)
                    actual_opt = make_optimizer(kind, actual, batch_parallel=batched)
                    # No eager step or manual state-address marking: compiling
                    # an ordinary fresh optimizer must handle lazy allocation.
                    step = torch.compile(actual_opt.step, backend='eager', fullgraph=True)
                    self.assertEqual(len(actual_opt.state), 0)
                    initially_inactive = actual[2].detach().clone()
                    for active in ({0, 3}, {0, 1, 3}, {0, 1, 3}, {0, 3}, set()):
                        assign_gradients(expected, actual, active)
                        expected_opt.step()
                        self.assertIsNone(step())
                        assert_matches(self, expected, actual, expected_opt, actual_opt)
                    # A parameter that never receives a gradient must have no
                    # optimizer state and must not receive weight decay.
                    self.assertNotIn(actual[2], actual_opt.state)
                    torch.testing.assert_close(actual[2], initially_inactive)

    def test_fullgraph_checkpoint_restore_and_state_replacement(self):
        for kind in (Muon, NorMuon):
            with self.subTest(optimizer=kind.__name__):
                torch.compiler.reset()
                torch.manual_seed(47)
                expected = make_parameters()
                expected_opt = make_optimizer(kind, expected)
                for _ in range(2):
                    for param in expected:
                        param.grad = torch.randn_like(param)
                    expected_opt.step()
                checkpoint = deepcopy(expected_opt.state_dict())
                actual = deepcopy(expected)
                actual_opt = make_optimizer(kind, actual)
                actual_opt.load_state_dict(deepcopy(checkpoint))
                step = torch.compile(actual_opt.step, backend='eager', fullgraph=True)
                for _ in range(3):
                    assign_gradients(expected, actual, {0, 1, 2, 3})
                    expected_opt.step()
                    step()
                    assert_matches(self, expected, actual, expected_opt, actual_opt)
                # Loading a checkpoint replaces state storage. An already
                # compiled callable must follow the new optimizer state.
                expected_opt.load_state_dict(deepcopy(checkpoint))
                actual_opt.load_state_dict(deepcopy(checkpoint))
                for _ in range(3):
                    assign_gradients(expected, actual, {0, 1, 2, 3})
                    expected_opt.step()
                    step()
                    assert_matches(self, expected, actual, expected_opt, actual_opt)


@unittest.skipUnless(
    os.environ.get('LITTLE_ENGINE_TEST_CUDA_COMPILE') == '1' and torch.cuda.is_available(),
    'Set LITTLE_ENGINE_TEST_CUDA_COMPILE=1 with CUDA available to run Inductor capture tests',
)
class MuonCudaCompileTests(unittest.TestCase):
    def tearDown(self):
        torch.compiler.reset()

    def test_inductor_captures_fresh_and_restored_state(self):
        for kind in (Muon, NorMuon):
            for mode in ('reduce-overhead', 'max-autotune'):
                with self.subTest(optimizer=kind.__name__, mode=mode):
                    torch.compiler.reset()
                    torch.manual_seed(59)
                    expected = make_parameters('cuda')
                    actual = deepcopy(expected)
                    expected_opt = make_optimizer(kind, expected)
                    actual_opt = make_optimizer(kind, actual)
                    step = torch.compile(actual_opt.step, mode=mode, fullgraph=True)
                    # Compare identical Inductor arithmetic with capture off.
                    # Polar Express uses bf16, whose eager intermediate rounding
                    # differs under fusion. CPU tests cover eager parity; this
                    # test isolates persistent-state lifetime across CUDA replay.
                    options = {**torch._inductor.list_mode_options(mode),
                               'triton.cudagraphs': False}
                    expected_step = torch.compile(expected_opt.step, options=options,
                                                  fullgraph=True)
                    self.assertEqual(len(actual_opt.state), 0)
                    original_replay = torch.cuda.CUDAGraph.replay
                    replay_count = 0

                    def replay(graph):
                        nonlocal replay_count
                        replay_count += 1
                        return original_replay(graph)

                    # Count real replays, calling the actual CUDA implementation.
                    # Passing numerics alone could hide a silently skipped capture.
                    with patch.object(torch.cuda.CUDAGraph, 'replay', replay):
                        for phase in ('fresh', 'restored', 'replaced'):
                            before = replay_count
                            if phase == 'restored':
                                # Restore exact matching weights/state so bf16
                                # rounding from the first phase cannot accumulate.
                                actual = deepcopy(expected)
                                actual_opt = make_optimizer(kind, actual)
                                actual_opt.load_state_dict(deepcopy(expected_opt.state_dict()))
                                step = torch.compile(actual_opt.step, mode=mode, fullgraph=True)
                            elif phase == 'replaced':
                                with torch.no_grad():
                                    for left, right in zip(expected, actual, strict=True):
                                        right.copy_(left)
                                # Reuse the same compiled callable after state
                                # storage is replaced: guards must invalidate
                                # the old capture rather than update old buffers.
                                actual_opt.load_state_dict(deepcopy(expected_opt.state_dict()))
                            for _ in range(8):
                                torch.compiler.cudagraph_mark_step_begin()
                                assign_gradients(expected, actual, {0, 1, 2, 3})
                                expected_step()
                                step()
                                assert_matches(self, expected, actual, expected_opt, actual_opt)
                            torch.cuda.synchronize()
                            self.assertGreater(replay_count, before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
