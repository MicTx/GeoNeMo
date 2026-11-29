# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position geometry, broadcasting, initialization, and training behavior."""

import math
import unittest

import torch

from little_engine_core.params import Projection, collect_metadata, resolved
from little_engine_core.position import CliffordEmbed, clifford_for_window


def unprojected(frequencies, diagonals='none'):
    """Expose circle features through an identity projection; frequencies in radians per token."""
    # Two-token windows have one step, so per-window phases equal per-token ones.
    recipe = clifford_for_window(1, dict.fromkeys(frequencies, 2), axes=''.join(frequencies),
                                 phase_span=1, axis_frequency_multipliers=frequencies,
                                 diagonals=diagonals, dtype=torch.float64)
    model = CliffordEmbed(2 * recipe.n_directions, recipe.frequency_vectors,
                          axes=''.join(recipe.axes), init_variance=0, dtype=torch.float64)
    with torch.no_grad():
        model.W.copy_(torch.eye(model.d_model, dtype=torch.float64))
    return model


class CliffordEmbedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_explicit_frequency_matrix(self):
        vectors = torch.tensor([[0.3, -1.2], [2.0, 0.0], [0.0, 0.7]], dtype=torch.float64)
        model = CliffordEmbed(6, vectors, axes='xt', init_variance=0, dtype=torch.float64)
        self.assertEqual((model.axes, model.n_directions), (('x', 't'), 3))
        torch.testing.assert_close(model.frequency_vectors, vectors, rtol=0, atol=0)
        vectors.zero_()  # Caller-owned tensors cannot mutate the module.
        self.assertGreater(model.frequency_vectors.abs().sum().item(), 0)
        with torch.no_grad():
            model.W.copy_(torch.eye(6, dtype=torch.float64))
        coords = torch.randn(4, 2, dtype=torch.float64)
        theta = coords @ model.frequency_vectors.T
        expected = torch.stack((theta.cos(), theta.sin()), -1).flatten(-2) / math.sqrt(3)
        torch.testing.assert_close(model(coordinates=coords), expected)
        for dtype, frequency_dtype in ((torch.float64, torch.float64), (torch.float32, torch.float32),
                                       (torch.bfloat16, torch.float32)):
            other = CliffordEmbed(4, vectors, axes='xt', init_variance=0.01, dtype=dtype)
            self.assertEqual(other.frequency_vectors.dtype, frequency_dtype)

    def test_ancestor_space_and_time_conventions(self):
        space = unprojected({'y': math.tau, 'x': math.tau})
        self.assertEqual(space.axes, ('x', 'y'))
        coords = torch.randn(2, 7, 2, dtype=torch.float64)
        x, y = (coords * math.tau).unbind(-1)
        expected = torch.stack((x.cos(), x.sin(), y.cos(), y.sin()), -1) / math.sqrt(2)
        torch.testing.assert_close(space(coordinates=coords), expected)

        time = unprojected({'t': math.pi / 15})
        t = torch.arange(16).unsqueeze(-1)
        theta = t[:, 0].double() * math.pi / 15
        torch.testing.assert_close(time(coordinates=t), torch.stack((theta.cos(), theta.sin()), -1))
        # Extending the grid must not rescale existing positions.
        torch.testing.assert_close(time(coordinates=torch.arange(40).unsqueeze(-1))[:16], time(coordinates=t))

    def test_anisotropic_diagonal_phases(self):
        model = unprojected({'x': 2.0, 'y': 4.0}, 'pairwise')
        coords = torch.tensor([[0.3, 1.7], [2.1, -0.4]], dtype=torch.float64)
        x, y = coords.unbind(-1)
        theta = torch.stack((2*x, 4*y, (2*x + 4*y)/math.sqrt(2),
                             (2*x - 4*y)/math.sqrt(2)), -1)
        expected = torch.stack((theta.cos(), theta.sin()), -1).flatten(-2) / 2
        torch.testing.assert_close(model(coordinates=coords), expected)
        torch.testing.assert_close(model.frequency_vectors[2:].norm(dim=-1),
                                   torch.full((2,), math.sqrt(10), dtype=torch.float64))

    def test_direction_sets_and_unit_norm(self):
        for count in range(1, 6):
            for mode, directions in (
                ('none', count), ('pairwise', count**2), ('full', (3**count - 1)//2),
            ):
                with self.subTest(count=count, mode=mode):
                    model = unprojected(dict.fromkeys('xyztw'[:count], 2.0), mode)
                    vectors = model.frequency_vectors
                    self.assertEqual(model.n_directions, directions)
                    torch.testing.assert_close(vectors.norm(dim=-1),
                                               torch.full((directions,), 2.0, dtype=torch.float64))
                    # No duplicate or globally opposite directions.
                    signed = torch.cat((vectors, -vectors))
                    self.assertEqual(torch.unique(signed, dim=0).shape[0], 2*directions)
                    coords = torch.randn(11, count, dtype=torch.float64)
                    torch.testing.assert_close(model(coordinates=coords).square().sum(-1),
                                               torch.ones(11, dtype=torch.float64))

    def test_grid_broadcasting_and_flattening(self):
        model = CliffordEmbed(7, torch.tensor([[0.3, 0.0], [0.0, 0.2], [0.3, -0.2]]),
                              axes='xy', init_variance=0.01)
        y, x = torch.meshgrid(torch.arange(3), torch.arange(4), indexing='ij')
        coords = torch.stack((x, y), -1)
        compact = model(coordinates=coords)
        broadcast = model(coordinates=coords.reshape(1, 1, 3, 4, 1, 2))
        self.assertEqual(compact.shape, (3, 4, 7))
        self.assertEqual(broadcast.shape, (1, 1, 3, 4, 1, 7))
        full_coords = coords.reshape(1, 1, 3, 4, 1, 2).expand(2, 5, 3, 4, 6, 2)
        torch.testing.assert_close(broadcast.expand(2, 5, 3, 4, 6, 7), model(coordinates=full_coords))
        torch.testing.assert_close(compact.reshape(-1, 7), model(coordinates=coords.reshape(-1, 2)))
        self.assertEqual(model(coordinates=torch.zeros(2)).shape, (7,))
        self.assertEqual(model(coordinates=torch.empty(0, 2)).shape, (0, 7))

    def test_initialization_metadata_and_state(self):
        for directions in (5, 121):
            vectors = torch.randn(directions, 5)
            model = CliffordEmbed(12000, vectors, axes='xyztw', init_variance=0.04)
            self.assertEqual(set(dict(model.named_parameters())), {'W'})
            self.assertEqual(set(model.state_dict()), {'W', 'frequency_vectors'})
            self.assertEqual(resolved(collect_metadata(model)).at['W', 'role'], Projection)
            self.assertLessEqual(model.W.abs().max().item(), math.sqrt(0.12))
            variance = model(coordinates=torch.randn(3, 5)).var(dim=-1)
            torch.testing.assert_close(variance, torch.full((3,), 0.04), rtol=0.05, atol=0)
            restored = CliffordEmbed(12000, torch.ones(directions, 5), axes='xyztw', init_variance=0.01)
            restored.load_state_dict(model.state_dict())
            coords = torch.randn(3, 5)
            torch.testing.assert_close(restored(coordinates=coords), model(coordinates=coords))
        zero = CliffordEmbed(4, torch.ones(1, 1), axes='w', init_variance=0)
        torch.testing.assert_close(zero(coordinates=torch.randn(3, 1)), torch.zeros(3, 4))

    def test_gradients_and_compilation(self):
        model = unprojected({'x': 0.2, 't': 0.7}, 'pairwise')
        coords = torch.randn(2, 3, 2, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda c: model(coordinates=c), (coords,)))
        compiled = torch.compile(model, backend='aot_eager', fullgraph=True)
        expected, actual = model(coordinates=coords), compiled(coordinates=coords)
        torch.testing.assert_close(actual, expected)
        upstream = torch.randn_like(actual)
        for got, want in zip(torch.autograd.grad(actual, (coords, model.W), upstream),
                             torch.autograd.grad(expected, (coords, model.W), upstream)):
            torch.testing.assert_close(got, want)

    def test_autocast_preserves_phase_precision(self):
        model = unprojected({'x': 0.173, 't': 0.291}, 'full').float()
        coords = torch.tensor([[1234.0, 6789.0], [2345.0, -9876.0]])
        expected = model(coordinates=coords).bfloat16()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            actual = model(coordinates=coords)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        half = CliffordEmbed(4, torch.tensor([[0.173]]), axes='x', init_variance=0.01,
                             dtype=torch.bfloat16)
        self.assertEqual(half(coordinates=torch.arange(4).unsqueeze(-1)).dtype, torch.bfloat16)

    def test_canvas_matches_coordinates_and_compiles(self):
        from little_engine_core.canvas import raster, canvas_coordinates
        module = unprojected({'x': .2, 't': .7}, 'pairwise')
        compiled = torch.compile(module, backend='aot_eager', fullgraph=True)
        for height in (12, 18):
            packed, tokens = raster((8, height, 1, 4, 2), (2, 3, 1, 2, 1),
                                    tile_shape_tokens=(2, 1, 1, 2), order='wxyzt')
            coords = canvas_coordinates(tokens)[:, [0, 3]]
            expected = module(coordinates=coords)
            torch.testing.assert_close(module(canvas=tokens), expected)
            actual = compiled(canvas=tokens)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), module.W)[0],
                                       torch.autograd.grad(expected.sum(), module.W)[0])
            torch.testing.assert_close(module(canvas=tokens.working), expected)
            with self.assertRaises(ValueError):
                module(canvas=packed)
        for kwargs in ({}, {'canvas': tokens, 'coordinates': coords}):
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                module(**kwargs)
        replacement = unprojected({'x': .8, 't': .3}, 'pairwise')
        module.load_state_dict(replacement.state_dict())
        torch.testing.assert_close(module(canvas=tokens), replacement(coordinates=coords))

    def test_invalid_configuration_and_coordinates(self):
        good = {'d_model': 4, 'frequency_vectors': torch.ones(2, 1), 'axes': 'x', 'init_variance': 0.01}
        for changes in (
            {'d_model': 0}, {'d_model': True}, {'frequency_vectors': torch.ones(2)},
            {'frequency_vectors': torch.ones(0, 1)}, {'frequency_vectors': torch.ones(2, 2)},
            {'frequency_vectors': torch.ones(2, 1, dtype=torch.int64)},
            {'frequency_vectors': torch.full((2, 1), math.nan)},
            {'frequency_vectors': torch.full((2, 1), math.inf)},
            {'axes': ''}, {'axes': 'xx'}, {'axes': 'q'}, {'axes': ['x']},
            {'axes': 'tx', 'frequency_vectors': torch.ones(2, 2)},
            {'init_variance': -1}, {'init_variance': math.nan}, {'init_variance': math.inf},
            {'init_variance': True}, {'dtype': torch.int64},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                CliffordEmbed(**(good | changes))
        with self.assertRaises(TypeError):
            CliffordEmbed(**(good | {'frequency_vectors': [[1.0], [2.0]]}))
        for missing in ('axes', 'init_variance'):
            with self.assertRaises(TypeError):
                CliffordEmbed(**{k: v for k, v in good.items() if k != missing})
        model = CliffordEmbed(4, torch.ones(2, 2), axes='xt', init_variance=0.01)
        for coords in (torch.tensor(1.0), torch.zeros(3, 5), torch.zeros(3, 1)):
            with self.assertRaises(ValueError):
                model(coordinates=coords)
        for dtype in (torch.bool, torch.complex64):
            with self.assertRaises(TypeError):
                model(coordinates=torch.ones(3, 2, dtype=dtype))


if __name__ == '__main__':
    unittest.main()
