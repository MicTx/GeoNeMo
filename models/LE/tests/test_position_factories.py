# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Window recipes: per-window units, defaults, and explicit low-level equivalents."""

from itertools import combinations, product
import math
import unittest

import torch

from little_engine_core.position import (
    CliffordEmbed, GGRoPE, clifford_for_window, ggrope_for_window,
)
from little_engine_core.canvas import raster


# First four 3D directions from the linked ND reference, not the 2D
# golden-angle alternative.
REFERENCE_DIRECTIONS = torch.tensor([
    [0.8928682076350715, 0.43340508950282647, 0.12225543827405652],
    [0.2540564565106107, -0.29189870437509746, -0.9220902685146458],
    [-0.047258321748084024, -0.9843785713700957, 0.16960388926237538],
    [-0.5204985595021777, 0.42100218716926796, -0.7428582690896364],
], dtype=torch.float64)


def signed_subsets(frequencies, max_order):
    """Directions by subset size, then support, then signs (+ before -)."""
    rows = []
    for order in range(1, max_order + 1):
        for support in combinations(range(len(frequencies)), order):
            for tail in product((1, -1), repeat=order - 1):
                row = [0.0] * len(frequencies)
                for index, sign in zip(support, (1, *tail)):
                    row[index] = sign * frequencies[index] / math.sqrt(order)
                rows.append(row)
    return torch.tensor(rows, dtype=torch.float64)


class PositionFactoryTests(unittest.TestCase):
    def setUp(self):
        self.canvas = raster((4, 6, 2, 2, 2), tile_shape_tokens=(2, 2, 1, 2),
                             order="wxyzt")[1]

    def test_clifford_matches_explicit_matrix_and_initialization(self):
        window = {'x': 9, 'y': 33, 'z': 7, 't': 1, 'w': 2}
        torch.manual_seed(61)
        actual = clifford_for_window(
            12, window, axes='tyx', phase_span=math.pi / 2,
            axis_frequency_multipliers={'y': 2, 't': 0.25},
            diagonals='full', init_variance=0.04, device='cpu', dtype=torch.float64,
        )
        torch.manual_seed(61)
        expected = CliffordEmbed(
            12, signed_subsets([math.pi / 16, math.pi / 32, math.pi / 8], 3), axes='xyt',
            init_variance=0.04, device='cpu', dtype=torch.float64,
        )
        self.assertIs(type(actual), CliffordEmbed)
        self.assertEqual((actual.axes, actual.n_directions), (('x', 'y', 't'), 13))
        for name, value in actual.state_dict().items():
            torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)
        for diagonals, count in (('none', 3), ('pairwise', 9)):
            other = clifford_for_window(4, window, axes='xyt', diagonals=diagonals)
            self.assertEqual(other.n_directions, count)

    def test_ggrope_matches_explicit_tensor_and_bound_raster(self):
        window = {'x': 9, 'y': 33, 'z': 7, 't': 1, 'w': 2}
        actual = ggrope_for_window(
            2, 4, window, axes='tyx', min_freq=0.1, max_freq=3,
            axis_frequency_multipliers={'y': 2, 't': 0.25},
            p_zero_freqs=0.0, device='cpu', dtype=torch.float64, canvas=self.canvas,
        )
        # Set boundaries do not restart the direction sequence.
        magnitudes = torch.tensor([0.1, 3.0], dtype=torch.float64)[None, :, None]
        per_token = torch.tensor([1 / 8, 2 / 32, 0.25], dtype=torch.float64)
        vectors = REFERENCE_DIRECTIONS.reshape(2, 2, 3) * magnitudes * per_token
        expected = GGRoPE(vectors, axes='xyt', canvas=self.canvas)
        self.assertIs(type(actual), GGRoPE)
        self.assertEqual((actual.n_sets, actual.d_head, actual.axes), (2, 4, ('x', 'y', 't')))
        torch.testing.assert_close(actual.frequency_vectors, vectors)
        # Runtime geometry differs from the reference without retuning frequencies.
        value = torch.randn(2, 4, self.canvas.working_tensor_shape()[-2], 4, dtype=torch.float64)
        torch.testing.assert_close(actual(value), expected(value))

    def test_golden_magnitudes_and_zero_pairs(self):
        for count in range(1, 6):
            axes = 'xyztw'[:count]
            model = ggrope_for_window(3, 8, dict.fromkeys(axes, 2), axes=axes, min_freq=0.1,
                                      max_freq=100, p_zero_freqs=0.0, dtype=torch.float64, canvas=self.canvas)
            expected = torch.tensor([0.1, 1, 10, 100], dtype=torch.float64).expand(3, 4)
            torch.testing.assert_close(model.frequency_vectors.norm(dim=-1), expected)
        for proportion, zeros in ((0.25, 1), (0.5, 2), (0.75, 3), (1.0, 4)):
            model = ggrope_for_window(2, 8, {'x': 2}, axes='x', min_freq=0.2, max_freq=1,
                                      p_zero_freqs=proportion, canvas=self.canvas)
            norms = model.frequency_vectors.norm(dim=-1)
            self.assertEqual(int((norms == 0).sum()), 2 * zeros)
            torch.testing.assert_close(norms[:, :zeros], torch.zeros(2, zeros), rtol=0, atol=0)
            if zeros == 3:  # A single nonzero pair has magnitude min_freq.
                torch.testing.assert_close(norms[:, -1], torch.full((2,), 0.2))

    def test_default_phase_and_frequency_units(self):
        window = {'x': 9, 'y': 33, 't': 1}
        clifford = clifford_for_window(6, window, axes='xyt', dtype=torch.float64)
        rope = ggrope_for_window(1, 8, window, axes='xyt', dtype=torch.float64, canvas=self.canvas)
        torch.testing.assert_close(clifford.frequency_vectors.diag(),
                                   torch.tensor([math.pi / 8, math.pi / 32, math.pi], dtype=torch.float64))
        # Phase advance from a window's first token to its last, in radians per window.
        steps = torch.tensor([8, 32, 1], dtype=torch.float64)
        torch.testing.assert_close((rope.frequency_vectors * steps).norm(dim=-1)[0],
                                   torch.tensor([0, 0.4, 4, 40], dtype=torch.float64))
        self.assertEqual(clifford.init_variance, 0.01)
        self.assertEqual(ggrope_for_window(1, 8, window, axes='xyt', canvas=self.canvas).frequency_vectors.dtype,
                         torch.get_default_dtype())
        # Changing caller-owned dictionaries cannot mutate a constructed module.
        window['x'] = 17
        slower = ggrope_for_window(1, 8, window, axes='xyt', dtype=torch.float64, canvas=self.canvas)
        torch.testing.assert_close(slower.frequency_vectors[..., 0], rope.frequency_vectors[..., 0] / 2)
        torch.testing.assert_close(slower.frequency_vectors[..., 1:], rope.frequency_vectors[..., 1:])

    def test_geometry_and_multiplier_validation(self):
        for factory, positional in ((clifford_for_window, (4,)), (ggrope_for_window, (1, 4))):
            for changes in (
                {'window_tokens': {}}, {'window_tokens': {'q': 3}},
                {'window_tokens': {'x': 0}}, {'window_tokens': {'x': True}},
                {'window_tokens': {'x': 3.5}}, {'axes': ''}, {'axes': 'xx'},
                {'axes': 'q'}, {'axes': ['x']}, {'axes': 'xy'},
                {'axis_frequency_multipliers': {'y': 1}},
                {'axis_frequency_multipliers': {'x': 0}},
                {'axis_frequency_multipliers': {'x': -1}},
                {'axis_frequency_multipliers': {'x': True}},
                {'axis_frequency_multipliers': {'x': math.nan}},
                {'axis_frequency_multipliers': {'x': math.inf}},
            ):
                with self.subTest(factory=factory.__name__, changes=changes), self.assertRaises(ValueError):
                    factory(*positional, **({'window_tokens': {'x': 9}, 'axes': 'x'} | changes),
                            **({'canvas': raster((1, 1, 1, 1, 1))[1]} if factory is ggrope_for_window else {}))
            for changes in ({'window_tokens': (9,)}, {'axis_frequency_multipliers': []}):
                with self.assertRaises(TypeError):
                    factory(*positional, **({'window_tokens': {'x': 9}, 'axes': 'x'} | changes),
                            **({'canvas': raster((1, 1, 1, 1, 1))[1]} if factory is ggrope_for_window else {}))
            with self.assertRaises(TypeError):
                factory(*positional, {'x': 9})  # axes must be explicit
        for changes in ({'phase_span': 0}, {'phase_span': -1}, {'phase_span': True},
                        {'phase_span': math.nan}, {'phase_span': math.inf},
                        {'diagonals': True}, {'diagonals': 'diagonal'}, {'init_variance': -1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                clifford_for_window(4, {'x': 9}, axes='x', **changes)
        for positional, changes in (
            ((0, 4), {}), ((True, 4), {}), ((1, 3), {}), ((1, 0), {}),
            ((1, 4), {'min_freq': 0}), ((1, 4), {'min_freq': math.nan}),
            ((1, 4), {'max_freq': math.inf}), ((1, 4), {'max_freq': 0.1}),
            ((1, 4), {'p_zero_freqs': -0.1}), ((1, 4), {'p_zero_freqs': 1.1}),
            ((1, 4), {'p_zero_freqs': math.nan}), ((1, 4), {'dtype': torch.int64}),
        ):
            with self.subTest(positional=positional, changes=changes), self.assertRaises(ValueError):
                ggrope_for_window(*positional, {'x': 9}, axes='x', **changes, canvas=self.canvas)


if __name__ == '__main__':
    unittest.main()
