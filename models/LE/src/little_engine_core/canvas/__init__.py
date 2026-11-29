# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declarative fixed-geometry layouts and explicit tensor conversion.

Canvas stores a complete canonical-LHS -> represented-RHS expression and resolved
axis lengths. TensorLayout adds optional storage preferences; Rearrange enforces
destination storage while accepting arbitrary source strides. See CONTRACT.md for the executable low-level
walkthrough, and README.md for the pixel_grid, raster, and conv_grid helpers.
"""

from .canvas import Canvas, TensorLayout
from .rearrange import Rearrange, build_permutation
from .coordinates import canvas_coordinates
from .factories import pixel_grid, raster, conv_grid

__all__ = ['Canvas', 'TensorLayout', 'Rearrange', 'build_permutation',
           'pixel_grid', 'raster', 'conv_grid', 'canvas_coordinates']
