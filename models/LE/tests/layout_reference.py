# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, independent coordinate enumerators for layout tests.

These helpers operate on explicit geometry, without calling canvas execution or
coordinate generation. IDs label the canonical t,z,y,x,w stream.
"""

from itertools import product

import torch


def reference_coordinates(shape, tile=(1, 1, 1, 1), order='tzyxw'):
    axes = {axis: i for i, axis in enumerate('xyztw')}
    tile = (*tile, 1)

    def key(coord):
        return (tuple(coord[axes[a]] // tile[axes[a]] for a in order)
                + tuple(coord[i] % tile[i] for i in (3, 2, 1, 0)))

    return torch.tensor(sorted(product(*(range(n) for n in shape)), key=key))


def reference_stream(shape, tile=(1, 1, 1, 1), order='tzyxw'):
    x, y, z, t, w = reference_coordinates(shape, tile, order).unbind(-1)
    nx, ny, nz, _, nw = shape
    return ((((t * nz + z) * ny + y) * nx + x) * nw + w)
