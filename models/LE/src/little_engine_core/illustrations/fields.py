# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact 2D connectivity for illustrations, derived from the library's own masks.

Attention connectivity comes from the STA mask predicate evaluated on CPU index
tensors and rerastered to canonical pixel raster, so drawings cannot drift from
``build_sta_xyztw``. Convolution connectivity is plain zero-padded box geometry.
Masks are boolean ``[y, x]``.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..attn.block_masks import _sta_xyztw_mask_mod
from ..canvas import raster, build_permutation
from ..attn.block_masks import _sta_geometry


__all__ = ['Box', 'bounding_box', 'sta_connectivity', 'sta_window_starts', 'attention_receptive_fields',
           'conv_receptive_fields']


@dataclass(frozen=True)
class Box:
    """Half-open cell box ``[x0, x1) x [y0, y1)``."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def bounding_box(mask: torch.Tensor, *, exact: bool = True) -> Box:
    """Bounding box of a ``[y, x]`` mask; ``exact`` asserts the mask fills it."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    box = Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    if exact and int(mask.sum()) != box.width * box.height:
        raise ValueError('mask is not a filled rectangle')
    return box


def sta_connectivity(
    canvas: tuple[int, int], tile: tuple[int, int], window_tiles: tuple[int, int],
    stride_tiles: tuple[int, int] = (1, 1), *, w: int = 1,
    readout_w_start: int | None = None, readout_tokens_per_window: int | None = None,
) -> torch.Tensor:
    """``[q, kv]`` STA connectivity of an ``(x, y, w)`` token canvas, in pixel raster.

    Both axes index canonical pixel raster (w fastest, then x), so rows reshape
    to ``[y, x, w]`` masks, or ``[y, x]`` when ``w == 1``. Readout options are
    passed through to the mask predicate unchanged.
    """
    _, tiled = raster((*canvas, 1, 1, w), tile_shape_tokens=(*tile, 1, 1))
    _, pixel = raster((*canvas, 1, 1, w))
    _, grid, count = _sta_geometry(pixel, (*tile, 1, 1))
    mask_mod = _sta_xyztw_mask_mod(
        grid, (*window_tiles, 1, 1), count, (*stride_tiles, 1, 1),
        readout_w_start=readout_w_start, readout_tokens_per_window=readout_tokens_per_window,
    )
    index = torch.arange(canvas[0] * canvas[1] * w)
    zero = torch.zeros((), dtype=torch.int64)
    allowed = mask_mod(zero, zero, index[:, None], index[None, :])
    # pixel_tensor = tiled_tensor.index_select(0, perm)
    perm = build_permutation(tiled, pixel, device='cpu')
    return allowed[perm][:, perm]


def sta_window_starts(canvas: int, tile: int, window_tiles: int) -> list[int]:
    """Token offset of each query tile's window along one axis of a square canvas.

    Derived from :func:`sta_connectivity` and checked to be separable, so the
    same list serves both axes.
    """
    tiles = canvas // tile
    connectivity = sta_connectivity((canvas, canvas), (tile, tile), (window_tiles, window_tiles))
    boxes = {(tx, ty): bounding_box(connectivity[ty * tile * canvas + tx * tile].view(canvas, canvas))
             for ty in range(tiles) for tx in range(tiles)}
    starts = [boxes[tx, 0].x0 for tx in range(tiles)]
    if any(box.x0 != starts[tx] or box.y0 != starts[ty] for (tx, ty), box in boxes.items()):
        raise AssertionError('STA windows are not separable per axis')
    return starts


def attention_receptive_fields(connectivity: torch.Tensor, query: int, layers: int) -> list[torch.Tensor]:
    """Keys reaching ``query``'s output through 1..``layers`` stacked layers.

    Returns flat boolean masks over the key axis. Residual paths are implied:
    every mask here includes the query itself.
    """
    reach = connectivity[query].clone()
    fields = [reach]
    for _ in range(layers - 1):
        reach = (reach.float() @ connectivity.float()) > 0
        fields.append(reach)
    return fields


def conv_receptive_fields(canvas: tuple[int, int], query: tuple[int, int], kernel: int, layers: int) -> list[torch.Tensor]:
    """``[y, x]`` input masks reaching ``query`` through stacked stride-1 convs."""
    reach = torch.zeros(1, 1, canvas[1], canvas[0])
    reach[0, 0, query[1], query[0]] = 1
    fields = []
    for _ in range(layers):
        reach = F.max_pool2d(reach, kernel, stride=1, padding=kernel // 2)
        fields.append(reach[0, 0] > 0)
    return fields
