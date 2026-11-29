# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coordinate payloads in a token canvas's working sequence order."""

from collections.abc import Sequence

from einops import rearrange
import torch

from .canvas import Canvas, TensorLayout
from .rearrange import _working


def canvas_coordinates(
    canvas: Canvas | TensorLayout, axes: str | Sequence[str] = 'xyztw', *,
    device: torch.device | str | None = None, dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Zero-based token coordinates [L, len(axes)] in working sequence order.

    Columns follow canonical xyztw order. The canvas describes the token domain,
    with an opaque trailing payload; pixel-patch packing is not a token domain.
    Batch extents and physical storage preferences do not affect coordinates.
    No frequencies, masks, or retained tensors are part of this helper.
    """
    work = _working(canvas)
    selected = tuple(axes)
    if not selected or len(set(selected)) != len(selected) or any(a not in 'xyztw' for a in selected):
        raise ValueError('axes must name distinct xyztw coordinates')
    columns = [a for a in 'xyztw' if a in selected]
    sizes = dict(work.axes_lengths)
    shape = work.canonical_shape
    components = []
    for axis in columns:
        broadcast = [1] * 5
        broadcast['tzyxw'.index(axis)] = sizes[axis]
        components.append(torch.arange(sizes[axis], device=device, dtype=dtype)
                          .reshape(broadcast).expand(shape))
    canonical = torch.stack(components)
    lengths = work.expression_lengths | {work.payload_name: len(columns)}
    if work.batch_name:
        canonical = canonical.unsqueeze(0)
        lengths[work.batch_name] = 1
    result = rearrange(canonical, work.expression, **lengths)
    # The one runtime batch axis, if present, is a singleton. Ellipsis has no
    # dimensions here. Position payloads must remain intact trailing vectors.
    expected = ((1,) if work.batch_name else ()) + (canonical.numel() // len(columns), len(columns))
    if tuple(result.shape) != expected:
        raise ValueError('coordinates require a token-domain [..., tokens, payload] canvas')
    return result.reshape(-1, len(columns))
