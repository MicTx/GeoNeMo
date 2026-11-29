# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference einops execution and payload-independent geometry permutations."""

from math import prod

from einops import rearrange
import torch
from torch import nn

from .canvas import Canvas, TensorLayout, _expression, _names, _validate_pair


def _working(value):
    if isinstance(value, TensorLayout):
        return value.working
    if not isinstance(value, Canvas):
        raise TypeError('expected a Canvas or TensorLayout')
    return value


def _lengths(canvas, batch_size, width):
    return (canvas.expression_lengths | {canvas.payload_name: width}
            | ({canvas.batch_name: batch_size} if canvas.batch_name else {}))


def _einops(tensor, src, dst, batch_size, width):
    canonical = rearrange(tensor, f'{src.rhs} -> {src.lhs}', **_lengths(src, batch_size, width))
    return rearrange(canonical, dst.expression, **_lengths(dst, batch_size, width))


def build_permutation(src: Canvas | TensorLayout, dst: Canvas | TensorLayout, *,
                      device: torch.device | str | None = None) -> torch.Tensor:
    """Source geometry indices in destination order, excluding batch and payload.

    Execute the reference path on IDs with unit runtime extents. The same
    indices apply to every payload width, including when packing patches.
    """
    src, dst = _working(src), _working(dst)
    _validate_pair(src, dst)
    ids = torch.arange(prod(src.canonical_shape), device=device, dtype=torch.int64)
    return _einops(ids.reshape(src.tensor_shape()), src, dst, 1, 1).reshape(-1)


def _stream(canvas):
    groups = [('...',)] if canvas.has_ellipsis else []
    if canvas.batch_name:
        groups.append((canvas.batch_name,))
    groups.append(tuple(a for a in _names(canvas._rhs_groups)
                        if a not in (canvas.batch_name, canvas.payload_name)))
    groups.append((canvas.payload_name,))
    return _expression(groups)


def _is_stream(canvas):
    """A sequence of whole payload rows, allowing fixed singleton factors."""
    groups = tuple(tuple(a for a in group if canvas.expression_lengths.get(a) != 1)
                   for group in canvas._rhs_groups)
    prefix = ((('...',),) if canvas.has_ellipsis else ())
    if canvas.batch_name:
        prefix += ((canvas.batch_name,),)
    return (len(groups) == len(prefix) + 2 and groups[:len(prefix)] == prefix
            and groups[-1] == (canvas.payload_name,)
            and all(a not in (canvas.payload_name, canvas.batch_name) for a in groups[-2]))


class Rearrange(nn.Module):
    """Convert fixed coordinate geometry with runtime batch and payload extents.

    Einops mode executes src.RHS -> src.LHS -> dst.RHS. Permutation mode gathers
    geometry rows while preserving each row's payload; indices follow device
    moves and are excluded from checkpoints. Destination storage is enforced.
    Noncontiguous inputs and autograd are supported. Leading batch sizes may
    vary (including zero), and payload width is inferred on every call.
    """

    def __init__(self, src: Canvas | TensorLayout, dst: Canvas | TensorLayout, *,
                 mode: str = 'permutation', device: torch.device | str | None = None):
        super().__init__()
        if mode not in ('permutation', 'einops'):
            raise ValueError("mode must be 'permutation' or 'einops'")
        self.src, self.dst = _working(src), _working(dst)
        _validate_pair(self.src, self.dst)
        self._destination_layout = dst if isinstance(dst, TensorLayout) and dst.storage is not None else None
        self.mode = mode
        sizes = self.src.expression_lengths
        dynamic = {self.src.batch_name, self.src.payload_name}
        self._input_plan = tuple(
            (prod(sizes[a] for a in group if a not in dynamic),
             self.src.batch_name in group, self.src.payload_name in group)
            for group in self.src._rhs_groups if group != ('...',)
        )
        self._to_stream = f'{self.src.rhs} -> {_stream(self.src)}'
        self._from_stream = f'{_stream(self.dst)} -> {self.dst.rhs}'
        self._src_is_stream = _is_stream(self.src)
        self._dst_is_stream = _is_stream(self.dst)
        self.register_buffer('indices', build_permutation(self.src, self.dst, device=device)
                             if mode == 'permutation' else None, persistent=False)

    def _runtime_sizes(self, tensor):
        rank = len(self._input_plan)
        if tensor.ndim < rank or (not self.src.has_ellipsis and tensor.ndim != rank):
            raise ValueError('input rank does not match source RHS')
        dimensions = tensor.shape[tensor.ndim - rank:]
        batch_size = width = 1
        for extent, (fixed, batch, payload) in zip(dimensions, self._input_plan, strict=True):
            if batch or payload:
                if extent % fixed:
                    raise ValueError('input dimension does not match source fixed factors')
                if batch:
                    batch_size = extent // fixed
                else:
                    width = extent // fixed
                    if width <= 0:
                        raise ValueError('payload extent must be positive')
            elif extent != fixed:
                raise ValueError('input shape does not match source fixed geometry')
        return batch_size, width

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, width = self._runtime_sizes(tensor)
        if self.mode == 'einops':
            result = _einops(tensor, self.src, self.dst, batch_size, width)
        else:
            stream = (tensor if self._src_is_stream else
                      rearrange(tensor, self._to_stream, **_lengths(self.src, batch_size, width)))
            result = stream.index_select(-2, self.indices)
            if not self._dst_is_stream:
                result = rearrange(result, self._from_stream, **_lengths(self.dst, batch_size, width))
        if self._destination_layout is None:
            return result
        layout = self._destination_layout
        if self.dst == layout.storage:
            return result.contiguous()
        packed = _einops(result, self.dst, layout.storage, batch_size, width).contiguous()
        leading = tuple(tensor.shape[:tensor.ndim - len(self._input_plan)])
        runtime = {self.dst.payload_name: width}
        shape = self.dst.tensor_shape(batch_size=batch_size, batch_shape=leading, **runtime)
        strides = layout.working_strides(batch_size=batch_size, batch_shape=leading, **runtime)
        return packed.as_strided(shape, strides)

    def extra_repr(self):
        return f'{self.src.rhs!r} -> {self.dst.rhs!r}, mode={self.mode!r}'
