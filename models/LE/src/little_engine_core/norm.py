# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feature RMS normalization and experimental local mean subtraction.

UnitRMSNorm acts on the final feature axis. LocalMeanCenter consumes native
[N, C, *spatial] grids, as produced by canvas.conv_grid. Layout transitions
belong to the caller; centering preserves standard channels-last storage.
"""

import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ['UnitRMSNorm', 'LocalMeanCenter']


def _check_eps(eps: float) -> float:
    if (isinstance(eps, bool) or not isinstance(eps, Real)
            or not math.isfinite(eps) or eps <= 0):
        raise ValueError(f'eps must be positive and finite; got {eps!r}')
    return float(eps)


class UnitRMSNorm(nn.Module):
    """RMSNorm without a weight: rescale the last axis to unit root mean square.

    Computes ``x / sqrt(mean(x ** 2, dim=-1) + eps)`` with ``F.rms_norm`` for
    any ``[..., d]`` input, preserving shape and dtype. ``eps=None`` uses
    ``torch.finfo(x.dtype).eps``, as ``nn.RMSNorm`` does. Without parameters
    the width is never declared; ``eps`` is keyword-only so that
    ``UnitRMSNorm(d_model)`` fails instead of setting it.
    """

    def __init__(self, *, eps: float | None = None) -> None:
        super().__init__()
        self.eps = None if eps is None else _check_eps(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), eps=self.eps)

    def extra_repr(self) -> str:
        return f'eps={self.eps}'


class LocalMeanCenter(nn.Module):
    """Subtract per-channel local means from a native 2D or 3D grid.

    ``kernel_size`` is a tuple in working spatial order (H,W or D,H,W).
    ``stride`` is an integer or a matching tuple, with 1 <= stride <= kernel.
    Output shape is unchanged: each coarse mean is repeated over its stride
    cell, then cropped to the input extent. Cell j starts at j*stride; its
    statistics window starts at j*stride - floor((kernel-stride)/2).
    Thus odd kernels with stride 1 give centered sliding means, while stride
    equal to kernel gives origin-aligned disjoint partitions. Even differences
    kernel-stride are symmetric; odd differences leave one extra cell on the
    high side. Incomplete boundary windows exclude padding from their divisor.

    ``backend`` selects equivalent 'avgpool' or fixed depthwise 'conv' filters.
    Channels and geometry are inferred on each call; no parameters, retained
    tensors, or running statistics exist. FP16/BF16 statistics and subtraction
    use FP32, FP64 inputs retain FP64; output has input dtype. Autocast is
    disabled inside this operation. Experimental 'conv_bf16' instead uses BF16
    convolution inputs, weights, and outputs, then FP32 boundary correction and
    subtraction (FP64 for FP64 inputs). Its normalized weights and convolution
    outputs are rounded, so centering is approximate even for constant inputs.
    Backend-specific TF32 settings still apply to 'conv'.
    Standard contiguous/channels-last input memory formats are preserved.

    This is centering only: no variance, RMS scaling, or learned affine.
    """

    def __init__(self, kernel_size: tuple[int, ...], *,
                 stride: int | tuple[int, ...] = 1, backend: str = 'avgpool'):
        super().__init__()
        if not isinstance(kernel_size, tuple) or len(kernel_size) not in (2, 3):
            raise ValueError('kernel_size must be a tuple of two or three positive integers')
        if any(type(k) is not int or k <= 0 for k in kernel_size):
            raise ValueError('kernel_size must contain positive integers')
        stride = (stride,) * len(kernel_size) if type(stride) is int else stride
        if (not isinstance(stride, tuple) or len(stride) != len(kernel_size)
                or any(type(s) is not int or not 1 <= s <= k
                       for s, k in zip(stride, kernel_size))):
            raise ValueError('stride must have one integer in [1, kernel_size] per axis')
        if backend not in ('avgpool', 'conv', 'conv_bf16'):
            raise ValueError("backend must be 'avgpool', 'conv', or 'conv_bf16'")
        self.kernel_size, self.stride, self.backend = kernel_size, stride, backend

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rank = len(self.kernel_size)
        if x.ndim != rank + 2 or any(n <= 0 for n in x.shape[1:]):
            raise ValueError('expected [N, C, *spatial] with positive channels and spatial extents')
        if not x.is_floating_point():
            raise TypeError('input must have a real floating dtype')
        channel_format = torch.channels_last if rank == 2 else torch.channels_last_3d
        memory_format = channel_format if x.is_contiguous(memory_format=channel_format) else torch.contiguous_format
        if x.shape[0] == 0:
            return x.clone(memory_format=memory_format)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            value = x.to(dtype)
            padding = []
            counts = []
            for axis, (n, k, s) in enumerate(zip(x.shape[2:], self.kernel_size, self.stride)):
                cells = (n + s - 1) // s
                left = (k - s) // 2
                right = max(0, (cells - 1) * s + k - n - left)
                padding.extend((left, right))
                starts = torch.arange(cells, device=x.device) * s - left
                valid = ((starts + k).clamp(max=n) - starts.clamp(min=0)).to(dtype)
                shape = [1] * rank
                shape[axis] = cells
                counts.append(valid.reshape(shape))
            pad = tuple(v for i in reversed(range(rank)) for v in padding[2*i:2*i+2])
            filter_dtype = torch.bfloat16 if self.backend == 'conv_bf16' else dtype
            filter_input = x.to(filter_dtype) if self.backend == 'conv_bf16' else value
            padded = F.pad(filter_input, pad)
            volume = math.prod(self.kernel_size)
            if self.backend == 'avgpool':
                pool = F.avg_pool2d if rank == 2 else F.avg_pool3d
                means = pool(padded, self.kernel_size, self.stride)
            else:
                conv = F.conv2d if rank == 2 else F.conv3d
                weight = torch.full((x.shape[1], 1, *self.kernel_size), 1 / volume,
                                    device=x.device, dtype=filter_dtype)
                means = conv(padded, weight, stride=self.stride, groups=x.shape[1]).to(dtype)
            count = counts[0]
            for factor in counts[1:]:
                count = count * factor
            means = means * (volume / count)
            for axis, s in enumerate(self.stride):
                if s != 1:
                    means = means.repeat_interleave(s, dim=axis + 2)
            means = means[(slice(None), slice(None), *(slice(0, n) for n in x.shape[2:]))]
            return (value - means).to(x.dtype).contiguous(memory_format=memory_format)

    def extra_repr(self) -> str:
        return f'kernel_size={self.kernel_size}, stride={self.stride}, backend={self.backend!r}'
