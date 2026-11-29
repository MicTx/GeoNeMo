# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gated convolutional units on caller-prepared native token grids."""

import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

from ..params import Projection, ConvDense, ConvGrouped, ConvDepthwise

__all__ = ['GatedConvUnit']
_DEFAULT_GATE = object()
_DEFAULT_NORM = object()


def _positive(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _kernel(name, value, rank=None):
    if not isinstance(value, tuple) or len(value) not in (1, 2, 3):
        raise ValueError(f'{name} must be a tuple of one to three positive integers')
    if rank is not None and len(value) != rank:
        raise ValueError('both kernels must have the same spatial rank')
    for k in value:
        _positive(name, k)
    return value


def _module(name, value):
    if value is None:
        return nn.Identity()
    if not isinstance(value, nn.Module):
        raise TypeError(f'{name} must be an nn.Module instance or None')
    return value


class GatedConvUnit(nn.Module):
    """Factorized convolution mixer with linear or bilinear headwise gates.

    Layout contract: consume [N, d_model, *spatial] and return
    [N, d_out, *spatial], or d_model output channels with pad_out=True.
    Spatial rank (1, 2, or 3) comes from kernel_stage_1_shape; kernel tuples
    follow working spatial order. The caller prepares the grid with
    canvas.conv_grid and Rearrange. Non-operating coordinates belong in N.
    No canvas, raster, pooling, stride, or residual-addition policy lives here.
    Standard contiguous or channels-last storage is preserved at the output;
    other input strides produce contiguous output. Internal kernels may copy.

    in_slice selects input channels for the fused tokenwise in_proj; None
    uses all d_model channels. A slice may have a positive step and must select
    at least one channel. Unselected channels do not bypass the unit.
    The fused projection emits mixer channels first, followed by gate payload.

    The default 2D unit uses a 3x3 stage-1 kernel. d_mix and d_gate default
    to min(d_model, 64 * ceil(d_model / 128)): half-width rounded up to a
    multiple of 64, capped at d_model. Stage 1 maps d_mix -> d_mid, with
    d_mid defaulting to d_mix.
    groups=1 is dense; groups dividing both widths is grouped; groups=d_mix
    is depthwise, including an integer output-channel multiplier. Stage 2 is
    optional, depthwise at d_mid, and initialized to identity. Both stages use
    stride 1 and zero 'same' padding: even kernels put the extra pad element
    on the high side. The extension's Dirac anchor matches this convention.
    A tokenwise adapter maps d_mid -> d_gate; project_adapter
    may be False only when those widths match. Then mixer_activation is applied.

    n_heads defaults to d_gate and must divide d_gate. Linear gating projects
    n_heads scalars per token. Bilinear gating projects Q then K, each with
    n_heads * head_dim channels, and uses unscaled headwise dot products;
    head_dim is required only in bilinear mode. Contiguous channel groups of
    d_gate / n_heads share a scalar, independently of convolution groups.
    Elementwise gating (n_heads == d_gate) multiplies directly without
    introducing a head dimension.

    gate_activation defaults to a fresh SiLU; explicit None disables it.
    mixer_activation defaults to identity. norm defaults to the spatial-rank
    appropriate built-in InstanceNorm, with affine=False, eps=1e-5, and
    track_running_stats=False: per-instance spatial statistics in both train
    and eval, requiring more than one spatial element. Explicit norm=None
    disables normalization. All three accept actual nn.Module instances,
    registered as children without copying or resetting
    their state. Mixer activation and norm receive [N, d_gate, *spatial]; gate
    activation receives [N, n_heads, *spatial]. They must preserve shape.
    Use native-grid normalization such as nn.GroupNorm; a trailing-axis norm
    requires a caller-supplied adapter. Supply children on the desired device
    and dtype, or move the complete unit with .to(...).

    After gating, norm precedes the tokenwise output projection to d_out
    (default d_gate when project_out=False, otherwise d_model). By default
    project_out=False and pad_out=True: normalize the narrow result and append
    zeros rather than learn an output projection. project_out=False requires
    d_gate == d_out. pad_out appends zeros to reach d_model and requires
    d_out <= d_model; it does not scatter back into in_slice or shuffle channels.

    All owned projections/convolutions are bias-free and carry parameter-role
    metadata. Input, adapter and stage-1 weights use Kaiming uniform (a=0).
    Stage 2 starts as Dirac; output uses Xavier uniform scaled by
    out_init_scale (default 0.1, following the FFN residual convention).
    An identity output has no initialization scale. device/dtype apply to
    owned parameters; autocast follows ordinary PyTorch operations.
    """

    def __init__(self, d_model: int, *, kernel_stage_1_shape: tuple[int, ...] = (3, 3),
                 d_mix: int | None = None, d_mid: int | None = None,
                 d_gate: int | None = None, d_out: int | None = None,
                 in_slice: slice | None = None, groups: int = 1,
                 kernel_stage_2_shape: tuple[int, ...] | None = None,
                 project_adapter: bool = True, mixer_activation: nn.Module | None = None,
                 n_heads: int | None = None, gate_mode: str = 'linear',
                 head_dim: int | None = None, gate_activation=_DEFAULT_GATE,
                 norm=_DEFAULT_NORM, project_out: bool = False,
                 pad_out: bool = True, out_init_scale: float = 0.1,
                 device=None, dtype=None):
        super().__init__()
        self.d_model = _positive('d_model', d_model)
        default_width = min(d_model, 64 * ((d_model + 127) // 128))
        self.d_mix = _positive('d_mix', default_width if d_mix is None else d_mix)
        self.d_mid = _positive('d_mid', self.d_mix if d_mid is None else d_mid)
        self.d_gate = _positive('d_gate', default_width if d_gate is None else d_gate)
        default_out = d_model if project_out else self.d_gate
        self.d_out = _positive('d_out', default_out if d_out is None else d_out)
        self.n_heads = _positive('n_heads', self.d_gate if n_heads is None else n_heads)
        self.groups = _positive('groups', groups)
        self.kernel_stage_1_shape = _kernel('kernel_stage_1_shape', kernel_stage_1_shape)
        self.rank = len(kernel_stage_1_shape)
        if kernel_stage_2_shape is not None:
            _kernel('kernel_stage_2_shape', kernel_stage_2_shape, self.rank)
        self.kernel_stage_2_shape = kernel_stage_2_shape
        if self.d_mix % groups or self.d_mid % groups:
            raise ValueError('groups must divide d_mix and d_mid')
        if self.d_gate % self.n_heads:
            raise ValueError('n_heads must divide d_gate')
        if gate_mode not in ('linear', 'bilinear'):
            raise ValueError("gate_mode must be 'linear' or 'bilinear'")
        if gate_mode == 'bilinear':
            _positive('head_dim', head_dim)
        elif head_dim is not None:
            raise ValueError('head_dim is only used in bilinear mode')
        for name, flag in (('project_adapter', project_adapter), ('project_out', project_out), ('pad_out', pad_out)):
            if type(flag) is not bool:
                raise TypeError(f'{name} must be bool')
        if not project_adapter and self.d_mid != self.d_gate:
            raise ValueError('identity adapter requires d_mid == d_gate')
        if not project_out and self.d_gate != self.d_out:
            raise ValueError('identity output requires d_gate == d_out')
        if pad_out and self.d_out > d_model:
            raise ValueError('pad_out requires d_out <= d_model')
        if isinstance(out_init_scale, bool) or not isinstance(out_init_scale, Real) or not math.isfinite(out_init_scale):
            raise ValueError('out_init_scale must be finite')
        width = d_model
        if in_slice is not None:
            if not isinstance(in_slice, slice):
                raise TypeError('in_slice must be a slice or None')
            if any(v is not None and type(v) is not int for v in (in_slice.start, in_slice.stop, in_slice.step)):
                raise TypeError('slice bounds and step must be integers or None')
            if in_slice.step is not None and in_slice.step <= 0:
                raise ValueError('in_slice step must be positive')
            start, stop, step = in_slice.indices(d_model)
            width = len(range(start, stop, step))
            if width == 0:
                raise ValueError('in_slice must select at least one channel')
            in_slice = slice(start, stop, step)
        self.in_slice = in_slice
        self.gate_mode, self.head_dim = gate_mode, head_dim
        self.pad_out, self.out_init_scale = pad_out, float(out_init_scale)
        self.gate_width = self.n_heads if gate_mode == 'linear' else 2 * self.n_heads * head_dim
        self.mixer_activation = _module('mixer_activation', mixer_activation)
        self.gate_activation = nn.SiLU() if gate_activation is _DEFAULT_GATE else _module('gate_activation', gate_activation)
        factory = dict(device=device, dtype=dtype)
        if norm is _DEFAULT_NORM:
            instance_norm = (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)[self.rank - 1]
            self.norm = instance_norm(self.d_gate, affine=False, track_running_stats=False,
                                      eps=1e-5, **factory)
        else:
            self.norm = _module('norm', norm)

        def projection(a, b):
            layer = nn.Linear(a, b, bias=False, **factory)
            layer.weight = Projection(layer.weight)
            return layer

        conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[self.rank - 1]
        self.in_proj = projection(width, self.d_mix + self.gate_width)
        self.stage_1 = conv(self.d_mix, self.d_mid, kernel_stage_1_shape,
                            padding='same', groups=groups, bias=False, **factory)
        role = ConvDepthwise if groups == self.d_mix else ConvDense if groups == 1 else ConvGrouped
        self.stage_1.weight = role(self.stage_1.weight, **({'conv_groups': groups} if role is not ConvDense else {}))
        self.stage_2 = None
        if kernel_stage_2_shape is not None:
            self.stage_2 = conv(self.d_mid, self.d_mid, kernel_stage_2_shape,
                                padding='same', groups=self.d_mid, bias=False, **factory)
            self.stage_2.weight = ConvDepthwise(self.stage_2.weight, conv_groups=self.d_mid)
        self.adapter = projection(self.d_mid, self.d_gate) if project_adapter else nn.Identity()
        self.out_proj = projection(self.d_gate, self.d_out) if project_out else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        for layer in (self.in_proj, self.stage_1, self.adapter):
            if hasattr(layer, 'weight'):
                nn.init.kaiming_uniform_(layer.weight, a=0)
        if self.stage_2 is not None:
            with torch.no_grad():
                self.stage_2.weight.zero_()
                center = tuple((k - 1) // 2 for k in self.kernel_stage_2_shape)
                self.stage_2.weight[(slice(None), 0, *center)] = 1
        if isinstance(self.out_proj, nn.Linear):
            nn.init.xavier_uniform_(self.out_proj.weight)
            with torch.no_grad():
                self.out_proj.weight.mul_(self.out_init_scale)

    @staticmethod
    def _tokenwise(layer, x):
        if isinstance(layer, nn.Identity):
            return x
        return layer(x.movedim(1, -1)).movedim(-1, 1)

    def forward(self, x):
        if x.ndim != self.rank + 2 or x.shape[1] != self.d_model:
            raise ValueError('expected [N, d_model, *spatial] with the configured spatial rank')
        if any(s <= 0 for s in x.shape[2:]):
            raise ValueError('spatial dimensions must be positive')
        fmt = torch.contiguous_format
        if self.rank > 1:
            channel_fmt = torch.channels_last if self.rank == 2 else torch.channels_last_3d
            if x.is_contiguous(memory_format=channel_fmt):
                fmt = channel_fmt
        selected = x if self.in_slice is None else x[:, self.in_slice]
        fused = self._tokenwise(self.in_proj, selected)
        mixer, gate = fused.split((self.d_mix, self.gate_width), dim=1)
        mixer = self.stage_1(mixer)
        if self.stage_2 is not None:
            mixer = self.stage_2(mixer)
        mixer = self.mixer_activation(self._tokenwise(self.adapter, mixer))
        if self.gate_mode == 'bilinear':
            q, k = gate.reshape(x.shape[0], 2, self.n_heads, self.head_dim, *x.shape[2:]).unbind(1)
            gate = (q * k).sum(dim=2)
        gate = self.gate_activation(gate)
        if self.n_heads == self.d_gate:
            mixed = mixer * gate
        else:
            heads = mixer.reshape(x.shape[0], self.n_heads, self.d_gate // self.n_heads, *x.shape[2:])
            mixed = (heads * gate.unsqueeze(2)).reshape(x.shape[0], self.d_gate, *x.shape[2:])
        out = self._tokenwise(self.out_proj, self.norm(mixed))
        if self.pad_out and self.d_out < self.d_model:
            out = F.pad(out, (0, 0) * self.rank + (0, self.d_model - self.d_out))
        return out.contiguous(memory_format=fmt)
