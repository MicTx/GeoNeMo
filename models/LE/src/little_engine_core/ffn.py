# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position-wise feed-forward layers with separately declared parameters."""

from collections.abc import Callable
import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

from .params import Projection


__all__ = ['MLP', 'ReLUSquaredMLP', 'SwiGLU']


def _hidden_width(d_in: int, d_out: int, expansion: float, proj_down_init_scale: float) -> int:
    for name, value in (('d_in', d_in), ('d_out', d_out)):
        if type(value) is not int or value <= 0:
            raise ValueError(f'{name} must be a positive integer; got {value!r}')
    if (isinstance(expansion, bool) or not isinstance(expansion, Real)
            or int(expansion * d_in) <= 0):
        raise ValueError(f'expansion must give a positive hidden width; got {expansion!r}')
    if (isinstance(proj_down_init_scale, bool) or not isinstance(proj_down_init_scale, Real)
            or not math.isfinite(proj_down_init_scale)):
        raise ValueError(f'proj_down_init_scale must be finite; got {proj_down_init_scale!r}')
    return int(expansion * d_in)


def _init_down(weight: nn.Parameter, scale: float) -> None:
    nn.init.xavier_uniform_(weight)
    with torch.no_grad():
        weight.mul_(scale)


class MLP(nn.Module):
    """Two-layer MLP: ``W_down @ act(W_up @ x)``.

    Maps ``[..., d_in]`` to ``[..., d_out]`` through ``int(expansion * d_in)``
    hidden units. ``activation`` is a zero-argument factory, typically a
    module class such as ``nn.SiLU`` (the default) or ``nn.GELU``; its
    instance is registered as ``act``.

    Both weights are bias-free, stored ``(out, in)``, and declared as
    Projections. ``W_up`` uses Kaiming uniform initialization (a=0).
    ``W_down`` uses Xavier uniform scaled by ``proj_down_init_scale``: the
    default 0.1 keeps a fresh residual branch quiet, 0 makes the layer output
    zero, and 1 leaves Xavier unscaled. The caller owns input normalization
    and residual addition.

    ``device`` and ``dtype`` are optional factory arguments for the
    parameters, following ``nn.Linear``.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        expansion: float = 2,
        proj_down_init_scale: float = 0.1,
        activation: Callable[[], nn.Module] = nn.SiLU,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        d_hidden = _hidden_width(d_in, d_out, expansion, proj_down_init_scale)
        if not callable(activation):
            raise TypeError('activation must be a zero-argument module factory')

        self.d_in = d_in
        self.d_out = d_out
        self.d_hidden = d_hidden
        self.proj_down_init_scale = float(proj_down_init_scale)
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.W_up = Projection(torch.empty(d_hidden, d_in, **factory_kwargs))
        self.act = activation()
        self.W_down = Projection(torch.empty(d_out, d_hidden, **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_up, a=0)
        _init_down(self.W_down, self.proj_down_init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.act(F.linear(x, self.W_up)), self.W_down)


class _ReLUSquared(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


class ReLUSquaredMLP(MLP):
    """:class:`MLP` with the ReLU^2 activation ``relu(x) ** 2``.

    Arguments, parameters, and initialization are otherwise MLP's.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        expansion: float = 2,
        proj_down_init_scale: float = 0.1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            d_in, d_out, expansion=expansion, proj_down_init_scale=proj_down_init_scale,
            activation=_ReLUSquared, device=device, dtype=dtype,
        )


class SwiGLU(nn.Module):
    """SwiGLU FFN: ``W_down @ ((W_linear @ x) * silu(W_gate @ x))``.

    Maps ``[..., d_in]`` to ``[..., d_out]`` through ``int(expansion * d_in)``
    hidden units. All three weights are bias-free, stored ``(out, in)``, and
    declared as Projections.

    Gate and linear paths use matching Kaiming uniform initialization (a=0).
    Under Muon's orthogonalized updates the init variance ratio between the
    two paths is irrelevant (empirically, sweeping sigma_linear / sigma_gate
    from 0.1 to 1.0 produced < 0.03 dB variation on ghost-removal and
    autoencoder tasks), so matching Kaiming on both is the simplest choice
    that works. ``W_down`` uses Xavier uniform scaled by
    ``proj_down_init_scale``, as in :class:`MLP`.

    At parameter parity with a two-matrix MLP (hidden width reduced to
    ``2/3 * expansion * d_in`` to compensate for the third matrix), SwiGLU
    outperforms MLP (SiLU) at expansion >= 2 on nonlinear tasks by
    0.2-0.5 dB, with the gap widening at higher expansion. Below expansion 2,
    the hidden-width reduction costs more than gating gains and two-matrix
    FFNs win. This class does not apply that reduction: ``expansion`` sets
    the hidden width directly.

    ``device`` and ``dtype`` are optional factory arguments for the
    parameters, following ``nn.Linear``.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        expansion: float = 2,
        proj_down_init_scale: float = 0.1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        d_hidden = _hidden_width(d_in, d_out, expansion, proj_down_init_scale)

        self.d_in = d_in
        self.d_out = d_out
        self.d_hidden = d_hidden
        self.proj_down_init_scale = float(proj_down_init_scale)
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.W_gate = Projection(torch.empty(d_hidden, d_in, **factory_kwargs))
        self.W_linear = Projection(torch.empty(d_hidden, d_in, **factory_kwargs))
        self.W_down = Projection(torch.empty(d_out, d_hidden, **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_gate, a=0)
        nn.init.kaiming_uniform_(self.W_linear, a=0)
        _init_down(self.W_down, self.proj_down_init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(
            F.linear(x, self.W_linear) * F.silu(F.linear(x, self.W_gate)),
            self.W_down,
        )
