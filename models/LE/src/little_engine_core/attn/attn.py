# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometry-independent attention with separately declared projection parameters."""

from collections.abc import Callable
from dataclasses import dataclass, fields
from math import gcd, isqrt, lcm
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from ..params import AttnK, AttnO, AttnQ, AttnV, Projection


_ALIGNMENT = 64
_MAX_DERIVED_HEAD_DIM = 256


def _check_dim(name: str, value: object) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer; got {value!r}')


def _nearest_head_count(width: int, head_dim: int, multiple: int) -> int:
    """Nearest positive multiple of heads to a target width, rounding ties up."""
    quantum = head_dim * multiple
    return max(1, (2 * width + quantum) // (2 * quantum)) * multiple


def _infer_kv_heads(
    n_q_heads: int, width: int, head_dim: int, alignment: int,
) -> int:
    """Choose a width-nearest divisor, preferring aligned projected widths."""
    divisors = set()
    for divisor in range(1, isqrt(n_q_heads) + 1):
        if n_q_heads % divisor == 0:
            divisors.update((divisor, n_q_heads // divisor))
    aligned = [count for count in divisors if count % alignment == 0]
    # Explicit query counts can make alignment impossible; preserve the count
    # and valid GQA rather than silently changing an explicit configuration.
    return min(aligned or divisors, key=lambda count: (abs(count * head_dim - width), -count))


@dataclass(frozen=True, slots=True)
class AttentionDims:
    """Resolved Attention head counts and widths.

    :func:`resolve_attention_dims` applies defaults. Direct construction takes a
    complete configuration and validates it without adjusting any value.
    ``d_q``, ``d_k``, and ``d_v`` are flattened projection widths; ``d_o`` is
    the merged head output width.
    """

    d_model: int
    d_context: int
    n_q_heads: int
    n_kv_heads: int
    d_head_qk: int
    d_head_v: int

    def __post_init__(self) -> None:
        for field in fields(self):
            _check_dim(field.name, getattr(self, field.name))
        if self.n_q_heads % self.n_kv_heads:
            raise ValueError(f'n_q_heads={self.n_q_heads} must be divisible by '
                             f'n_kv_heads={self.n_kv_heads}; each KV head serves '
                             'a whole group of query heads')

    @property
    def d_q(self) -> int:
        return self.n_q_heads * self.d_head_qk

    @property
    def d_k(self) -> int:
        return self.n_kv_heads * self.d_head_qk

    @property
    def d_v(self) -> int:
        return self.n_kv_heads * self.d_head_v

    @property
    def d_o(self) -> int:
        return self.n_q_heads * self.d_head_v


def resolve_attention_dims(
    d_model: int, *, d_context: int | None = None,
    n_q_heads: int | None = None, n_kv_heads: int | None = None,
    d_head_qk: int | None = None, d_head_v: int | None = None,
) -> AttentionDims:
    """Resolve omitted Attention head counts and widths.

    Attention applies exactly these rules; call this to preview a configuration
    without constructing a layer. ``d_context`` defaults to ``d_model``. Q and K
    share ``d_head_qk``, so the query side chooses head widths and the context
    side chooses only the KV head count. In order:

    1. With ``n_q_heads`` but no ``d_head_qk``, the head width is
       ``d_model / n_q_heads``. It must be exact, a multiple of 64, and at
       most 256; otherwise this raises rather than create a hardware-unfriendly
       head. Specify ``d_head_qk`` for over- or under-complete attention or
       other head widths, at the caller's risk.
    2. Otherwise ``d_head_qk`` defaults to 64, and an omitted ``n_q_heads``
       gives the query width nearest ``d_model``, rounding ties upward. This
       may adjust the attention width, but keeps heads hardware friendly.
    3. ``d_head_v`` defaults to ``d_head_qk``.
    4. An omitted ``n_kv_heads`` is the divisor of ``n_q_heads`` whose K width
       is nearest ``d_context``, rounding ties upward. A wider context never
       adds KV heads beyond ``n_q_heads``.

    Inferred counts prefer QK and V projected widths that are multiples of 64;
    this matters only for explicit head widths that are not. With only
    ``n_kv_heads`` explicit, the inferred query count is a multiple of it.
    Explicit values are never adjusted. Alignment concerns flattened projection
    widths only; backend constraints still apply.

    Self-attention (``d_context == d_model``) resolves to ``n_kv_heads ==
    n_q_heads`` unless ``n_q_heads`` and ``d_head_qk`` are both explicit with
    a query width other than ``d_model``. KV width then still tracks the
    context, giving GQA; pass ``n_kv_heads`` for over-complete multi-head
    attention. For cross-attention, ``d_model=384, d_context=192`` resolves
    to 6 query and 3 KV heads of 64; ``d_context=256`` also gives 3 KV heads,
    the nearest divisor of 6.

    Raises:
        ValueError: An argument is not a positive integer, a derived head width
            violates rule 1, or ``n_kv_heads`` does not divide ``n_q_heads``.
    """
    _check_dim('d_model', d_model)
    for name, value in (('d_context', d_context), ('n_q_heads', n_q_heads),
                        ('n_kv_heads', n_kv_heads), ('d_head_qk', d_head_qk),
                        ('d_head_v', d_head_v)):
        if value is not None:
            _check_dim(name, value)
    d_context = d_model if d_context is None else d_context
    if d_head_qk is None and n_q_heads is not None:
        d_head_qk, remainder = divmod(d_model, n_q_heads)
        derived = f'head width d_model / n_q_heads = {d_model} / {n_q_heads}'
        if remainder:
            raise ValueError(f'{derived} is not a whole number; specify the head width '
                             'explicitly for over- or under-complete attention')
        if d_head_qk % _ALIGNMENT:
            raise ValueError(f'{derived} = {d_head_qk} is not a multiple of {_ALIGNMENT}; '
                             'specify the head width explicitly to allow it')
        if d_head_qk > _MAX_DERIVED_HEAD_DIM:
            raise ValueError(f'{derived} = {d_head_qk} exceeds {_MAX_DERIVED_HEAD_DIM}; '
                             'specify the head width explicitly to allow it')
    d_head_qk = _ALIGNMENT if d_head_qk is None else d_head_qk
    d_head_v = d_head_qk if d_head_v is None else d_head_v
    alignment = lcm(_ALIGNMENT // gcd(_ALIGNMENT, d_head_qk), _ALIGNMENT // gcd(_ALIGNMENT, d_head_v))
    if n_q_heads is None:
        multiple = alignment if n_kv_heads is None else lcm(alignment, n_kv_heads)
        n_q_heads = _nearest_head_count(d_model, d_head_qk, multiple)
    if n_kv_heads is None:
        n_kv_heads = _infer_kv_heads(n_q_heads, d_context, d_head_qk, alignment)
    return AttentionDims(d_model, d_context, n_q_heads, n_kv_heads, d_head_qk, d_head_v)


class Attention(nn.Module):
    """Attention with independently optional Q, K, V, and output projections.

    By default, inputs have shapes ``[..., Lq, d_model]`` and ``[..., Lkv, d_context]``;
    output has shape ``[..., Lq, d_model]``. Here ``d_model`` is this layer's
    query/output width, not a model-wide constraint. ``d_context`` defaults
    to ``d_model``. Pass the same tensor twice for self-attention. Token
    ordering and compatible batch dimensions are the caller's responsibility;
    this layer has no geometry or mask policy.

    With traditional dense SDPA, attention is agnostic to the spatial raster
    used to order tokens, provided positions and any masks follow that order.
    The tensor dimension contracts below still apply. With Sliding Tile
    Attention (STA), tokens must use the tile raster expected by the block
    mask. See :mod:`little_engine_core.attn.block_masks` for tile traversal
    and mask interpretation. The caller prepares these layouts, using the
    canvas subpackage's layout helpers and ``Rearrange`` as needed; this layer
    does not rerasterize inputs. Output tokens follow query token order.

    ``project_q``, ``project_k``, ``project_v``, and ``project_o`` default to
    True. Disabling one removes its parameter and skips only its linear map.
    Inputs always remain token-major with flattened head channels. When Q is
    disabled, query width must be ``d_q = n_q_heads * d_head_qk``. Disabled K
    and V require widths ``d_k = n_kv_heads * d_head_qk`` and
    ``d_v = n_kv_heads * d_head_v``, respectively. Enabled K/V projections
    accept ``d_context`` channels. Head reshaping, Q/K normalization, RoPE,
    and gating still apply. Supply unnormalized, unrotated Q/K unless the
    corresponding normalization and RoPE features are disabled.

    ``forward(query_sequence, context_sequence, value_sequence=None, attention_op=...)`` uses
    context for K and, by default, V. Supply the third tensor for independent
    K/V inputs, including externally projected tensors. K and V must have the
    same token count and ordering. With all projections disabled, call
    ``layer(q_flat, k_flat, v_flat, attention_op=...)``.

    With O disabled, output heads are still merged: output width is
    ``d_o = n_q_heads * d_head_v``, which need not equal ``d_model``. There is
    no zero-initialized output projection in this mode.

    ``n_q_heads`` and ``n_kv_heads`` expose grouped-query attention (GQA).
    Equal counts give ordinary multi-head attention. Fewer KV heads share
    each K/V head among ``n_q_heads // n_kv_heads`` consecutive query
    heads; one KV head gives multi-query attention. The query head count must
    be divisible by the KV head count.

    Omitted head counts and widths follow :func:`resolve_attention_dims`,
    which documents the rules and previews a configuration without
    constructing a layer. ``d_model`` and ``d_context`` determine omitted
    values even when their projections are disabled.

    Required forward argument ``attention_op`` receives Q/K/V in
    ``[..., heads, sequence, head_dim]`` layout,
    with ``n_q_heads`` query heads and ``n_kv_heads`` key/value heads. Query
    head ``i`` attends with key/value head ``i // (n_q_heads // n_kv_heads)``,
    matching PyTorch SDPA and FlexAttention with ``enable_gqa=True``; grouped
    positional frequencies rely on this. It returns ``[..., n_q_heads, Lq, d_head_v]``.
    Forward keyword arguments pass through unchanged. Custom callables own their
    scaling, masking, dropout, and GQA behavior. A non-None ``block_mask`` is
    passed as a keyword; otherwise that keyword is omitted. Incompatible
    backends raise naturally. Register stateful callables on the owning model.

    Q/K are optionally RMS-normalized per head before the attention call:
    RMS approximately one, or L2 norm approximately ``sqrt(d_head_qk)``.
    Attention score scaling remains the callable's responsibility.
    Forward's optional ``rope(tensor)`` then transforms Q and K separately.
    Alternatively supply ``rope_q`` and/or ``rope_k`` for independent transforms;
    an omitted side is unchanged. Mixing ``rope`` with either separate argument
    raises ValueError. All positional and backend resources are extrinsic:
    the caller registers their modules, and this layer retains no references.
    Output gating is query-dependent and applied before merging heads and
    optionally projecting back to ``d_model``. ``gate='head'`` broadcasts one gate per
    query head over its value channels; ``gate='channel'`` gates each channel.
    The nonlinearities are ``2*sigmoid(z)``, ``1+z``, and ``1+silu(z)``.
    Gate weights start at zero, so every enabled gate initially equals one.
    With ``gate=None`` there are no gate parameters or gate tensor operations.
    Gates are computed from the supplied query before normalization or RoPE;
    their input width is ``d_model`` with Q projection, otherwise ``d_q``.

    All projections are bias-free and separate for optimizer treatment.
    Q/K use Kaiming uniform initialization (a=1), V uses Xavier uniform,
    and O starts at zero for use in a residual branch. The caller owns input
    normalization and residual addition.

    ``device`` and ``dtype`` are optional factory arguments for this layer's
    projection parameters, following ``nn.Linear``. When omitted, PyTorch's
    tensor factory defaults apply. Normal ``module.to(...)`` conversion is
    supported; neither argument is retained as a separate module attribute.
    Forward-supplied modules must be registered separately on their owner.

    Projection, Q/K normalization, attention execution, gating, and output
    projection are separate methods for subclasses to compose or override.
    Inference baking is intentionally deferred.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_context: int | None = None,
        n_q_heads: int | None = None,
        n_kv_heads: int | None = None,
        d_head_qk: int | None = None,
        d_head_v: int | None = None,
        project_q: bool = True,
        project_k: bool = True,
        project_v: bool = True,
        project_o: bool = True,
        use_qk_norm: bool = True,
        gate: Literal['head', 'channel'] | None = None,
        gate_nonlinearity: Literal['sigmoid', 'linear', 'silu'] = 'sigmoid',
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        dims = resolve_attention_dims(
            d_model, d_context=d_context, n_q_heads=n_q_heads, n_kv_heads=n_kv_heads,
            d_head_qk=d_head_qk, d_head_v=d_head_v,
        )
        for name, value in (
            ('project_q', project_q), ('project_k', project_k),
            ('project_v', project_v), ('project_o', project_o),
        ):
            if type(value) is not bool:
                raise TypeError(f'{name} must be a bool; got {value!r}')
        if gate not in (None, 'head', 'channel'):
            raise ValueError(f'gate must be None, "head", or "channel"; got {gate!r}')
        if gate_nonlinearity not in ('sigmoid', 'linear', 'silu'):
            raise ValueError(f'Unknown gate_nonlinearity: {gate_nonlinearity!r}')

        self.d_model = dims.d_model
        self.d_context = dims.d_context
        self.n_q_heads = dims.n_q_heads
        self.n_kv_heads = dims.n_kv_heads
        self.d_head_qk = dims.d_head_qk
        self.d_head_v = dims.d_head_v
        self.use_qk_norm = use_qk_norm
        self.gate = gate
        self.gate_nonlinearity = gate_nonlinearity

        self.d_q = dims.d_q
        self.d_k = dims.d_k
        self.d_v = dims.d_v
        self.d_o = dims.d_o
        factory_kwargs = {'device': device, 'dtype': dtype}
        for name, enabled, role, shape in (
            ('W_q', project_q, AttnQ, (self.d_q, self.d_model)),
            ('W_k', project_k, AttnK, (self.d_k, self.d_context)),
            ('W_v', project_v, AttnV, (self.d_v, self.d_context)),
            ('W_o', project_o, AttnO, (self.d_model, self.d_o)),
        ):
            self.register_parameter(name, role(torch.empty(shape, **factory_kwargs)) if enabled else None)
        if gate is None:
            self.register_parameter('W_gate', None)
        else:
            gate_width = self.n_q_heads if gate == 'head' else self.d_o
            query_width = self.d_model if project_q else self.d_q
            self.W_gate = Projection(torch.empty(gate_width, query_width, **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.W_q is not None:
            nn.init.kaiming_uniform_(self.W_q, a=1)
        if self.W_k is not None:
            nn.init.kaiming_uniform_(self.W_k, a=1)
        if self.W_v is not None:
            nn.init.xavier_uniform_(self.W_v)
        if self.W_o is not None:
            nn.init.zeros_(self.W_o)
        if self.W_gate is not None:
            nn.init.zeros_(self.W_gate)

    def _project_qkv(
        self, query_sequence: torch.Tensor, context_sequence: torch.Tensor,
        value_sequence: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value_sequence = context_sequence if value_sequence is None else value_sequence
        for name, sequence, width in (
            ('query_sequence', query_sequence, self.d_model if self.W_q is not None else self.d_q),
            ('context_sequence', context_sequence, self.d_context if self.W_k is not None else self.d_k),
            ('value_sequence', value_sequence, self.d_context if self.W_v is not None else self.d_v),
        ):
            if sequence.ndim < 2 or sequence.shape[-1] != width:
                raise ValueError(f'{name} must have shape [..., tokens, {width}]')
        if context_sequence.shape[-2] != value_sequence.shape[-2]:
            raise ValueError('context_sequence and value_sequence must have the same token count')
        q = query_sequence if self.W_q is None else F.linear(query_sequence, self.W_q)
        k = context_sequence if self.W_k is None else F.linear(context_sequence, self.W_k)
        v = value_sequence if self.W_v is None else F.linear(value_sequence, self.W_v)
        return (
            q.unflatten(-1, (self.n_q_heads, self.d_head_qk)).transpose(-3, -2),
            k.unflatten(-1, (self.n_kv_heads, self.d_head_qk)).transpose(-3, -2),
            v.unflatten(-1, (self.n_kv_heads, self.d_head_v)).transpose(-3, -2),
        )

    def _qk_norm(
        self, q: torch.Tensor, k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_qk_norm:
            return F.rms_norm(q, (self.d_head_qk,)), F.rms_norm(k, (self.d_head_qk,))
        return q, k

    def _attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        attention_op: Callable[..., torch.Tensor], block_mask: object = None,
        **attn_kwargs,
    ) -> torch.Tensor:
        """Run the supplied callable, returning unmerged, ungated head outputs."""
        if block_mask is not None:
            return attention_op(q, k, v, block_mask=block_mask, **attn_kwargs)
        return attention_op(q, k, v, **attn_kwargs)

    def _apply_rope(
        self, q: torch.Tensor, k: torch.Tensor,
        rope_q: Callable | None, rope_k: Callable | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (q if rope_q is None else rope_q(q),
                k if rope_k is None else rope_k(k))

    def _apply_gate(
        self, query_sequence: torch.Tensor, attended: torch.Tensor,
    ) -> torch.Tensor:
        if self.W_gate is None:
            return attended
        width = 1 if self.gate == 'head' else self.d_head_v
        z = F.linear(query_sequence, self.W_gate)
        z = z.unflatten(-1, (self.n_q_heads, width)).transpose(-3, -2)
        if self.gate_nonlinearity == 'sigmoid':
            gate = 2 * torch.sigmoid(z)
        elif self.gate_nonlinearity == 'linear':
            gate = 1 + z
        else:
            gate = 1 + F.silu(z)
        return attended * gate

    def _project_output(self, attended: torch.Tensor) -> torch.Tensor:
        merged = attended.transpose(-3, -2).flatten(-2)
        return merged if self.W_o is None else F.linear(merged, self.W_o)

    def forward(
        self, query_sequence: torch.Tensor, context_sequence: torch.Tensor,
        value_sequence: torch.Tensor | None = None,
        *, attention_op: Callable[..., torch.Tensor],
        rope: Callable | None = None,
        rope_q: Callable | None = None, rope_k: Callable | None = None,
        block_mask: object = None,
        **attn_kwargs,
    ) -> torch.Tensor:
        if rope is not None:
            if rope_q is not None or rope_k is not None:
                raise ValueError('rope cannot be combined with rope_q or rope_k')
            rope_q = rope_k = rope
        if value_sequence is None:
            q, k, v = self._project_qkv(query_sequence, context_sequence)
        else:
            q, k, v = self._project_qkv(query_sequence, context_sequence, value_sequence)
        q, k = self._qk_norm(q, k)
        q, k = self._apply_rope(q, k, rope_q, rope_k)
        attended = self._attend(q, k, v, attention_op, block_mask, **attn_kwargs)
        attended = self._apply_gate(query_sequence, attended)
        return self._project_output(attended)
