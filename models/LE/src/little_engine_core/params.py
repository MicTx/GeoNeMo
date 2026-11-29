# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LittleEngine's inline, role-centric per-parameter metadata API.

Declare a parameter's role (and optionally hyperparameter hints) where the
parameter is created:

    `self.head.weight = Logit(self.head.weight, lr_scale=0.5)`
    `self.qkv = Projection(torch.empty(3 * d, d))`

Role calls wrap plain tensors in ``nn.Parameter`` and store an immutable
:class:`InlineMetadata` on the parameter itself.

:func:`collect_metadata` walks a module and returns two address-keyed
dataframes: ``inline`` (exactly what the user declared, null where nothing was
declared) and ``derived`` (structural facts plus inferences). Every parameter
gets a row in both, including parameters created by upstream modules that were
never annotated. Downstream consumers read declared values first and fall back
to derived ones; :func:`resolve` implements that precedence for one field.

The tables are ephemeral inputs: collecting is idempotent, so editing the
returned frames before handing them to an optimizer loses no information.

:func:`param_groups` turns the metadata into role-aware parameter groups for
any PyTorch optimizer:

    `torch.optim.AdamW(param_groups(model, lr=3e-4, weight_decay=0.1))`
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields
from math import prod
from typing import Any, ClassVar, Literal, NamedTuple

import pandas as pd
import torch
import torch.nn as nn


class _RoutingMarker(torch.optim.Optimizer):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError(
            f'{type(self).__name__} is a routing marker resolved by a '
            'high-level optimizer policy; it cannot be instantiated.'
        )


class UseMuon(_RoutingMarker):
    """Resolve to the high-level policy's configured Muon flavor."""


class UseAdam(_RoutingMarker):
    """Resolve to the high-level policy's configured Adam flavor."""


type RoutingDirective = type[UseMuon] | type[UseAdam]


class FanAxes(NamedTuple):
    """Tensor axes flattened into a matrix's output and input dimensions.

    Axes in neither tuple are stack (batch) axes.
    """

    fan_out: tuple[int, ...]
    fan_in: tuple[int, ...]


type Axes = int | tuple[int, ...]

_ROLE_SPECIFIC_FIELDS = frozenset({'conv_groups', 'group_axis'})


@dataclass(frozen=True, slots=True)
class InlineMetadata:
    """User-declared metadata attached to one parameter.

    Holds only declarations; every field is ``None`` unless the user set it.
    ``role`` is ``None`` when the role is left to inference (see :data:`Auto`).
    Axes are stored normalized to non-negative indices.
    """

    role: TensorRole | None = None
    # a routing directive interpreted by a router's policy; never a concrete
    # optimizer, so model code stays independent of the optimizer used
    optimizer: RoutingDirective | None = None
    lr: float | None = None  # always use this lr if set
    # hint to downstream logic to push the lr up or down relative to the rest
    # of the model
    lr_scale: float | None = None
    wd: float | None = None
    wd_scale: float | None = None
    fan_out_axes: tuple[int, ...] | None = None
    fan_in_axes: tuple[int, ...] | None = None
    conv_groups: int | None = None
    group_axis: int | None = None
    comment: str | tuple[str, ...] | None = None
    weight_telemetry: tuple[Callable[..., object], ...] | None = None
    activation_telemetry: tuple[Callable[..., object], ...] | None = None
    gradient_telemetry: tuple[Callable[..., object], ...] | None = None


_METADATA_ATTR = '_le_param_metadata'


def set_metadata(param: nn.Parameter, metadata: InlineMetadata) -> None:
    """Store an immutable metadata declaration on ``param``."""
    setattr(param, _METADATA_ATTR, metadata)


def get_metadata(param: nn.Parameter) -> InlineMetadata | None:
    """Return the declaration attached to ``param``, if one exists."""
    return getattr(param, _METADATA_ATTR, None)


def _normalize_axes(
    axes: Axes | None,
    ndim: int,
    field: str,
) -> tuple[int, ...] | None:
    if axes is None:
        return None
    if isinstance(axes, int):
        axes = (axes,)
    normalized = []
    for axis in axes:
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise TypeError(f'{field} entries must be ints; got {axis!r}.')
        if not -ndim <= axis < ndim:
            raise ValueError(
                f'{field} axis {axis} is out of range for ndim={ndim}.'
            )
        normalized.append(axis % ndim)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError(
            f'{field} must be non-empty without repeated axes; got {axes!r}.'
        )
    return tuple(normalized)


def _check_fan_axes(
    fan_out: tuple[int, ...] | None,
    fan_in: tuple[int, ...] | None,
) -> None:
    if fan_out is not None and fan_in is not None and set(fan_out) & set(fan_in):
        raise ValueError(
            f'fan_out_axes {fan_out} and fan_in_axes {fan_in} overlap.'
        )


class TensorRole:
    """Semantic role of a parameter; calling a role declares it.

    Roles are module-level singletons compared by type, so they survive
    copying and pickling and support ``isinstance`` checks against role
    families such as :class:`MatrixRole`. Class attributes are defaults that
    collection records as inferences; they never override declarations.
    """

    name: ClassVar[str]
    muon_eligible: ClassVar[bool] = False
    lr_scale_default: ClassVar[float] = 1.0
    wd_scale_default: ClassVar[float] = 1.0
    role_fields: ClassVar[frozenset[str]] = frozenset()
    pinned_optimizer: ClassVar[RoutingDirective | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        unknown = cls.role_fields - _ROLE_SPECIFIC_FIELDS
        if unknown:
            raise TypeError(
                f'{cls.__name__} declares unknown role fields {sorted(unknown)}.'
            )

    @property
    def declared_role(self) -> TensorRole | None:
        """Role recorded in :class:`InlineMetadata` when this role is called."""
        return self

    def default_fan_axes(self, shape: tuple[int, ...]) -> FanAxes | None:
        """Return the matrix interpretation of ``shape``, if the role has one."""
        return None

    def __call__(
        self,
        param: torch.Tensor | nn.Parameter,
        /,
        *,
        optimizer: RoutingDirective | None = None,
        lr: float | None = None,
        lr_scale: float | None = None,
        wd: float | None = None,
        wd_scale: float | None = None,
        fan_out_axes: Axes | None = None,
        fan_in_axes: Axes | None = None,
        comment: str | tuple[str, ...] | None = None,
        weight_telemetry: tuple[Callable[..., object], ...] | None = None,
        activation_telemetry: tuple[Callable[..., object], ...] | None = None,
        gradient_telemetry: tuple[Callable[..., object], ...] | None = None,
        **role_fields: Any,
    ) -> nn.Parameter:
        """Declare this role on ``param`` and return it as an ``nn.Parameter``."""
        unexpected = set(role_fields) - self.role_fields
        if unexpected:
            accepted = sorted(self.role_fields) or 'none'
            raise TypeError(
                f'Role {self!r} does not accept {sorted(unexpected)}; '
                f'its role-specific fields are: {accepted}.'
            )
        if self.pinned_optimizer is not None:
            if optimizer is not None:
                raise TypeError(
                    f'{self!r} pins the optimizer to '
                    f'{self.pinned_optimizer.__name__}; do not pass optimizer.'
                )
            optimizer = self.pinned_optimizer
        if optimizer is not None and optimizer not in (UseMuon, UseAdam):
            raise TypeError(
                'optimizer must be a routing directive (UseMuon or UseAdam); '
                f'got {optimizer!r}. Concrete optimizers are chosen when the '
                'optimizer is built, not in model code.'
            )
        conv_groups = role_fields.get('conv_groups')
        if conv_groups is not None and (
            isinstance(conv_groups, bool)
            or not isinstance(conv_groups, int)
            or conv_groups < 1
        ):
            raise ValueError(
                f'conv_groups must be a positive int; got {conv_groups!r}.'
            )

        parameter = param if isinstance(param, nn.Parameter) else nn.Parameter(param)
        existing = get_metadata(parameter)
        if existing is not None:
            raise ValueError(
                'Parameter already carries a declaration '
                f'(role={existing.role!r}); declare each parameter once. For '
                'a weight with several uses, declare one role covering all of '
                'them (e.g. TiedEmbedding). To override a declaration, edit '
                'the inline metadata table before building the optimizer.'
            )

        group_axis = role_fields.get('group_axis')
        if group_axis is not None:
            if isinstance(group_axis, bool) or not isinstance(group_axis, int):
                raise TypeError(f'group_axis must be an int; got {group_axis!r}.')
            (role_fields['group_axis'],) = _normalize_axes(
                group_axis,
                parameter.ndim,
                'group_axis',
            )
        normalized_out = _normalize_axes(fan_out_axes, parameter.ndim, 'fan_out_axes')
        normalized_in = _normalize_axes(fan_in_axes, parameter.ndim, 'fan_in_axes')
        _check_fan_axes(normalized_out, normalized_in)
        set_metadata(
            parameter,
            InlineMetadata(
                role=self.declared_role,
                optimizer=optimizer,
                lr=lr,
                lr_scale=lr_scale,
                wd=wd,
                wd_scale=wd_scale,
                fan_out_axes=normalized_out,
                fan_in_axes=normalized_in,
                comment=comment,
                weight_telemetry=weight_telemetry,
                activation_telemetry=activation_telemetry,
                gradient_telemetry=gradient_telemetry,
                **role_fields,
            ),
        )
        return parameter

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other)

    def __hash__(self) -> int:
        return hash(type(self))

    def __repr__(self) -> str:
        return self.name


def _linear_axes(shape: tuple[int, ...]) -> FanAxes | None:
    return FanAxes((0,), (1,)) if len(shape) == 2 else None


class Auto_(TensorRole):
    """Declare hints while leaving the role to inference.

    Records ``role=None``, so the parameter resolves exactly as if it were
    unannotated apart from the declared fields. Role-specific fields are
    accepted here and validated against the inferred role at collection.
    """

    name = 'auto'
    role_fields = _ROLE_SPECIFIC_FIELDS

    @property
    def declared_role(self) -> TensorRole | None:
        return None


class MuonParam_(Auto_):
    """:data:`Auto` with the optimizer pinned to :class:`UseMuon`."""

    name = 'muon_param'
    pinned_optimizer = UseMuon


class AdamParam_(Auto_):
    """:data:`Auto` with the optimizer pinned to :class:`UseAdam`."""

    name = 'adam_param'
    pinned_optimizer = UseAdam


class Unassigned_(TensorRole):
    """No semantic role; downstream policy decides how to treat the tensor.

    Inferred when no other role applies. Declaring it suppresses inference.
    Matrices default to ``(out, in)`` geometry so a policy can still opt them
    into Muon.
    """

    name = 'unassigned'

    def default_fan_axes(self, shape: tuple[int, ...]) -> FanAxes | None:
        return _linear_axes(shape)


class Gain_(TensorRole):
    """Multiplicative scalar or vector gain, such as a norm weight."""

    name = 'gain'
    wd_scale_default = 0.0


class ResidualPathGain_(Gain_):
    """Gain applied to a whole residual branch."""

    name = 'residual_path_gain'
    lr_scale_default = 0.2


class IdentityPathGain_(Gain_):
    """Gain applied to a whole identity (skip) path."""

    name = 'identity_path_gain'
    lr_scale_default = 0.2


class Bias_(TensorRole):
    """Additive scalar or vector bias."""

    name = 'bias'
    wd_scale_default = 0.0


class Embedding_(TensorRole):
    """Lookup table stored ``(num_embeddings, dim)``; its input is the index."""

    name = 'embedding'
    wd_scale_default = 0.0

    def default_fan_axes(self, shape: tuple[int, ...]) -> FanAxes | None:
        return FanAxes((1,), (0,)) if len(shape) == 2 else None


class Logit_(TensorRole):
    """Readout producing logits, stored ``(out, in)``."""

    name = 'logit'
    wd_scale_default = 0.0

    def default_fan_axes(self, shape: tuple[int, ...]) -> FanAxes | None:
        return _linear_axes(shape)


class TiedEmbedding_(TensorRole):
    """One weight shared by an input embedding and an output readout."""

    name = 'tied_embedding'
    wd_scale_default = 0.0


class MatrixRole(TensorRole):
    """Family of roles that are matrices or matrix stacks by default on Muon."""

    muon_eligible = True


class Projection_(MatrixRole):
    """Dense projection stored ``(out, in)``, as in ``nn.Linear``."""

    name = 'projection'

    def default_fan_axes(self, shape: tuple[int, ...]) -> FanAxes | None:
        return _linear_axes(shape)


class AttnQ_(Projection_):
    name = 'attn_q'


class AttnK_(Projection_):
    name = 'attn_k'


class AttnV_(Projection_):
    name = 'attn_v'


class AttnO_(Projection_):
    name = 'attn_o'


class MatrixStack_(MatrixRole):
    """Independent ``(out, in)`` matrices stacked along the leading axes."""

    name = 'matrix_stack'

    def default_fan_axes(self, shape: tuple[int, ...]) -> FanAxes | None:
        ndim = len(shape)
        return FanAxes((ndim - 2,), (ndim - 1,)) if ndim >= 3 else None


class ConvRole(MatrixRole):
    """Convolution kernel stored ``(out, in / groups, *kernel)``.

    Also the family of all convolution kernels, including transposed ones.
    """

    def default_fan_axes(self, shape: tuple[int, ...]) -> FanAxes | None:
        ndim = len(shape)
        return FanAxes((0,), tuple(range(1, ndim))) if ndim >= 3 else None


class ConvTransposeRole(ConvRole):
    """Transposed convolution kernel stored ``(in, out / groups, *kernel)``."""

    def default_fan_axes(self, shape: tuple[int, ...]) -> FanAxes | None:
        ndim = len(shape)
        return FanAxes(tuple(range(1, ndim)), (0,)) if ndim >= 3 else None


class GroupedConvRole(TensorRole):
    """Mixin for kernels whose ``group_axis`` splits into ``conv_groups`` blocks.

    Each contiguous block is an independent matrix. ``group_axis`` defaults to
    0, which matches PyTorch's ``Conv*d`` and ``ConvTranspose*d`` layouts
    regardless of memory format.
    """

    role_fields = frozenset({'conv_groups', 'group_axis'})


class ConvDense_(ConvRole):
    name = 'conv_dense'


class ConvGrouped_(GroupedConvRole, ConvRole):
    name = 'conv_grouped'


class ConvDepthwise_(GroupedConvRole, ConvRole):
    name = 'conv_depthwise'
    muon_eligible = False


class ConvTransposeDense_(ConvTransposeRole):
    name = 'conv_transpose_dense'


class ConvTransposeGrouped_(GroupedConvRole, ConvTransposeRole):
    name = 'conv_transpose_grouped'


class ConvTransposeDepthwise_(GroupedConvRole, ConvTransposeRole):
    name = 'conv_transpose_depthwise'
    muon_eligible = False


Auto = Auto_()
MuonParam = MuonParam_()
AdamParam = AdamParam_()
Unassigned = Unassigned_()
Gain = Gain_()
ResidualPathGain = ResidualPathGain_()
IdentityPathGain = IdentityPathGain_()
Bias = Bias_()
Embedding = Embedding_()
Logit = Logit_()
TiedEmbedding = TiedEmbedding_()
Projection = Projection_()
AttnQ = AttnQ_()
AttnK = AttnK_()
AttnV = AttnV_()
AttnO = AttnO_()
MatrixStack = MatrixStack_()
ConvDense = ConvDense_()
ConvGrouped = ConvGrouped_()
ConvDepthwise = ConvDepthwise_()
ConvTransposeDense = ConvTransposeDense_()
ConvTransposeGrouped = ConvTransposeGrouped_()
ConvTransposeDepthwise = ConvTransposeDepthwise_()


@dataclass(frozen=True, slots=True)
class DerivedMetadata:
    """Structural facts and inferences gathered at collection time.

    ``role`` is the inferred role, recorded even when one was declared, and is
    :data:`Unassigned` when nothing else applies. Fields that depend on a role
    are computed from the declared role when present, otherwise from the
    inferred one. ``conv_groups`` comes from the parent convolution module, and
    ``group_axis`` is the role's default.

    ``fan_out``, ``fan_in`` and ``matrix_count`` describe the independent
    matrices under the resolved geometry (declared values first, then the
    fields here): fan sizes are per matrix, so the side holding the group axis
    is divided by the number of groups, and ``matrix_count`` is the product of
    the stack-axis sizes times the number of groups.
    """

    address: str
    module_address: str
    local_name: str
    module_type: type[nn.Module]
    shape: tuple[int, ...]
    ndim: int
    numel: int
    requires_grad: bool
    init_depth: int
    role: TensorRole
    muon_eligible: bool
    lr_scale: float
    wd_scale: float
    fan_out_axes: tuple[int, ...] | None
    fan_in_axes: tuple[int, ...] | None
    conv_groups: int | None
    group_axis: int | None
    fan_out: int | None
    fan_in: int | None
    matrix_count: int | None


type TensorRoleInferencePolicy = Callable[
    [nn.Parameter, nn.Module, str],
    TensorRole | None,
]

_CONV_MODULES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_CONV_TRANSPOSE_MODULES = (
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)
_NORMALIZATION_MODULES = (
    nn.RMSNorm,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


def infer_tensor_role_simple(
    parameter: nn.Parameter,
    parent: nn.Module,
    local_name: str,
) -> TensorRole | None:
    """Infer a role from standard module types.

    Tensors with ``ndim >= 2`` outside recognized modules are
    :data:`Unassigned`; downstream policy decides how to treat them.
    """
    if isinstance(parent, _CONV_MODULES + _CONV_TRANSPOSE_MODULES):
        if local_name == 'weight':
            dense, grouped, depthwise = (
                (ConvTransposeDense, ConvTransposeGrouped, ConvTransposeDepthwise)
                if isinstance(parent, _CONV_TRANSPOSE_MODULES)
                else (ConvDense, ConvGrouped, ConvDepthwise)
            )
            if parent.groups == 1:
                return dense
            if parent.groups == parent.in_channels:
                return depthwise
            return grouped
        if local_name == 'bias':
            return Bias
    if isinstance(parent, (nn.Embedding, nn.EmbeddingBag)) and local_name == 'weight':
        return Embedding
    if isinstance(parent, nn.Linear):
        if local_name == 'weight':
            return Projection
        if local_name == 'bias':
            return Bias
    if isinstance(parent, _NORMALIZATION_MODULES):
        if local_name == 'weight':
            return Gain
        if local_name == 'bias':
            return Bias
    if parameter.ndim <= 1:
        return Bias if local_name == 'bias' else Gain
    return Unassigned


def _first_present(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _check_role_fields(role: TensorRole, inline: InlineMetadata) -> None:
    for field in sorted(_ROLE_SPECIFIC_FIELDS - role.role_fields):
        if getattr(inline, field) is not None:
            raise ValueError(
                f'{field} was declared, but role {role!r} does not accept it.'
            )


def _resolve_groups(
    role: TensorRole,
    inline: InlineMetadata,
    module_groups: int | None,
    shape: tuple[int, ...],
    fan_axes: tuple[int, ...] | None,
) -> tuple[int, int | None]:
    """Return the group count and group axis used to size each matrix.

    Declarations take precedence over the parent module's ``groups`` without
    cross-checking, so annotations on third-party modules are trusted.
    """
    if 'conv_groups' not in role.role_fields:
        return 1, None
    groups = _first_present(inline.conv_groups, module_groups)
    if groups is None:
        raise ValueError(f'role {role!r} requires conv_groups.')
    if not shape:
        raise ValueError(f'role {role!r} cannot group a 0-dimensional tensor.')
    group_axis = _first_present(inline.group_axis, 0)
    if fan_axes is not None and group_axis not in fan_axes:
        raise ValueError(
            f'group_axis {group_axis} must be one of the fan axes {fan_axes}.'
        )
    if shape[group_axis] % groups:
        raise ValueError(
            f'axis {group_axis} of size {shape[group_axis]} is not divisible by '
            f'conv_groups={groups}.'
        )
    return groups, group_axis


def derive_metadata(
    parameter: nn.Parameter,
    parent: nn.Module,
    *,
    address: str,
    init_depth: int,
    inline: InlineMetadata,
    role_policy: TensorRoleInferencePolicy = infer_tensor_role_simple,
) -> DerivedMetadata:
    """Build the derived metadata for one parameter binding."""
    module_address, _, local_name = address.rpartition('.')
    shape = tuple(int(dimension) for dimension in parameter.shape)
    inferred_role = role_policy(parameter, parent, local_name)
    if inferred_role is None:
        inferred_role = Unassigned
    elif inferred_role.declared_role is None:
        raise TypeError(
            f'Role inference returned {inferred_role!r} for {address!r}; '
            'inference must return a concrete role.'
        )
    role = _first_present(inline.role, inferred_role)
    module_groups = (
        parent.groups
        if (
            isinstance(parent, _CONV_MODULES + _CONV_TRANSPOSE_MODULES)
            and local_name == 'weight'
        )
        else None
    )

    default_axes = role.default_fan_axes(shape)
    fan_out_axes = None if default_axes is None else default_axes.fan_out
    fan_in_axes = None if default_axes is None else default_axes.fan_in
    resolved_out = _first_present(inline.fan_out_axes, fan_out_axes)
    resolved_in = _first_present(inline.fan_in_axes, fan_in_axes)
    try:
        _check_role_fields(role, inline)
        if (resolved_out is None) != (resolved_in is None):
            raise ValueError(
                'fan_out_axes and fan_in_axes must both resolve or both be '
                f'missing; got {resolved_out} and {resolved_in}.'
            )
        _check_fan_axes(resolved_out, resolved_in)
        resolved_fan_axes = (
            None if resolved_out is None else resolved_out + resolved_in
        )
        groups, group_axis = _resolve_groups(
            role,
            inline,
            module_groups,
            shape,
            resolved_fan_axes,
        )
    except ValueError as error:
        raise ValueError(f'Parameter {address!r}: {error}') from error

    fan_out = fan_in = matrix_count = None
    if resolved_out is not None:
        fan_out = prod(shape[axis] for axis in resolved_out)
        fan_in = prod(shape[axis] for axis in resolved_in)
        if group_axis in resolved_out:
            fan_out //= groups
        elif group_axis in resolved_in:
            fan_in //= groups
        stack_axes = set(range(len(shape))) - set(resolved_fan_axes)
        matrix_count = prod(shape[axis] for axis in stack_axes) * groups

    return DerivedMetadata(
        address=address,
        module_address=module_address,
        local_name=local_name,
        module_type=type(parent),
        shape=shape,
        ndim=parameter.ndim,
        numel=parameter.numel(),
        requires_grad=parameter.requires_grad,
        init_depth=init_depth,
        role=inferred_role,
        muon_eligible=role.muon_eligible,
        lr_scale=role.lr_scale_default,
        wd_scale=role.wd_scale_default,
        fan_out_axes=fan_out_axes,
        fan_in_axes=fan_in_axes,
        conv_groups=module_groups,
        group_axis=0 if 'group_axis' in role.role_fields else None,
        fan_out=fan_out,
        fan_in=fan_in,
        matrix_count=matrix_count,
    )


class ParamRecord(NamedTuple):
    """One canonical parameter binding discovered beneath a root module."""

    parameter: nn.Parameter
    parent: nn.Module
    inline: InlineMetadata
    derived: DerivedMetadata


_NO_DECLARATION = InlineMetadata()


def iter_param_records(
    module: nn.Module,
    role_policy: TensorRoleInferencePolicy = infer_tensor_role_simple,
) -> Iterator[ParamRecord]:
    """Yield a record for each unique parameter, in registration order."""
    seen_params: set[int] = set()
    for module_address, parent in module.named_modules():
        init_depth = 0 if not module_address else module_address.count('.') + 1
        for local_name, parameter in parent.named_parameters(recurse=False):
            if id(parameter) in seen_params:
                continue
            seen_params.add(id(parameter))
            address = (
                f'{module_address}.{local_name}'
                if module_address
                else local_name
            )
            inline = get_metadata(parameter) or _NO_DECLARATION
            yield ParamRecord(
                parameter=parameter,
                parent=parent,
                inline=inline,
                derived=derive_metadata(
                    parameter,
                    parent,
                    address=address,
                    init_depth=init_depth,
                    inline=inline,
                    role_policy=role_policy,
                ),
            )


class MetadataTables(NamedTuple):
    """Address-keyed views of every parameter's inline and derived metadata."""

    inline: pd.DataFrame
    derived: pd.DataFrame

    def copy(self) -> MetadataTables:
        return MetadataTables(self.inline.copy(), self.derived.copy())


_NULLABLE_DTYPES = {
    'lr': 'Float64',
    'lr_scale': 'Float64',
    'wd': 'Float64',
    'wd_scale': 'Float64',
    'fan_out': 'Int64',
    'fan_in': 'Int64',
    'matrix_count': 'Int64',
    'conv_groups': 'Int64',
    'group_axis': 'Int64',
}


def _dataclass_frame(
    rows: list[Any],
    cls: type,
    addresses: list[str],
    *,
    exclude: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    columns = [field.name for field in fields(cls) if field.name not in exclude]
    frame = pd.DataFrame(
        [[getattr(row, column) for column in columns] for row in rows],
        columns=columns,
        index=pd.Index(addresses, name='address'),
        dtype=object,
    )
    for column, dtype in _NULLABLE_DTYPES.items():
        if column in frame:
            frame[column] = frame[column].astype(dtype)
    for column in ('ndim', 'numel', 'init_depth'):
        if column in frame:
            frame[column] = frame[column].astype('int64')
    for column in ('requires_grad', 'muon_eligible'):
        if column in frame:
            frame[column] = frame[column].astype(bool)
    return frame


def collect_metadata(
    module: nn.Module,
    role_policy: TensorRoleInferencePolicy = infer_tensor_role_simple,
) -> MetadataTables:
    """Collect every parameter's declarations and derived metadata.

    Both frames share the same ``address`` index. Unannotated parameters have
    an all-null inline row.
    """
    records = list(iter_param_records(module, role_policy))
    addresses = [record.derived.address for record in records]
    return MetadataTables(
        inline=_dataclass_frame(
            [record.inline for record in records],
            InlineMetadata,
            addresses,
        ),
        derived=_dataclass_frame(
            [record.derived for record in records],
            DerivedMetadata,
            addresses,
            exclude=frozenset({'address'}),
        ),
    )


def collect_or_copy_metadata(
    module: nn.Module,
    metadata: MetadataTables | None,
) -> MetadataTables:
    """Return ``collect_metadata(module)``, or a copy of ``metadata`` if given."""
    if metadata is None:
        return collect_metadata(module)
    if not isinstance(metadata, MetadataTables):
        raise TypeError(
            'metadata must be the MetadataTables returned by '
            f'collect_metadata; got {type(metadata).__name__}.'
        )
    return metadata.copy()


def resolve(tables: MetadataTables, field: str) -> pd.Series:
    """Return ``field`` per address: declared value first, then derived."""
    has_inline = field in tables.inline
    has_derived = field in tables.derived
    if has_inline and has_derived:
        return tables.inline[field].combine_first(tables.derived[field])
    if has_inline:
        return tables.inline[field]
    if has_derived:
        return tables.derived[field]
    raise KeyError(f'No metadata field named {field!r}.')


def resolved(tables: MetadataTables) -> pd.DataFrame:
    """Return every field per address, each resolved as in :func:`resolve`."""
    columns = dict.fromkeys([*tables.derived.columns, *tables.inline.columns])
    return pd.DataFrame(
        {column: resolve(tables, column) for column in columns},
        index=tables.derived.index,
    )


def combined(tables: MetadataTables) -> pd.DataFrame:
    """Join both tables side by side under ``inline``/``derived`` column levels."""
    return pd.concat(
        {'inline': tables.inline, 'derived': tables.derived},
        axis='columns',
    )


def _view_value(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, TensorRole):
        return value.name
    if isinstance(value, type):
        return value.__qualname__
    if isinstance(value, tuple):
        return tuple(_view_value(item) for item in value)
    if isinstance(value, (str, int, float, bool)):
        return value
    if callable(value):
        return getattr(value, '__qualname__', str(value))
    return str(value)


def metadata_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Return an export-ready copy of a metadata frame.

    Object references become display strings, and multi-level columns (as
    produced by :func:`combined`) are flattened to dotted names, so the view
    suits ``to_csv``, ``to_json`` and :func:`metadata_to_table` alike.
    """
    view = frame.apply(lambda column: column.map(_view_value)).astype(object)
    if isinstance(view.columns, pd.MultiIndex):
        view.columns = ['.'.join(map(str, column)) for column in view.columns]
    return view


def metadata_to_table(frame: pd.DataFrame, **kwargs: Any) -> str:
    """Render a metadata frame as a terminal-friendly table."""
    view = metadata_view(frame).dropna(axis='columns', how='all')
    view = view.where(view.notna(), None)
    options: dict[str, Any] = {
        'tablefmt': 'rounded_outline',
        'floatfmt': '.6g',
        'missingval': '',
    }
    options.update(kwargs)
    return view.to_markdown(**options)


type MetadataFormat = Literal['table', 'csv', 'json']


def format_metadata(
    frame: pd.DataFrame,
    format: MetadataFormat = 'table',
    **kwargs: Any,
) -> str:
    """Render any metadata frame as a table, CSV or JSON."""
    if format == 'table':
        return '(no rows)' if frame.empty else metadata_to_table(frame, **kwargs)
    if format == 'csv':
        return metadata_view(frame).to_csv(**kwargs)
    if format == 'json':
        return metadata_view(frame).to_json(**kwargs)
    raise ValueError(
        f"Unsupported metadata format {format!r}; expected 'table', 'csv', "
        "or 'json'."
    )


def _per_row(value: float | pd.Series, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.reindex(index).astype('Float64')
    return pd.Series(value, index=index, dtype='Float64')


def resolve_hyperparameters(
    tables: MetadataTables,
    *,
    base_lr: float | pd.Series,
    base_wd: float | pd.Series,
) -> pd.DataFrame:
    """Return per-parameter ``lr`` and ``wd`` from base values and metadata.

    A declared ``lr``/``wd`` is used as is; otherwise the value is the base
    times the resolved scale (declared first, then the role default). Bases may
    vary per row (a Series indexed by address); a null base, like a parameter
    that does not require gradients, leaves the row null throughout.
    """
    rows = resolved(tables)
    trainable = rows['requires_grad'].astype(bool)
    columns: dict[str, pd.Series] = {}
    for target, base in (('lr', base_lr), ('wd', base_wd)):
        base = _per_row(base, rows.index).where(trainable)
        active = base.notna()
        scale = rows[f'{target}_scale'].astype('Float64').where(active)
        declared = rows[target].astype('Float64').where(active)
        columns[f'base_{target}'] = base
        columns[f'{target}_scale'] = scale
        columns[target] = declared.fillna(base * scale)
    return pd.DataFrame(columns, index=rows.index)


def _plain(value: Any) -> Any:
    if _view_value(value) is None:
        return None
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    return value.item() if hasattr(value, 'item') else value


def build_param_groups(
    model: nn.Module,
    hyperparameters: pd.DataFrame,
    *,
    extra: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Group parameters with equal ``lr``, ``wd`` and ``extra`` values.

    Rows with a null ``lr`` are left out. Each ``extra`` column becomes a group
    key, and is omitted from groups where its value is null. Groups appear in
    order of their first parameter's address, so rebuilding from the same
    model and metadata reproduces the order optimizer checkpoints rely on.
    """
    extra_columns = [] if extra is None else list(extra.columns)
    groups: dict[tuple[Any, ...], list[nn.Parameter]] = {}
    for address in hyperparameters.index:
        lr = _plain(hyperparameters.at[address, 'lr'])
        if lr is None:
            continue
        wd = _plain(hyperparameters.at[address, 'wd'])
        if wd is None:
            raise ValueError(f'Parameter {address!r} has an lr but no weight decay.')
        extras = tuple(_plain(extra.at[address, column]) for column in extra_columns)
        key = (float(lr), float(wd), extras)
        groups.setdefault(key, []).append(model.get_parameter(address))
    return [
        {
            'params': parameters,
            'lr': lr,
            'weight_decay': wd,
            **{
                column: value
                for column, value in zip(extra_columns, extras, strict=True)
                if value is not None
            },
        }
        for (lr, wd, extras), parameters in groups.items()
    ]


def param_groups(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    metadata: MetadataTables | None = None,
) -> list[dict[str, Any]]:
    """Return role-aware parameter groups for any PyTorch optimizer.

        optimizer = torch.optim.AdamW(param_groups(model, lr=3e-4, weight_decay=0.1))

    Routing directives (``UseMuon``/``UseAdam``) are ignored; every trainable
    parameter is included.
    """
    tables = collect_or_copy_metadata(model, metadata)
    return build_param_groups(
        model,
        resolve_hyperparameters(tables, base_lr=lr, base_wd=weight_decay),
    )


def overview(
    tables: MetadataTables,
    hyperparameters: pd.DataFrame,
    optimizer: type[torch.optim.Optimizer] | pd.Series,
) -> pd.DataFrame:
    """Summarize each parameter's role, shape, optimizer, LR and weight decay.

    ``optimizer`` is one class for every trainable row, or a Series of classes
    by address; rows without an LR show no optimizer. ``lr`` and ``wd`` are
    construction-time values; schedulers may change group LRs afterwards.
    """
    index = tables.derived.index
    if not isinstance(optimizer, pd.Series):
        optimizer = pd.Series([optimizer] * len(index), index=index, dtype=object)
    optimizer = optimizer.where(hyperparameters['lr'].notna(), None)
    return pd.DataFrame(
        {
            'role': resolve(tables, 'role'),
            'shape': tables.derived['shape'],
            'optimizer': optimizer.astype(object),
            'lr': hyperparameters['lr'],
            'wd': hyperparameters['wd'],
        }
    )


__all__ = [
    'AdamParam',
    'AttnK',
    'AttnO',
    'AttnQ',
    'AttnV',
    'Auto',
    'Axes',
    'Bias',
    'ConvDense',
    'ConvDepthwise',
    'ConvGrouped',
    'ConvRole',
    'ConvTransposeDense',
    'ConvTransposeDepthwise',
    'ConvTransposeGrouped',
    'ConvTransposeRole',
    'DerivedMetadata',
    'Embedding',
    'FanAxes',
    'Gain',
    'GroupedConvRole',
    'IdentityPathGain',
    'InlineMetadata',
    'Logit',
    'MatrixRole',
    'MatrixStack',
    'MetadataFormat',
    'MetadataTables',
    'MuonParam',
    'ParamRecord',
    'Projection',
    'ResidualPathGain',
    'RoutingDirective',
    'TensorRole',
    'TensorRoleInferencePolicy',
    'TiedEmbedding',
    'Unassigned',
    'UseAdam',
    'UseMuon',
    'build_param_groups',
    'collect_metadata',
    'collect_or_copy_metadata',
    'combined',
    'derive_metadata',
    'format_metadata',
    'get_metadata',
    'infer_tensor_role_simple',
    'iter_param_records',
    'metadata_to_table',
    'metadata_view',
    'overview',
    'param_groups',
    'resolve',
    'resolve_hyperparameters',
    'resolved',
    'set_metadata',
]
