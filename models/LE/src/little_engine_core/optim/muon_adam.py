# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""High-level Muon + Adam optimizer built from parameter metadata tables.

Each stage is a pure function that reads :class:`MetadataTables` (and earlier
stages' outputs) and returns a new address-keyed dataframe of its own
decisions; no stage modifies a frame it did not create. :class:`MuonAdam`
runs the stages once at construction:

    tables = collect_metadata(model)          # optionally edit tables.inline
    optimizer = MuonAdam(model, metadata=tables, lr_muon=..., lr_adam=...)
    print(optimizer.format_overview())

To change routing or hyperparameters, edit the tables (or collect again) and
construct a new optimizer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import pandas as pd
import torch.nn as nn
from torch.optim import AdamW, Optimizer

from ..params import (
    MetadataFormat,
    MetadataTables,
    RoutingDirective,
    UseAdam,
    UseMuon,
    build_param_groups,
    collect_or_copy_metadata,
    format_metadata,
    overview,
    resolve_hyperparameters,
    resolved,
)
from .muon import LRConvention, Muon, _MuonBase, matrix_geometry
from .router import OptimizerRouter

type RoutingPolicy = Callable[[pd.Series], RoutingDirective]
type Geometry = tuple[
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    int | None,
    int | None,
]

DEFAULT_WEIGHT_DECAY = 0.1

_NO_GEOMETRY: Geometry = (None, None, None, None)


class MuonAdamDecisions(NamedTuple):
    """MuonAdam's own address-keyed tables, one per stage.

    ``routing``: ``directive``, the declared routing directive, and
    ``optimizer``, the concrete class chosen (null when frozen).
    ``hyperparameters``: ``base_lr``, ``lr_scale``, ``lr``, ``base_wd``,
    ``wd_scale``, ``wd`` (see :func:`params.resolve_hyperparameters`).
    ``geometry``: the matrix geometry passed to Muon; null off Muon rows.
    """

    routing: pd.DataFrame
    hyperparameters: pd.DataFrame
    geometry: pd.DataFrame


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    missing = pd.isna(value)
    return isinstance(missing, bool) and missing


def _optional_int(value: Any) -> int | None:
    return None if _is_missing(value) else int(value)


def _optional_axes(value: Any) -> tuple[int, ...] | None:
    return None if _is_missing(value) else tuple(int(axis) for axis in value)


def _validate_tables(root: nn.Module, tables: MetadataTables) -> None:
    inline, derived = tables
    for name, frame in (('inline', inline), ('derived', derived)):
        if frame.index.name != 'address':
            raise ValueError(f"The {name} table's index must be named 'address'.")
        if not frame.index.is_unique:
            raise ValueError(f'The {name} table has duplicate addresses.')
    if not inline.index.equals(derived.index):
        raise ValueError('The inline and derived tables have different addresses.')
    expected = set(dict(root.named_parameters()))
    actual = set(derived.index)
    if actual != expected:
        raise ValueError(
            'Metadata tables do not match the supplied model; '
            f'missing={sorted(expected - actual)}, '
            f'unexpected={sorted(actual - expected)}.'
        )


def default_routing_policy(row: pd.Series) -> RoutingDirective:
    """Honor a declared directive; otherwise Muon for Muon-eligible roles."""
    declared = row['optimizer']
    if not _is_missing(declared):
        return declared
    return UseMuon if row['muon_eligible'] else UseAdam


def adam_only_policy(row: pd.Series) -> RoutingDirective:
    """Route every parameter to Adam, overriding declared directives."""
    return UseAdam


def muon_only_policy(row: pd.Series) -> RoutingDirective:
    """Route every parameter to Muon; rows without matrix geometry fail."""
    return UseMuon


def _row_geometry(row: pd.Series) -> Geometry:
    """Return the geometry Muon needs for one resolved row.

    Grouping applies only to roles that accept ``conv_groups``, matching how
    the metadata sizes matrices; a group count of 1 is passed as ungrouped.
    """
    fan_out_axes = _optional_axes(row['fan_out_axes'])
    fan_in_axes = _optional_axes(row['fan_in_axes'])
    groups = None
    group_axis = None
    if 'conv_groups' in row['role'].role_fields:
        groups = _optional_int(row['conv_groups'])
        if groups == 1:
            groups = None
        else:
            group_axis = _optional_int(row['group_axis'])
    return fan_out_axes, fan_in_axes, groups, group_axis


def _check_muon_geometry(address: str, row: pd.Series) -> Geometry:
    geometry = _row_geometry(row)
    shape = tuple(row['shape'])
    try:
        if geometry[0] is None or geometry[1] is None:
            raise ValueError('fan_out_axes and fan_in_axes are not resolved.')
        matrix_geometry(shape, *geometry)
    except ValueError as error:
        raise ValueError(
            f'Parameter {address!r} with shape {shape} is routed to Muon but '
            f'has no valid matrix geometry: {error} Declare fan_out_axes and '
            'fan_in_axes, or route it to UseAdam.'
        ) from error
    return geometry


def route_parameters(
    model: nn.Module,
    tables: MetadataTables,
    *,
    policy: RoutingPolicy = default_routing_policy,
    muon_flavor: type[Optimizer] = Muon,
    adam_flavor: type[Optimizer] = AdamW,
) -> pd.DataFrame:
    """Return the routing table: the concrete optimizer class per parameter.

    ``policy`` maps each row of :func:`params.resolved` to ``UseMuon`` or
    ``UseAdam``; declared directives are inputs the policy may honor or
    override. Rows routed to Muon must have a valid matrix geometry.
    Parameters that do not require gradients are routed to null.
    """
    _validate_tables(model, tables)
    optimizers: list[type[Optimizer] | None] = []
    for address, row in resolved(tables).iterrows():
        if not row['requires_grad']:
            optimizers.append(None)
            continue
        directive = policy(row)
        if directive is UseMuon:
            _check_muon_geometry(address, row)
            optimizers.append(muon_flavor)
        elif directive is UseAdam:
            optimizers.append(adam_flavor)
        else:
            raise TypeError(
                f'Routing policy returned {directive!r} for {address!r}; '
                'expected UseMuon or UseAdam.'
            )
    index = tables.derived.index
    return pd.DataFrame(
        {
            'directive': tables.inline['optimizer'].astype(object),
            'optimizer': pd.Series(optimizers, index=index, dtype=object),
        },
        index=index,
    )


def muon_geometry(
    tables: MetadataTables,
    routing: pd.DataFrame,
    *,
    muon_flavor: type[Optimizer] = Muon,
) -> pd.DataFrame:
    """Return the matrix geometry table; rows not routed to Muon are null."""
    rows = resolved(tables)
    geometries = [
        _check_muon_geometry(address, rows.loc[address])
        if routing.at[address, 'optimizer'] is muon_flavor
        else _NO_GEOMETRY
        for address in rows.index
    ]
    fan_out_axes, fan_in_axes, groups, group_axes = (
        zip(*geometries, strict=True) if geometries else ((), (), (), ())
    )
    return pd.DataFrame(
        {
            'fan_out_axes': pd.Series(fan_out_axes, index=rows.index, dtype=object),
            'fan_in_axes': pd.Series(fan_in_axes, index=rows.index, dtype=object),
            'conv_groups': pd.array(groups, dtype='Int64'),
            'group_axis': pd.array(group_axes, dtype='Int64'),
        },
        index=rows.index,
    )


def _per_optimizer(
    routing: pd.DataFrame,
    values: Mapping[type[Optimizer], float | None],
) -> pd.Series:
    return pd.Series(
        [values.get(optimizer) for optimizer in routing['optimizer']],
        index=routing.index,
        dtype='Float64',
    )


def _paired_lrs(
    lr_muon: float | None,
    lr_adam: float | None,
    convention: LRConvention,
) -> tuple[float, float]:
    if lr_muon is None and lr_adam is None:
        raise ValueError('At least one of lr_muon and lr_adam must be set.')
    if (lr_muon is None or lr_adam is None) and convention != LRConvention.moonshot:
        raise ValueError(
            f'Muon lr_convention={convention.value!r} does not share LR units '
            'with Adam; supply both lr_muon and lr_adam, or use '
            "lr_convention='moonshot'."
        )
    return (
        lr_adam if lr_muon is None else lr_muon,
        lr_muon if lr_adam is None else lr_adam,
    )


class MuonAdam(OptimizerRouter):
    """Route matrix-like parameters to Muon and the remainder to AdamW.

    Parameter groups are built once from ``metadata`` (collected from
    ``model`` when omitted). The input tables are copied on entry, so later
    edits to them do not affect this optimizer. Accessors return copies.

    ``routing_policy`` decides each parameter's directive. ``enable_muon=False``
    and ``enable_adam=False`` are shorthands for :func:`adam_only_policy` and
    :func:`muon_only_policy`; with one optimizer disabled, only that
    optimizer's LR is required.

    The Muon child runs with ``lr_convention='moonshot'`` unless ``muon_kwargs``
    overrides it. Under ``moonshot``, a lone ``lr_muon`` or ``lr_adam`` is
    copied to the other optimizer.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        metadata: MetadataTables | None = None,
        lr_muon: float | None = None,
        lr_adam: float | None = None,
        weight_decay_muon: float = DEFAULT_WEIGHT_DECAY,
        weight_decay_adam: float = DEFAULT_WEIGHT_DECAY,
        muon_flavor: type[_MuonBase] = Muon,
        adam_flavor: type[Optimizer] = AdamW,
        enable_muon: bool = True,
        enable_adam: bool = True,
        routing_policy: RoutingPolicy | None = None,
        muon_kwargs: Mapping[str, Any] | None = None,
        adam_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not (isinstance(muon_flavor, type) and issubclass(muon_flavor, _MuonBase)):
            raise TypeError(
                f'muon_flavor must be Muon, NorMuon, or a subclass; got '
                f'{muon_flavor!r}.'
            )
        if not (isinstance(adam_flavor, type) and issubclass(adam_flavor, Optimizer)):
            raise TypeError(
                f'adam_flavor must be an Optimizer class; got {adam_flavor!r}.'
            )
        if not (enable_muon or enable_adam):
            raise ValueError('At least one of enable_muon and enable_adam must be True.')
        if routing_policy is not None and not (enable_muon and enable_adam):
            raise ValueError(
                'Pass either routing_policy or enable_muon/enable_adam=False, '
                'not both.'
            )
        muon_kwargs = {'lr_convention': LRConvention.moonshot, **(muon_kwargs or {})}
        self.lr_convention = LRConvention(muon_kwargs['lr_convention'])
        if not enable_muon:
            if lr_adam is None:
                raise ValueError('lr_adam is required when Muon is disabled.')
            routing_policy = adam_only_policy
        elif not enable_adam:
            if lr_muon is None:
                raise ValueError('lr_muon is required when Adam is disabled.')
            routing_policy = muon_only_policy
        else:
            lr_muon, lr_adam = _paired_lrs(lr_muon, lr_adam, self.lr_convention)

        tables = collect_or_copy_metadata(model, metadata)
        routing = route_parameters(
            model,
            tables,
            policy=routing_policy or default_routing_policy,
            muon_flavor=muon_flavor,
            adam_flavor=adam_flavor,
        )
        decisions = MuonAdamDecisions(
            routing=routing,
            hyperparameters=resolve_hyperparameters(
                tables,
                base_lr=_per_optimizer(
                    routing, {muon_flavor: lr_muon, adam_flavor: lr_adam}
                ),
                base_wd=_per_optimizer(
                    routing,
                    {muon_flavor: weight_decay_muon, adam_flavor: weight_decay_adam},
                ),
            ),
            geometry=muon_geometry(tables, routing, muon_flavor=muon_flavor),
        )
        super().__init__(
            build_param_groups(
                model,
                decisions.hyperparameters,
                extra=routing[['optimizer']].join(decisions.geometry),
            ),
            optimizer_kwargs={
                muon_flavor: muon_kwargs,
                adam_flavor: dict(adam_kwargs or {}),
            },
        )
        self._metadata = tables
        self._decisions = decisions
        self._overview = overview(tables, decisions.hyperparameters, routing['optimizer'])

    @property
    def metadata(self) -> MetadataTables:
        """Copies of the metadata tables this optimizer was built from."""
        return self._metadata.copy()

    @property
    def decisions(self) -> MuonAdamDecisions:
        """Copies of the routing, hyperparameter and geometry tables."""
        return MuonAdamDecisions(*(frame.copy() for frame in self._decisions))

    def overview(self) -> pd.DataFrame:
        """A copy of the final routing summary (see :func:`params.overview`)."""
        return self._overview.copy()

    def format_overview(
        self,
        format: MetadataFormat = 'table',
        **kwargs: Any,
    ) -> str:
        return format_metadata(self._overview, format, **kwargs)


__all__ = [
    'DEFAULT_WEIGHT_DECAY',
    'MuonAdam',
    'MuonAdamDecisions',
    'RoutingPolicy',
    'adam_only_policy',
    'default_routing_policy',
    'muon_geometry',
    'muon_only_policy',
    'route_parameters',
]
