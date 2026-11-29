# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained, fixed-geometry specifications relative to C,T,Z,Y,X,W."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import prod
import re


_CANONICAL = 'tzyxw'


def _groups(expression: str) -> tuple[tuple[str, ...], ...]:
    if any(char in expression for char in '{}[]<>'):
        raise NotImplementedError('bracketed traversals are not implemented yet')
    tokens = re.findall(r'\.\.\.|\(|\)|[A-Za-z][A-Za-z0-9_]*|\S', expression)
    groups, current = [], None
    for token in tokens:
        if token == '...':
            if current is not None or groups:
                raise ValueError('ellipsis must be a standalone leading group')
            groups.append(('...',))
        elif token == '(':
            if current is not None:
                raise ValueError('nested groups are not supported')
            current = []
        elif token == ')':
            if current is None:
                raise ValueError('unmatched closing parenthesis')
            groups.append(tuple(current))
            current = None
        elif token == '1':
            if current is None:
                groups.append(())
        elif not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', token) or token.endswith('_'):
            raise ValueError('use named factors, singleton groups, and parentheses')
        elif current is None:
            groups.append((token,))
        else:
            current.append(token)
    if current is not None or not groups:
        raise ValueError('expression must contain complete axis groups')
    names = [name for group in groups for name in group]
    if len(names) != len(set(names)):
        raise ValueError('each named factor must occur exactly once on each side')
    return tuple(groups)


def _expression(groups) -> str:
    return ' '.join(group[0] if len(group) == 1 else '(' + ' '.join(group) + ')'
                    for group in groups)


def _names(groups):
    return tuple(name for group in groups for name in group if name != '...')


@dataclass(frozen=True)
class Canvas:
    """An invertible LHS -> RHS expression and its resolved factor lengths.

    Required metadata x,y,z,t,w gives the fixed coordinate shape T,Z,Y,X,W.
    The LHS must expose those six dimensions positionally, optionally preceded
    by a leading ellipsis and/or one standalone named batch axis. Factor names
    are arbitrary: no patch/tile naming convention is interpreted. All factors
    except the named batch axis and the standalone LHS payload factor require
    explicit positive integer lengths. The payload extent is inferred from input.
    Both sides preserve the same factors and leading ellipsis. Named batch
    axes can be folded with fixed factors on the RHS and are inferred at runtime.

    None carries geometry only. It cannot be used as a Rearrange endpoint.
    Coordinate sizes are fixed; batch and payload extents may vary between calls.
    """

    # None lets callers ferry geometry/axis lengths without inventing a tensor
    # expression. Non-null expressions still undergo full representation checks.
    expression: str | None = None
    axes_lengths: Mapping[str, int] | tuple[tuple[str, int], ...] = field(default_factory=tuple)
    _lhs_groups: tuple = field(init=False, default=(), repr=False, compare=False)
    _rhs_groups: tuple = field(init=False, default=(), repr=False, compare=False)
    _payload_name: str | None = field(init=False, default=None, repr=False, compare=False)
    _batch_name: str | None = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self):
        lengths = dict(self.axes_lengths)
        for name, size in lengths.items():
            if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name)
                    or name.endswith('_') or type(size) is not int or size <= 0):
                raise ValueError('axes_lengths must bind valid names to positive integer sizes')
        missing = set(_CANONICAL) - lengths.keys()
        if missing:
            raise ValueError(f'axes_lengths requires explicit x,y,z,t,w; missing {sorted(missing)}')
        object.__setattr__(self, 'axes_lengths', tuple(sorted(lengths.items())))
        if self.expression is None:
            return
        if not isinstance(self.expression, str) or self.expression.count('->') != 1:
            raise ValueError('expression must contain exactly one LHS -> RHS mapping')
        lhs, rhs = (_groups(part) for part in self.expression.split('->'))
        if len(lhs) < 6:
            raise ValueError('LHS must expose six canonical non-batch dimensions')
        prefix = lhs[:-6]
        has_ellipsis = bool(prefix and prefix[0] == ('...',))
        named = prefix[1:] if has_ellipsis else prefix
        if len(named) > 1 or any(len(group) != 1 or group == ('...',) for group in named):
            raise ValueError('LHS batch prefix must be ..., one named axis, or both')
        batch_name = named[0][0] if named else None
        if len(lhs[-6]) != 1:
            raise ValueError('LHS payload must be one unbound standalone factor')
        payload_name = lhs[-6][0]
        if payload_name in lengths:
            raise ValueError('LHS payload must be unbound')
        if any(batch_name in group and payload_name in group for group in rhs):
            raise ValueError('batch and payload must occupy separate RHS groups')
        if batch_name in lengths:
            raise ValueError('named batch axis must be unbound')
        if any('...' in group for group in lhs[-5:]):
            raise ValueError('ellipsis must precede all six canonical dimensions')
        if (rhs[0] == ('...',)) != has_ellipsis:
            raise ValueError('both sides must preserve the same leading ellipsis')
        if set(_names(lhs)) != set(_names(rhs)):
            raise ValueError('both sides must contain the same named factors')
        unknown = set(_names(lhs)) - lengths.keys() - {batch_name, payload_name}
        if unknown:
            raise ValueError(f'unbound factors: {sorted(unknown)}')
        actual = tuple(prod(lengths[a] for a in group) for group in lhs[-5:])
        if actual != self.canonical_shape:
            raise ValueError(f'LHS resolves to {actual}, expected canonical T,Z,Y,X,W {self.canonical_shape}')
        object.__setattr__(self, '_lhs_groups', lhs)
        object.__setattr__(self, '_rhs_groups', rhs)
        object.__setattr__(self, '_batch_name', batch_name)
        object.__setattr__(self, '_payload_name', payload_name)
        object.__setattr__(self, 'expression', f'{_expression(lhs)} -> {_expression(rhs)}')

    def _require_expression(self):
        if self.expression is None:
            raise ValueError('geometry-only Canvas has no executable expression')

    @property
    def canonical_shape(self) -> tuple[int, ...]:
        lengths = dict(self.axes_lengths)
        return tuple(lengths[a] for a in _CANONICAL)

    @property
    def lhs(self) -> str:
        self._require_expression()
        return _expression(self._lhs_groups)

    @property
    def rhs(self) -> str:
        self._require_expression()
        return _expression(self._rhs_groups)

    @property
    def has_ellipsis(self) -> bool:
        self._require_expression()
        return self._lhs_groups[0] == ('...',)

    @property
    def batch_name(self) -> str | None:
        self._require_expression()
        return self._batch_name

    @property
    def payload_name(self) -> str:
        self._require_expression()
        return self._payload_name

    @property
    def batch_signature(self):
        return self.has_ellipsis, self.batch_name is not None

    @property
    def expression_lengths(self) -> dict[str, int]:
        self._require_expression()
        names = set(_names(self._lhs_groups))
        return {a: n for a, n in self.axes_lengths if a in names}

    def tensor_shape(self, *, batch_size: int = 1,
                     batch_shape: tuple[int, ...] = (), **runtime_sizes: int) -> tuple[int, ...]:
        """RHS shape; batch_shape expands ..., batch_size resolves the named batch."""
        self._require_expression()
        batch_shape = tuple(batch_shape)
        if any(type(n) is not int or n < 0 for n in (batch_size, *batch_shape)):
            raise ValueError('batch sizes must be nonnegative integers')
        if batch_shape and not self.has_ellipsis:
            raise ValueError('batch_shape requires an ellipsis')
        if batch_size != 1 and self.batch_name is None:
            raise ValueError('batch_size requires a named batch axis')
        if set(runtime_sizes) - {self.payload_name}:
            raise ValueError('runtime sizes may only bind the payload factor')
        width = runtime_sizes.get(self.payload_name, 1)
        if type(width) is not int or width <= 0:
            raise ValueError('payload extent must be positive')
        sizes = self.expression_lengths | {self.payload_name: width} | ({self.batch_name: batch_size} if self.batch_name else {})
        return tuple(n for group in self._rhs_groups
                     for n in (batch_shape if group == ('...',) else
                               (prod(sizes[a] for a in group),)))


def _validate_pair(src: Canvas, dst: Canvas):
    src._require_expression()
    dst._require_expression()
    if src.canonical_shape != dst.canonical_shape:
        raise ValueError('endpoints must have the same canonical T,Z,Y,X,W shape')
    if src.batch_signature != dst.batch_signature:
        raise ValueError('endpoints must preserve compatible batch prefixes')


def _storage_strides(working: Canvas, storage: Canvas):
    """Prove affine storage offsets for every batch and payload extent.

    Each stride has coefficients for 1, batch, payload, batch*payload. Neither
    dynamic factor is split on the LHS, so all coordinate divisors remain fixed.
    """
    zero = (0, 0, 0, 0)
    def multiply(value, name, canvas):
        if name == canvas.batch_name:
            return (0, value[0], 0, value[2])
        if name == canvas.payload_name:
            return (0, 0, value[0], value[1])
        return tuple(n * canvas.expression_lengths[name] for n in value)

    sizes = storage.expression_lengths
    strides, stride = {}, (1, 0, 0, 0)
    for name in reversed(_names(storage._rhs_groups)):
        strides[name] = stride
        stride = multiply(stride, name, storage)

    def coefficients(group, lengths, factor_strides):
        extent = prod(lengths[name] for name in group)
        terms, suffix = {}, 1
        for name in reversed(group):
            size = lengths[name]
            for divisor, scale in ((suffix, 1), (suffix * size, -size)):
                if divisor < extent:
                    old = terms.get(divisor, zero)
                    terms[divisor] = tuple(a + scale * b for a, b in zip(old, factor_strides[name]))
            suffix *= size
        return {d: value for d, value in terms.items() if value != zero}

    working_sizes = working.expression_lengths
    working_strides = {working.payload_name: strides[storage.payload_name]}
    if working.batch_name:
        working_strides[working.batch_name] = strides[storage.batch_name]
    for source_group, target_group in zip(storage._lhs_groups[-5:], working._lhs_groups[-5:]):
        terms = coefficients(source_group, sizes, strides)
        suffix = 1
        for name in reversed(target_group):
            size = working_sizes[name]
            working_strides[name] = (tuple(sum((suffix // d) * v[i] for d, v in terms.items())
                                           for i in range(4)) if size != 1 else (1, 0, 0, 0))
            suffix *= size
        if coefficients(target_group, working_sizes, working_strides) != terms:
            raise ValueError('working tensor cannot be a strided view of the requested storage')

    result = []
    dynamic = {working.batch_name, working.payload_name}
    for group in working._rhs_groups:
        if group == ('...',):
            continue
        active = [name for name in group if name in dynamic or working_sizes[name] != 1]
        for outer, inner in zip(active, active[1:]):
            if working_strides[outer] != multiply(working_strides[inner], inner, working):
                raise ValueError('working groups are incompatible with storage strides')
        result.append(working_strides[active[-1]] if active else (1, 0, 0, 0))
    return tuple(result)


@dataclass(frozen=True)
class TensorLayout:
    """Working representation and optional storage preference for the same data.

    Rearrange enforces destination storage, returning a working-shaped view.
    Source storage is a preference; actual input strides need not match it.
    Different factor names are permitted; canonical shapes and batch prefixes
    must agree. Both supplied canvases must have executable expressions.
    """

    working: Canvas
    storage: Canvas | None = None
    _stride_plan: tuple = field(init=False, default=(), repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.working, Canvas):
            raise TypeError('working must be a Canvas')
        self.working._require_expression()
        if self.storage is not None:
            if not isinstance(self.storage, Canvas):
                raise TypeError('storage must be a Canvas or None')
            _validate_pair(self.working, self.storage)
            object.__setattr__(self, '_stride_plan', _storage_strides(self.working, self.storage))

    @classmethod
    def from_canvas(cls, canvas: Canvas) -> 'TensorLayout':
        return cls(working=canvas)

    def working_tensor_shape(self, **batch_sizes):
        return self.working.tensor_shape(**batch_sizes)

    def working_strides(self, *, batch_size: int = 1,
                        batch_shape: tuple[int, ...] = (), **runtime_sizes: int) -> tuple[int, ...]:
        """Working strides over dense requested storage; requires explicit storage."""
        if self.storage is None:
            raise ValueError('working strides require explicit storage')
        batch_shape = tuple(batch_shape)
        self.working.tensor_shape(batch_size=batch_size, batch_shape=batch_shape, **runtime_sizes)
        width = runtime_sizes.get(self.working.payload_name, 1)
        stride = prod(self.working.canonical_shape) * batch_size * width
        leading = []
        for extent in reversed(batch_shape):
            leading.append(stride)
            stride *= extent
        return tuple(reversed(leading)) + tuple(a + b * batch_size + c * width + d * batch_size * width
                                               for a, b, c, d in self._stride_plan)
