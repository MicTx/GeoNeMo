# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone Muon and NorMuon optimizers.

Both optimizers use standard PyTorch parameter groups.  Muon-eligible
parameters should be routed here by the caller; parameters requiring AdamW or
another optimizer are intentionally outside this module's scope.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from enum import StrEnum
from math import prod, sqrt
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor
from torch.optim import Optimizer

__all__ = [
    "Axes",
    "LRConvention",
    "MatrixGeometry",
    "Muon",
    "NorMuon",
    "effective_fan_in",
    "effective_fan_out",
    "effective_matrix_shape",
    "matrix_geometry",
    "muon_update",
    "update_scale",
    "zeropower_via_polar_express",
]


class LRConvention(StrEnum):
    """Shape-dependent scaling applied to Muon's orthogonalized update.

    With ``A = fan_out`` and ``B = fan_in``, an orthogonalized update has RMS
    ``1 / sqrt(max(A, B))`` before scaling.

    ``jordan``
        Keller Jordan's original ``sqrt(max(1, A / B))``. Update RMS is
        ``1 / sqrt(B)``; the RMS-to-RMS operator norm is 1 for tall and square
        matrices and clamped for wide ones.
    ``bernstein``
        Bernstein's spectral convention ``sqrt(A / B)``. The update has unit
        RMS-to-RMS operator norm for every shape, so wide matrices are scaled
        down rather than clamped.
    ``moonshot``
        Moonshot AI's ``0.2 * sqrt(max(A, B))``. Update RMS is 0.2 for every
        shape, roughly matching AdamW so one base LR serves both optimizers.
    """

    jordan = "jordan"
    bernstein = "bernstein"
    moonshot = "moonshot"


# Degree-five minimax polynomial composition from Amsel et al., "The Polar
# Express" (2025), for ell=1e-3 and T=8.
_POLAR_EXPRESS_COEFFICIENTS_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)
_POLAR_EXPRESS_SAFETY = 1.01
_POLAR_EXPRESS_COEFFICIENTS = tuple(
    (
        a / _POLAR_EXPRESS_SAFETY,
        b / _POLAR_EXPRESS_SAFETY**3,
        c / _POLAR_EXPRESS_SAFETY**5,
    )
    for a, b, c in _POLAR_EXPRESS_COEFFICIENTS_RAW[:-1]
) + (_POLAR_EXPRESS_COEFFICIENTS_RAW[-1],)

_DEFAULT_MATRIX_BATCH_SIZE = 4
_DEFAULT_BATCHED_MATRIX_NUMEL = 512 * 512


def zeropower_via_polar_express(matrix: Tensor, steps: int = 5) -> Tensor:
    """Approximate the polar factor of one matrix or a batch of matrices.

    The matrix computation runs in bfloat16 and the result is returned in the
    input dtype.  Leading dimensions are treated as batch dimensions.
    """
    if matrix.ndim < 2:
        raise ValueError(
            f"Polar Express requires a tensor with ndim >= 2, got {matrix.ndim}."
        )
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}.")

    transpose = matrix.size(-2) > matrix.size(-1)
    x = matrix.bfloat16()
    if transpose:
        x = x.mT
    x = x / (
        x.norm(dim=(-2, -1), keepdim=True) * _POLAR_EXPRESS_SAFETY + 1e-7
    )

    for step in range(steps):
        a, b, c = _POLAR_EXPRESS_COEFFICIENTS[
            min(step, len(_POLAR_EXPRESS_COEFFICIENTS) - 1)
        ]
        xx_t = x @ x.mT
        x = a * x + (b * xx_t + c * (xx_t @ xx_t)) @ x

    if transpose:
        x = x.mT
    return x.to(dtype=matrix.dtype)


type Axes = int | tuple[int, ...]


class MatrixGeometry(NamedTuple):
    """How a tensor shape is viewed as independent ``(fan_out, fan_in)`` matrices.

    Axes in neither fan tuple are stack axes. When grouped, ``group_axis`` is
    split into ``groups`` contiguous blocks, each an independent matrix. The
    view permutes to ``(groups, *stack, *fan_out, *fan_in)`` before flattening,
    which is valid because orthogonalization commutes with row and column
    permutations.
    """

    fan_out: int
    fan_in: int
    matrix_count: int
    groups: int
    group_axis: int | None
    permutation: tuple[int, ...]
    permuted_shape: tuple[int, ...]
    matrix_shape: tuple[int, ...]


def _normalize_axes(axes: Axes, ndim: int, name: str) -> tuple[int, ...]:
    if isinstance(axes, int):
        axes = (axes,)
    normalized = []
    for axis in axes:
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise ValueError(f"{name} entries must be ints; got {axis!r}.")
        if not -ndim <= axis < ndim:
            raise ValueError(f"{name} axis {axis} is out of range for ndim={ndim}.")
        normalized.append(axis % ndim)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError(
            f"{name} must be non-empty without repeated axes; got {axes!r}."
        )
    return tuple(normalized)


def matrix_geometry(
    shape: tuple[int, ...],
    fan_out_axes: Axes | None = None,
    fan_in_axes: Axes | None = None,
    conv_groups: int | None = None,
    group_axis: int | None = None,
) -> MatrixGeometry:
    """Resolve how Muon views ``shape`` as one matrix or a matrix stack.

    With no fan axes, only 2D tensors are accepted and read as ``(out, in)``.
    ``group_axis`` defaults to 0 when ``conv_groups > 1``. Raises
    ``ValueError`` when the geometry is incompatible with ``shape``.
    """
    shape = tuple(int(dimension) for dimension in shape)
    ndim = len(shape)
    if fan_out_axes is None and fan_in_axes is None:
        if ndim != 2:
            raise ValueError(
                f"Shape {shape} requires fan_out_axes and fan_in_axes; only 2D "
                "tensors default to (out, in)."
            )
        fan_out_axes, fan_in_axes = (0,), (1,)
    elif fan_out_axes is None or fan_in_axes is None:
        raise ValueError("fan_out_axes and fan_in_axes must be set together.")
    out_axes = _normalize_axes(fan_out_axes, ndim, "fan_out_axes")
    in_axes = _normalize_axes(fan_in_axes, ndim, "fan_in_axes")
    if set(out_axes) & set(in_axes):
        raise ValueError(
            f"fan_out_axes {out_axes} and fan_in_axes {in_axes} overlap."
        )
    fan_axes = out_axes + in_axes
    stack_axes = tuple(axis for axis in range(ndim) if axis not in fan_axes)

    groups = 1 if conv_groups is None else conv_groups
    if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
        raise ValueError(f"conv_groups must be a positive int; got {conv_groups!r}.")
    axis: int | None = None
    if groups > 1:
        (axis,) = _normalize_axes(
            0 if group_axis is None else group_axis, ndim, "group_axis"
        )
        if axis not in fan_axes:
            raise ValueError(
                f"group_axis {axis} must be one of the fan axes {fan_axes}."
            )
        if shape[axis] % groups:
            raise ValueError(
                f"Axis {axis} of size {shape[axis]} is not divisible by "
                f"conv_groups={groups}."
            )

    # Materialize the shape products so torch.compile can trace optimizer steps;
    # Dynamo cannot pass a generator object through math.prod.
    fan_out = prod(tuple(shape[a] for a in out_axes))
    fan_in = prod(tuple(shape[a] for a in in_axes))
    if axis in out_axes:
        fan_out //= groups
    elif axis in in_axes:
        fan_in //= groups
    matrix_count = prod(tuple(shape[a] for a in stack_axes)) * groups

    if axis is None:
        split_shape = shape
        permutation = stack_axes + fan_axes
    else:
        split_shape = (*shape[:axis], groups, shape[axis] // groups, *shape[axis + 1 :])
        permutation = (axis,) + tuple(
            a + 1 if a >= axis else a for a in stack_axes + fan_axes
        )
    batched = bool(stack_axes) or axis is not None
    return MatrixGeometry(
        fan_out=fan_out,
        fan_in=fan_in,
        matrix_count=matrix_count,
        groups=groups,
        group_axis=axis,
        permutation=permutation,
        permuted_shape=tuple(split_shape[a] for a in permutation),
        matrix_shape=(
            (matrix_count, fan_out, fan_in) if batched else (fan_out, fan_in)
        ),
    )


def effective_matrix_shape(
    shape: tuple[int, ...],
    fan_out_axes: Axes | None = None,
    fan_in_axes: Axes | None = None,
    conv_groups: int | None = None,
    group_axis: int | None = None,
) -> tuple[int, int]:
    """Return the per-matrix ``(fan_out, fan_in)`` Muon orthogonalizes."""
    geometry = matrix_geometry(
        shape, fan_out_axes, fan_in_axes, conv_groups, group_axis
    )
    return geometry.fan_out, geometry.fan_in


def effective_fan_in(
    shape: tuple[int, ...],
    fan_out_axes: Axes | None = None,
    fan_in_axes: Axes | None = None,
    conv_groups: int | None = None,
    group_axis: int | None = None,
) -> int:
    return effective_matrix_shape(
        shape, fan_out_axes, fan_in_axes, conv_groups, group_axis
    )[1]


def effective_fan_out(
    shape: tuple[int, ...],
    fan_out_axes: Axes | None = None,
    fan_in_axes: Axes | None = None,
    conv_groups: int | None = None,
    group_axis: int | None = None,
) -> int:
    return effective_matrix_shape(
        shape, fan_out_axes, fan_in_axes, conv_groups, group_axis
    )[0]


def update_scale(
    convention: LRConvention | str,
    *,
    fan_out: int,
    fan_in: int,
) -> float:
    """Return the multiplier :class:`LRConvention` applies to an update."""
    convention = LRConvention(convention)
    if convention == LRConvention.jordan:
        return sqrt(max(1.0, fan_out / fan_in))
    if convention == LRConvention.bernstein:
        return sqrt(fan_out / fan_in)
    return 0.2 * sqrt(max(fan_out, fan_in))


def _matrix_view(tensor: Tensor, geometry: MatrixGeometry) -> Tensor:
    """Interpret a parameter tensor as one matrix or a matrix stack."""
    if geometry.group_axis is not None:
        tensor = tensor.unflatten(geometry.group_axis, (geometry.groups, -1))
    return tensor.permute(geometry.permutation).reshape(geometry.matrix_shape)


def _tensor_view(
    matrix: Tensor,
    geometry: MatrixGeometry,
    shape: torch.Size,
) -> Tensor:
    """Invert :func:`_matrix_view` back to a tensor of ``shape``."""
    inverse = [0] * len(geometry.permutation)
    for position, axis in enumerate(geometry.permutation):
        inverse[axis] = position
    tensor = matrix.reshape(geometry.permuted_shape).permute(inverse)
    return tensor.reshape(shape)


def _momentum_direction(
    grad: Tensor,
    momentum_buffer: Tensor,
    *,
    momentum: float,
    nesterov: bool,
) -> Tensor:
    momentum_buffer.lerp_(grad, 1 - momentum)
    if nesterov:
        return torch.lerp(grad, momentum_buffer, momentum)
    return momentum_buffer


def _orthogonalize(
    direction: Tensor,
    *,
    ns_steps: int,
    geometry: MatrixGeometry,
) -> Tensor:
    matrix = _matrix_view(direction, geometry)
    update = zeropower_via_polar_express(matrix, steps=ns_steps)
    return _tensor_view(update, geometry, direction.shape)


def _orthogonalize_batch(
    directions: list[Tensor],
    *,
    ns_steps: int,
    geometry: MatrixGeometry,
) -> list[Tensor]:
    """Orthogonalize same-shaped parameter updates in one batched operation."""
    if not directions:
        return []
    if len(directions) == 1:
        return [
            _orthogonalize(directions[0], ns_steps=ns_steps, geometry=geometry)
        ]

    shape = directions[0].shape
    if any(direction.shape != shape for direction in directions[1:]):
        raise ValueError("Polar Express batches must contain equal-shaped matrices.")
    matrices = [_matrix_view(direction, geometry) for direction in directions]

    updates = zeropower_via_polar_express(torch.stack(matrices), steps=ns_steps)
    return [_tensor_view(update, geometry, shape) for update in updates]


def _normalize_per_neuron(
    update: Tensor,
    second_moment_buffer: Tensor,
    *,
    beta2: float,
    eps: float,
    geometry: MatrixGeometry,
) -> Tensor:
    matrix = _matrix_view(update, geometry)
    original_norm = matrix.norm(dim=(-2, -1), keepdim=True)
    neuron_second_moment = matrix.square().mean(dim=-1, keepdim=True)
    second_moment_buffer.lerp_(neuron_second_moment, 1 - beta2)

    matrix = matrix / (second_moment_buffer.sqrt() + eps)
    normalized_norm = matrix.norm(dim=(-2, -1), keepdim=True)
    matrix = matrix * (original_norm / (normalized_norm + eps))
    return _tensor_view(matrix, geometry, update.shape)


def muon_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    *,
    momentum: float = 0.95,
    ns_steps: int = 5,
    nesterov: bool = True,
    second_moment_buffer: Tensor | None = None,
    beta2: float = 0.95,
    eps: float = 1e-10,
    fan_out_axes: Axes | None = None,
    fan_in_axes: Axes | None = None,
    conv_groups: int | None = None,
    group_axis: int | None = None,
    lr_convention: LRConvention | str = LRConvention.jordan,
) -> Tensor:
    """Build a Muon or NorMuon update without modifying ``grad``.

    Supplying ``second_moment_buffer`` enables NorMuon's per-neuron
    normalization.  The :class:`LRConvention` shape scale is applied last.
    The optimizer classes use the same component operations, additionally
    batching the Polar Express portion when configured to do so.
    """
    direction = _momentum_direction(
        grad,
        momentum_buffer,
        momentum=momentum,
        nesterov=nesterov,
    )
    geometry = matrix_geometry(
        tuple(grad.shape), fan_out_axes, fan_in_axes, conv_groups, group_axis
    )
    update = _orthogonalize(direction, ns_steps=ns_steps, geometry=geometry)
    if second_moment_buffer is not None:
        update = _normalize_per_neuron(
            update,
            second_moment_buffer,
            beta2=beta2,
            eps=eps,
            geometry=geometry,
        )
    return update.mul_(
        update_scale(
            lr_convention, fan_out=geometry.fan_out, fan_in=geometry.fan_in
        )
    )


def _group_geometry(param: Tensor, group: dict[str, Any]) -> MatrixGeometry:
    return matrix_geometry(
        tuple(param.shape),
        group["fan_out_axes"],
        group["fan_in_axes"],
        group["conv_groups"],
        group["group_axis"],
    )


class _MuonBase(Optimizer):
    _normalize_neurons: bool

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        nesterov: bool,
        ns_steps: int,
        batch_parallel: bool,
        matrix_batch_size: int,
        matrix_batch_numel_threshold: int,
        fan_out_axes: Axes | None,
        fan_in_axes: Axes | None,
        conv_groups: int | None,
        group_axis: int | None,
        normalize_neurons: bool,
        lr_convention: LRConvention | str,
        beta2: float = 0.95,
        eps: float = 1e-10,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        try:
            self.lr_convention = LRConvention(lr_convention)
        except ValueError as error:
            raise ValueError(
                f"Invalid lr_convention {lr_convention!r}; expected one of "
                f"{[convention.value for convention in LRConvention]}."
            ) from error
        self._normalize_neurons = normalize_neurons
        self.process_group = process_group
        defaults: dict[str, Any] = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "batch_parallel": batch_parallel,
            "matrix_batch_size": matrix_batch_size,
            "matrix_batch_numel_threshold": matrix_batch_numel_threshold,
            "fan_out_axes": fan_out_axes,
            "fan_in_axes": fan_in_axes,
            "conv_groups": conv_groups,
            "group_axis": group_axis,
        }
        if normalize_neurons:
            defaults.update(beta2=beta2, eps=eps)
        super().__init__(params, defaults)
        for group in self.param_groups:
            self._validate_group(group)

    def _validate_group(self, group: dict[str, Any]) -> None:
        for key in ("fan_out_axes", "fan_in_axes"):
            if isinstance(group[key], int):
                group[key] = (group[key],)
            elif group[key] is not None:
                group[key] = tuple(group[key])
        if group["lr"] < 0:
            raise ValueError(f"Invalid learning rate: {group['lr']}.")
        if group["weight_decay"] < 0:
            raise ValueError(f"Invalid weight decay: {group['weight_decay']}.")
        if not 0 <= group["momentum"] < 1:
            raise ValueError(f"Invalid momentum: {group['momentum']}.")
        if not isinstance(group["nesterov"], bool):
            raise ValueError("nesterov must be a bool.")
        if (
            isinstance(group["ns_steps"], bool)
            or not isinstance(group["ns_steps"], int)
            or group["ns_steps"] < 1
        ):
            raise ValueError(f"ns_steps must be a positive int: {group['ns_steps']}.")
        if not isinstance(group["batch_parallel"], bool):
            raise ValueError("batch_parallel must be a bool.")
        if (
            isinstance(group["matrix_batch_size"], bool)
            or not isinstance(group["matrix_batch_size"], int)
            or group["matrix_batch_size"] < 1
        ):
            raise ValueError(
                "matrix_batch_size must be a positive int: "
                f"{group['matrix_batch_size']}."
            )
        if (
            isinstance(group["matrix_batch_numel_threshold"], bool)
            or not isinstance(group["matrix_batch_numel_threshold"], int)
            or group["matrix_batch_numel_threshold"] < 1
        ):
            raise ValueError(
                "matrix_batch_numel_threshold must be a positive int: "
                f"{group['matrix_batch_numel_threshold']}."
            )
        if self._normalize_neurons:
            if not 0 <= group["beta2"] < 1:
                raise ValueError(f"Invalid beta2: {group['beta2']}.")
            if group["eps"] < 0:
                raise ValueError(f"Invalid epsilon: {group['eps']}.")

        for param in group["params"]:
            if param.is_complex():
                raise ValueError("Muon does not support complex parameters.")
            _group_geometry(param, group)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        try:
            self._validate_group(self.param_groups[-1])
        except (TypeError, ValueError):
            self.param_groups.pop()
            raise

    def _distributed(self) -> bool:
        return (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(self.process_group) > 1
        )

    def _init_state(
        self,
        param: Tensor,
        group: dict[str, Any],
    ) -> dict[str, Any]:
        state = self.state[param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(param)
        if self._normalize_neurons and "second_moment_buffer" not in state:
            matrix = _matrix_view(param, _group_geometry(param, group))
            state["second_moment_buffer"] = torch.zeros_like(matrix[..., :1])
        return state

    def _init_group(
        self,
        group: dict[str, Any],
        params_with_grad: list[Tensor],
        momentum_buffers: list[Tensor],
        second_moment_buffers: list[Tensor],
    ) -> None:
        # PyTorch 2.13 Dynamo recognizes this private optimizer convention: it
        # runs initialization eagerly while tracing and registers persistent
        # state tensors with static addresses for CUDA graphs. Keep allocation
        # here, outside the captured update, so momentum survives graph replay.
        # This only prepares state; it never performs a hidden warmup update.
        for param in group["params"]:
            grad = param.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients.")
            state = self._init_state(param, group)
            # Dynamo maps these output lists back to the real state tensors.
            # Reading self.state in the traced update instead can retain a
            # stale dictionary view when a later group initializes its state.
            params_with_grad.append(param)
            momentum_buffers.append(state["momentum_buffer"])
            if self._normalize_neurons:
                second_moment_buffers.append(state["second_moment_buffer"])

    def _finish_update(
        self,
        param: Tensor,
        update: Tensor,
        group: dict[str, Any],
        second_moment_buffer: Tensor | None,
    ) -> Tensor:
        if not self._normalize_neurons:
            return update
        assert second_moment_buffer is not None
        return _normalize_per_neuron(
            update,
            second_moment_buffer,
            beta2=group["beta2"],
            eps=group["eps"],
            geometry=_group_geometry(param, group),
        )

    def _apply_update(
        self,
        param: Tensor,
        update: Tensor,
        group: dict[str, Any],
    ) -> None:
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        geometry = _group_geometry(param, group)
        scale = update_scale(
            self.lr_convention, fan_out=geometry.fan_out, fan_in=geometry.fan_in
        )
        # This intentionally follows AdamW: the decay coefficient is scaled by
        # the group's current, unscaled LR on every step, including after
        # scheduler edits.
        if weight_decay:
            param.mul_(1 - lr * weight_decay)
        param.add_(update, alpha=-lr * scale)

    @staticmethod
    def _batch_size_for_bucket(
        group: dict[str, Any],
        representative: Tensor,
    ) -> int:
        if (
            not group["batch_parallel"]
            or representative.numel() > group["matrix_batch_numel_threshold"]
        ):
            return 1
        return group["matrix_batch_size"]

    def _step_local_group(
        self,
        group: dict[str, Any],
        momentum_buffers: dict[Tensor, Tensor],
        second_moment_buffers: dict[Tensor, Tensor],
    ) -> None:
        buckets: dict[tuple[Any, ...], list[Tensor]] = defaultdict(list)
        for param in group["params"]:
            key = (tuple(param.shape), param.dtype, param.device)
            buckets[key].append(param)

        for params in buckets.values():
            batch_size = self._batch_size_for_bucket(group, params[0])
            active_params: list[Tensor] = []
            for param in params:
                grad = param.grad
                if grad is None:
                    # Match AdamW semantics: no update or decay without grad.
                    continue
                active_params.append(param)

            for start in range(0, len(active_params), batch_size):
                chunk = active_params[start : start + batch_size]
                directions: list[Tensor] = []
                for param in chunk:
                    directions.append(
                        _momentum_direction(
                            param.grad,
                            momentum_buffers[param],
                            momentum=group["momentum"],
                            nesterov=group["nesterov"],
                        )
                    )
                updates = _orthogonalize_batch(
                    directions,
                    ns_steps=group["ns_steps"],
                    geometry=_group_geometry(params[0], group),
                )
                for param, update in zip(chunk, updates, strict=True):
                    update = self._finish_update(
                        param, update, group, second_moment_buffers.get(param)
                    )
                    self._apply_update(param, update, group)

    def _step_distributed_group(
        self,
        group: dict[str, Any],
        momentum_buffers: dict[Tensor, Tensor],
        second_moment_buffers: dict[Tensor, Tensor],
    ) -> None:
        world_size = dist.get_world_size(self.process_group)
        rank = dist.get_rank(self.process_group)
        directions: dict[Tensor, Tensor] = {}

        # Momentum is cheap relative to Polar Express.  Advancing it on every
        # rank keeps optimizer state complete and checkpointable from rank zero.
        for param in group["params"]:
            grad = param.grad
            if grad is None:
                continue
            directions[param] = _momentum_direction(
                grad,
                momentum_buffers[param],
                momentum=group["momentum"],
                nesterov=group["nesterov"],
            )

        # Collectives require equal shape and dtype in each window.  Internal
        # bucketing preserves the user's param groups and their hyperparameters.
        buckets: dict[tuple[Any, ...], list[Tensor]] = defaultdict(list)
        for param in group["params"]:
            key = (tuple(param.shape), param.dtype, param.device)
            buckets[key].append(param)

        for params in buckets.values():
            per_rank_batch_size = self._batch_size_for_bucket(group, params[0])
            distributed_batch_size = world_size * per_rank_batch_size
            for start in range(0, len(params), distributed_batch_size):
                chunk = params[start : start + distributed_batch_size]
                slot_count = (len(chunk) + world_size - 1) // world_size
                assigned: list[tuple[int, Tensor]] = []
                for slot in range(slot_count):
                    index = slot * world_size + rank
                    if index < len(chunk) and chunk[index] in directions:
                        assigned.append((slot, chunk[index]))

                local_updates = torch.zeros(
                    (slot_count, *chunk[0].shape),
                    dtype=chunk[0].dtype,
                    device=chunk[0].device,
                )
                orthogonalized = _orthogonalize_batch(
                    [directions[param] for _, param in assigned],
                    ns_steps=group["ns_steps"],
                    geometry=_group_geometry(params[0], group),
                )
                for (slot, _), update in zip(
                    assigned, orthogonalized, strict=True
                ):
                    local_updates[slot].copy_(update)

                gathered = [
                    torch.empty_like(local_updates) for _ in range(world_size)
                ]
                dist.all_gather(gathered, local_updates, group=self.process_group)

                for index, param in enumerate(chunk):
                    if param not in directions:
                        continue
                    owner = index % world_size
                    slot = index // world_size
                    update = self._finish_update(
                        param, gathered[owner][slot], group,
                        second_moment_buffers.get(param),
                    )
                    self._apply_update(param, update, group)

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        distributed = self._distributed()
        for group in self.param_groups:
            params_with_grad: list[Tensor] = []
            momentum: list[Tensor] = []
            second_moments: list[Tensor] = []
            self._init_group(group, params_with_grad, momentum, second_moments)
            momentum_buffers = dict(zip(params_with_grad, momentum, strict=True))
            second_moment_buffers = (
                dict(zip(params_with_grad, second_moments, strict=True))
                if self._normalize_neurons else {}
            )
            if distributed:
                self._step_distributed_group(
                    group, momentum_buffers, second_moment_buffers
                )
            else:
                self._step_local_group(
                    group, momentum_buffers, second_moment_buffers
                )
        return loss


class Muon(_MuonBase):
    """Muon optimizer with Polar Express orthogonalization.

    ``lr_convention`` selects the shape-dependent update scale (see
    :class:`LRConvention`); ``lr`` is measured in that convention's units.
    Weight decay follows AdamW's decoupled ``1 - lr * weight_decay`` rule with
    the unscaled ``lr``.

    Same-shaped parameters are orthogonalized together by default.  Set
    ``batch_parallel=False`` to ablate batching; ``matrix_batch_size`` caps the
    number of small matrices in each Polar Express batch (per rank under DDP).
    Parameters larger than ``matrix_batch_numel_threshold`` elements always run
    singly to bound peak memory.
    ``fan_out_axes``, ``fan_in_axes``, ``conv_groups`` and ``group_axis``
    control how each parameter is interpreted as a matrix or matrix stack (see
    :func:`matrix_geometry`); with none set, parameters must be 2D
    ``(out, in)`` weights.
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 0.02,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        *,
        batch_parallel: bool = True,
        matrix_batch_size: int = _DEFAULT_MATRIX_BATCH_SIZE,
        matrix_batch_numel_threshold: int = _DEFAULT_BATCHED_MATRIX_NUMEL,
        fan_out_axes: Axes | None = None,
        fan_in_axes: Axes | None = None,
        conv_groups: int | None = None,
        group_axis: int | None = None,
        lr_convention: LRConvention | str = LRConvention.jordan,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            batch_parallel=batch_parallel,
            matrix_batch_size=matrix_batch_size,
            matrix_batch_numel_threshold=matrix_batch_numel_threshold,
            fan_out_axes=fan_out_axes,
            fan_in_axes=fan_in_axes,
            conv_groups=conv_groups,
            group_axis=group_axis,
            normalize_neurons=False,
            lr_convention=lr_convention,
            process_group=process_group,
        )


class NorMuon(_MuonBase):
    """Muon with norm-preserving per-neuron second-moment normalization.

    Polar Express batching and ``lr_convention`` have the same defaults and
    controls as :class:`Muon`. The convention's shape scale is applied after
    per-neuron normalization.
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 0.02,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eps: float = 1e-10,
        nesterov: bool = True,
        ns_steps: int = 5,
        *,
        batch_parallel: bool = True,
        matrix_batch_size: int = _DEFAULT_MATRIX_BATCH_SIZE,
        matrix_batch_numel_threshold: int = _DEFAULT_BATCHED_MATRIX_NUMEL,
        fan_out_axes: Axes | None = None,
        fan_in_axes: Axes | None = None,
        conv_groups: int | None = None,
        group_axis: int | None = None,
        lr_convention: LRConvention | str = LRConvention.jordan,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            batch_parallel=batch_parallel,
            matrix_batch_size=matrix_batch_size,
            matrix_batch_numel_threshold=matrix_batch_numel_threshold,
            fan_out_axes=fan_out_axes,
            fan_in_axes=fan_in_axes,
            conv_groups=conv_groups,
            group_axis=group_axis,
            normalize_neurons=True,
            lr_convention=lr_convention,
            beta2=beta2,
            eps=eps,
            process_group=process_group,
        )
