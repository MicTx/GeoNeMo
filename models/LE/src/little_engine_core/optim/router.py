# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose independently implemented optimizers behind one Optimizer API."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer

type OptimizerClass = type[Optimizer]

_ROUTER_CHILD_INDEX = "_optimizer_router_child_index"


class _CombinedOptimizerState(MutableMapping[Any, Any]):
    """Live combined view that preserves each child's defaultdict semantics."""

    def __init__(self, optimizers: tuple[Optimizer, ...]) -> None:
        self._states = [optimizer.state for optimizer in optimizers]
        self._owners = {
            id(param): index
            for index, optimizer in enumerate(optimizers)
            for group in optimizer.param_groups
            for param in group["params"]
        }

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, Tensor) and (owner := self._owners.get(id(key))) is not None:
            return self._states[owner][key]
        for state in self._states:
            if key in state:
                return state[key]
        raise KeyError(key)

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, Tensor) and (owner := self._owners.get(id(key))) is not None:
            self._states[owner][key] = value
            return
        for state in self._states:
            if key in state:
                state[key] = value
                return
        self._states[0][key] = value

    def __delitem__(self, key: Any) -> None:
        if isinstance(key, Tensor) and (owner := self._owners.get(id(key))) is not None:
            del self._states[owner][key]
            return
        for state in self._states:
            if key in state:
                del state[key]
                return
        raise KeyError(key)

    def __iter__(self) -> Iterator[Any]:
        seen: set[Any] = set()
        for state in self._states:
            for key in state:
                if key not in seen:
                    seen.add(key)
                    yield key

    def __len__(self) -> int:
        return sum(1 for _ in self)


class OptimizerRouter(Optimizer):
    """Route parameter groups to child optimizer classes.

    Each input group must contain ``"optimizer"``, whose value is an
    :class:`Optimizer` subclass.  The routing key is consumed before child
    construction.  Child parameter groups are exposed directly through this
    optimizer, so schedulers and framework integrations see one conventional
    optimizer with one flat list of groups.

    This wrapper is intended for first-order optimizers whose optional closure
    is evaluated once.  Optimizers such as LBFGS that require repeated closure
    evaluation are not suitable children.
    """

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        *,
        optimizer_key: str = "optimizer",
        optimizer_kwargs: Mapping[
            OptimizerClass,
            Mapping[str, Any],
        ]
        | None = None,
    ) -> None:
        groups = list(param_groups)
        if not groups:
            raise ValueError("OptimizerRouter requires at least one parameter group.")

        kwargs_by_class = optimizer_kwargs or {}
        routed: dict[OptimizerClass, list[tuple[int, dict[str, Any]]]] = {}
        for index, source_group in enumerate(groups):
            if optimizer_key not in source_group:
                raise ValueError(
                    f"Parameter group {index} is missing routing key "
                    f"{optimizer_key!r}."
                )
            optimizer_cls = source_group[optimizer_key]
            if not (
                isinstance(optimizer_cls, type)
                and issubclass(optimizer_cls, Optimizer)
            ):
                raise TypeError(
                    f"Parameter group {index} has invalid optimizer class "
                    f"{optimizer_cls!r}."
                )
            if _ROUTER_CHILD_INDEX in source_group:
                raise ValueError(
                    f"Parameter group key {_ROUTER_CHILD_INDEX!r} is reserved."
                )

            child_group = {
                key: value
                for key, value in source_group.items()
                if key != optimizer_key
            }
            params = child_group.get("params")
            if params is None:
                raise ValueError(f"Parameter group {index} is missing 'params'.")
            child_group["params"] = (
                [params] if isinstance(params, Tensor) else list(params)
            )
            routed.setdefault(optimizer_cls, []).append((index, child_group))

        children: list[Optimizer] = []
        ordered_groups: list[dict[str, Any] | None] = [None] * len(groups)
        for child_index, (optimizer_cls, indexed_groups) in enumerate(
            routed.items()
        ):
            child = optimizer_cls(
                [group for _, group in indexed_groups],
                **dict(kwargs_by_class.get(optimizer_cls, {})),
            )
            if len(child.param_groups) != len(indexed_groups):
                raise RuntimeError(
                    f"{optimizer_cls.__name__} changed the number of parameter "
                    "groups during construction; OptimizerRouter requires a "
                    "one-to-one group mapping."
                )
            for (original_index, _), child_group in zip(
                indexed_groups,
                child.param_groups,
                strict=True,
            ):
                child_group[_ROUTER_CHILD_INDEX] = child_index
                ordered_groups[original_index] = child_group
            children.append(child)

        concrete_groups = [
            group for group in ordered_groups if group is not None
        ]
        self._initializing_base = True
        try:
            # Initialize Optimizer's hook machinery and validate that parameters
            # do not occur in more than one routed group.  These copied groups
            # are replaced immediately below by the children's group objects.
            super().__init__(concrete_groups, defaults={})
        finally:
            self._initializing_base = False

        self._optimizers = tuple(children)
        self.param_groups = concrete_groups
        self.state = _CombinedOptimizerState(self._optimizers)

    @property
    def optimizers(self) -> tuple[Optimizer, ...]:
        """The child optimizers in first-appearance order."""
        return self._optimizers

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if getattr(self, "_initializing_base", False):
            super().add_param_group(param_group)
            return
        raise RuntimeError(
            "OptimizerRouter does not support adding parameter groups after "
            "construction; rebuild the router with the complete group list."
        )

    def _rebind_children_after_load(self) -> None:
        loaded_state = self.state
        groups_by_child: list[list[dict[str, Any]]] = [
            [] for _ in self._optimizers
        ]
        for group in self.param_groups:
            child_index = group.get(_ROUTER_CHILD_INDEX)
            if (
                isinstance(child_index, bool)
                or not isinstance(child_index, int)
                or not 0 <= child_index < len(self._optimizers)
            ):
                raise ValueError(
                    "Loaded OptimizerRouter state has an invalid child index."
                )
            groups_by_child[child_index].append(group)

        for child, child_groups in zip(
            self._optimizers,
            groups_by_child,
            strict=True,
        ):
            child_state: defaultdict[Tensor, dict[Any, Any]] = defaultdict(dict)
            for group in child_groups:
                for param in group["params"]:
                    if param in loaded_state:
                        child_state[param] = loaded_state[param]
            child.__setstate__(
                {
                    "state": child_state,
                    "param_groups": child_groups,
                }
            )

        self.state = _CombinedOptimizerState(self._optimizers)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._rebind_children_after_load()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self._optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(
        self,
        closure: Callable[[], Tensor] | None = None,
    ) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self._optimizers:
            optimizer.step()
        return loss


__all__ = ["OptimizerRouter"]
