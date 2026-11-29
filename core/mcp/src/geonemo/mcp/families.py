# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tool families that optional parts add to the MCP server (design rule R4).

A family module has ``ORDER`` (its place among the server's tools: below 50 registers
before the toolkit's tools, otherwise after), ``TOOL_NAMES``, ``attach(client)``, which adds
the API area client its tools call, and ``register(context)``. It may also have
``EXECUTION_TOOL_NAMES`` (tools that durable executions use), ``register_resources``,
``SKILLS`` (the skills it comes with, in every skills catalog) and ``EXECUTION_SKILLS``
(those only in the complete catalog, ``catalog.py``). The families live in the parts that
own them (#99). The server loads the default families by module name and skips a missing
one, so the toolkit's tools and skills work without them.
"""

from __future__ import annotations

import importlib
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from functools import cache
from types import ModuleType
from typing import Annotated, Any

from pydantic import Field

# Every family that ships in this repository: the reference orchestration's agent task
# tools and the maritime pack's vessel tools.
DEFAULT_FAMILIES = (
    "geonemo.reference.orchestration.agent_service.mcp.agent_tools",
    "geonemo.packs.maritime.mcp.vessel_tools",
)
# The toolkit's own tools sit at this position.
TOOLKIT_ORDER = 50

Identifier = Annotated[str, Field(min_length=1, max_length=4096)]
IdempotencyKey = Annotated[str, Field(min_length=1, max_length=256)]
ResultLimit = Annotated[int, Field(ge=1, le=1000)]


@dataclass(frozen=True)
class ToolContext:
    """What a family's ``register`` gets from the server."""

    server: Any
    scope: Any
    factory: Callable[[], Any]
    render_factory: Callable[[], Any]
    invoke: Callable[[Callable[[], Any], Callable[[Any], Any]], Awaitable[Any]]
    task_headers: dict[str, str]
    annotations: dict[str, Any]
    require_tool: Callable[[Any, str], None]
    require_collection: Callable[[Any, str], None]


def _missing(error: ModuleNotFoundError, name: str) -> bool:
    return error.name is not None and (name == error.name or name.startswith(error.name + "."))


@cache
def load_families(names: tuple[str, ...] = DEFAULT_FAMILIES) -> tuple[ModuleType, ...]:
    """The family modules that are installed, in ``ORDER``."""
    found = []
    for name in names:
        try:
            found.append(importlib.import_module(name))
        except ModuleNotFoundError as exc:
            if not _missing(exc, name):
                raise
    return tuple(sorted(found, key=lambda module: module.ORDER))


def tool_names(families: Iterable[ModuleType], attribute: str = "TOOL_NAMES") -> frozenset[str]:
    """The families' tools, or with ``attribute="EXECUTION_TOOL_NAMES"`` their execution tools.

    The same union reads the families' ``SKILLS`` and ``EXECUTION_SKILLS``.
    """
    return frozenset().union(*(getattr(family, attribute, frozenset()) for family in families))


__all__ = [
    "DEFAULT_FAMILIES",
    "TOOLKIT_ORDER",
    "IdempotencyKey",
    "Identifier",
    "ResultLimit",
    "ToolContext",
    "load_families",
    "tool_names",
]
