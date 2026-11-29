# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded authoritative membership selection, independent of encoding availability."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .contracts import RetrievalError
from .retrieval import Filter


@dataclass(frozen=True)
class SourceSelection:
    authority: str
    scope: str
    filters: tuple[Filter, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "filters", tuple(self.filters))
        if (
            self.authority not in {"catalog", "gkb"}
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", self.scope)
            or len(self.filters) > 32
            or any(not isinstance(value, Filter) for value in self.filters)
        ):
            raise ValueError("invalid source selection")

    def matches(self, source):
        if source.authority != self.authority:
            return False
        metadata = json.loads(source.metadata_json)
        if self.authority == "catalog":
            selected = json.loads(source.source_id)[0] == self.scope
        else:
            selected = metadata.get("project_id", "default") == self.scope
        return selected and all(value.matches(source) for value in self.filters)


def source_page(selection, identifiers, *, resolve, limit):
    """Resolve only the bounded scan page; advance past unavailable source IDs."""
    if not 1 <= limit <= 256 or len(identifiers) > limit:
        raise ValueError("source scan exceeds page budget")
    sources, unavailable = [], 0
    for identifier in identifiers:
        try:
            source = resolve(identifier)
        except RetrievalError as error:
            if error.code not in {
                "SOURCE_UNAVAILABLE",
                "UNVERIFIED_SOURCE",
                "INCOMPATIBLE_RECIPE",
                "INVALID_SOURCE",
                "BUDGET_EXHAUSTED",
            }:
                raise
            unavailable += 1
            continue
        if selection.matches(source):
            sources.append(source)
    return {
        "sources": tuple(sources),
        "next_after": identifiers[-1] if len(identifiers) == limit else None,
        "unavailable": unavailable,
    }
