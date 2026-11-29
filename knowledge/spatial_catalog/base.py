# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spatial catalog contracts and shared record types."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from .types import FacetValue, SearchHit


def validate_factual_fields(fields) -> None:
    if any(field in {"vector_status", "metadata.vector_status"} for field in fields):
        raise ValueError("vector_status is retired; use shared retrieval coverage")


if TYPE_CHECKING:
    from .snapshot import SnapshotManifest, SnapshotRequest, SnapshotWorkspace


FACTUAL_FIELDS = frozenset(
    {
        "source_locator",
        "source_checksum",
        "footprint",
        "acquired_start",
        "acquired_end",
        "scene_id",
        "platform",
        "sensor",
        "modality",
        "product",
        "geometry_basis",
        "horizontal_accuracy_m",
        "quality_flags",
        "metadata",
    }
)
DERIVED_FIELDS = frozenset(
    {
        "coverage_r5",
        "coverage_r5_cells",
        "coverage_cells",
        "h3_memberships",
        "overlap_count",
        "rank",
        "proof_state",
    }
)


@dataclass
class SpatialRecord:
    """One heterogeneous factual catalog record.

    ``payload`` is retained as the source-compatible metadata envelope. New
    callers should use the explicit factual fields where available.
    """

    source_id: str
    collection: str
    payload: dict[str, Any] = field(default_factory=dict)
    footprint: dict[str, Any] | None = None
    geometry_basis: str = "bbox_fallback"
    horizontal_accuracy_m: float | None = None
    source_locator: str | None = None
    source_checksum: str | None = None
    acquired_start: datetime | None = None
    acquired_end: datetime | None = None
    scene_id: str | None = None
    platform: str | None = None
    sensor: str | None = None
    modality: str | None = None
    product: str | None = None
    quality_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.collection or not self.source_id:
            raise ValueError("collection and source_id are required")
        if self.horizontal_accuracy_m is not None and (
            not math.isfinite(self.horizontal_accuracy_m) or self.horizontal_accuracy_m < 0
        ):
            raise ValueError("horizontal_accuracy_m must be finite and non-negative")


@dataclass(frozen=True)
class SpatialPatch:
    """Presence-aware factual update.

    A field is changed only when it appears in ``present``. Including a field
    with a ``None`` value intentionally clears that fact.
    """

    collection: str
    source_id: str
    values: dict[str, Any]
    present: frozenset[str]

    def __post_init__(self) -> None:
        if not self.collection or not self.source_id:
            raise ValueError("collection and source_id are required")
        unknown = self.present - FACTUAL_FIELDS
        if unknown:
            raise ValueError(f"unsupported or derived patch fields: {sorted(unknown)}")
        missing = self.present - self.values.keys()
        if missing:
            raise ValueError(f"present fields require values: {sorted(missing)}")
        forbidden = self.present & DERIVED_FIELDS
        if forbidden:
            raise ValueError(f"derived fields cannot be patched: {sorted(forbidden)}")


@dataclass(frozen=True)
class SpatialQuery:
    """Backend-neutral query whose geometries remain transient parameters."""

    source_ids: tuple[str, ...] = ()
    require_fields: tuple[str, ...] = ()
    aoi: dict[str, Any] | None = None
    spatial_relation: Literal["intersects", "within", "contains"] = "intersects"
    acquired_start: datetime | None = None
    acquired_end: datetime | None = None
    facets: dict[str, str] = field(default_factory=dict)
    distance_from: dict[str, Any] | None = None
    distance_m: float | None = None
    nearest_to: dict[str, Any] | None = None
    limit: int = 100
    filename: str | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= 5000:
            raise ValueError("query limit must be between 1 and 5000")
        if self.distance_m is not None and self.distance_m < 0:
            raise ValueError("distance_m must be non-negative")
        if (self.distance_from is None) != (self.distance_m is None):
            raise ValueError("distance_from and distance_m must be supplied together")


@runtime_checkable
class SpatialCatalog(Protocol):
    collection: str

    def ensure_schema(self) -> None: ...

    def ping(self) -> bool: ...

    def upsert_many(self, records: list[SpatialRecord]) -> int: ...

    def replace_many(self, records: list[SpatialRecord]) -> int: ...

    def patch_many(self, patches: list[SpatialPatch]) -> int: ...

    def query_records(self, query: SpatialQuery) -> list[SearchHit]: ...

    def export_snapshot(
        self,
        request: SnapshotRequest,
        workspace: SnapshotWorkspace,
    ) -> SnapshotManifest: ...

    def count(self, flt: dict[str, Any] | None = None) -> int: ...

    def collection_counts(self, *, limit: int = 64, after: str = "") -> dict[str, int]: ...

    def statistics(self) -> dict[str, Any]: ...

    def facet(
        self,
        field: str,
        *,
        flt: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[FacetValue]: ...

    def scroll(
        self,
        *,
        limit: int = 100,
        offset: Any = None,
        flt: dict[str, Any] | None = None,
        order_by: str | None = None,
        descending: bool = False,
    ) -> tuple[list[SearchHit], Any]: ...

    def get_records(self, source_ids: list[str]) -> list[SearchHit]: ...

    def filter_source_ids(
        self,
        source_ids: list[str],
        flt: dict[str, Any] | None = None,
    ) -> set[str]: ...

    def refresh_coverage(self, *, resolution: int = 5) -> int: ...

    def coverage_candidates(
        self,
        *,
        resolution: int = 5,
        limit: int = 20,
        flt: dict[str, Any] | None = None,
    ) -> list[FacetValue]: ...

    def records_for_cell(
        self,
        cell: str,
        *,
        flt: dict[str, Any] | None = None,
        limit: int = 5000,
    ) -> tuple[list[SearchHit], bool]: ...
