# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, inventory-exact planning for Sentinel collection requests."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from .request import (
    GeodesicOverlap,
    ResolvedTimeRange,
    SentinelRequestV1,
    geodesic_overlap,
    normalize_geometry,
)

PLAN_SCHEMA = "geonemo-sentinel-plan/v1"


def _utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a UTC offset")
    return value.astimezone(UTC)


class AssetInventory(BaseModel):
    """One provider object whose exact transfer size is known."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=4096)
    href: str = Field(min_length=1, max_length=16_384)
    size_bytes: int = Field(ge=0)
    checksum: str | None = Field(default=None, max_length=1024)
    checksum_algorithm: str | None = Field(default=None, max_length=64)
    media_type: str | None = Field(default=None, max_length=512)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("key", "href")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("asset inventory text must not be blank")
        return value

    @property
    def relative_path(self) -> str:
        """Compatibility name used by the transfer layer."""

        return self.key


class DiscoveryItem(BaseModel):
    """Provider-neutral source item with a complete object inventory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_item_id: str = Field(min_length=1, max_length=4096)
    provider_collection: str = Field(min_length=1, max_length=1024)
    mission: Literal["sentinel-1", "sentinel-2"]
    acquisition_start: datetime
    acquisition_end: datetime
    footprint: dict[str, Any]
    assets: tuple[AssetInventory, ...] = Field(min_length=1)
    provider: str = Field(default="cdse", min_length=1, max_length=128)
    datatake_id: str | None = Field(default=None, max_length=1024)
    platform: str | None = Field(default=None, max_length=256)
    absolute_orbit: int | None = Field(default=None, ge=0)
    product_name: str | None = Field(default=None, max_length=4096)
    product_type: str | None = Field(default=None, max_length=512)
    polarizations: tuple[str, ...] = ()
    orbit_state: str | None = Field(default=None, max_length=64)
    cloud_cover_pct: float | None = Field(default=None, ge=0, le=100)
    published_at: datetime | None = None
    modified_at: datetime | None = None
    properties: dict[str, Any] = Field(default_factory=dict)

    @field_validator("mission", mode="before")
    @classmethod
    def _mission(cls, value: Any) -> str:
        normalized = str(value).strip().lower().replace("_", "-")
        aliases = {"s1": "sentinel-1", "s2": "sentinel-2"}
        return aliases.get(normalized, normalized)

    @field_validator("acquisition_start", "acquisition_end", "published_at", "modified_at")
    @classmethod
    def _timestamps(
        cls,
        value: datetime | None,
        info: ValidationInfo,
    ) -> datetime | None:
        return _utc(value, field_name=info.field_name) if value is not None else None

    @field_validator("footprint")
    @classmethod
    def _footprint(cls, value: dict[str, Any]) -> dict[str, Any]:
        return normalize_geometry(value)

    @field_validator("polarizations")
    @classmethod
    def _polarizations(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        result: list[str] = []
        for raw in value:
            item = raw.strip().upper()
            if not item:
                raise ValueError("polarizations must not contain blank values")
            if item not in result:
                result.append(item)
        return tuple(result)

    @field_validator("orbit_state")
    @classmethod
    def _orbit_state(cls, value: str | None) -> str | None:
        return value.strip().lower() if value is not None else None

    @model_validator(mode="after")
    def _complete_inventory(self) -> DiscoveryItem:
        if self.acquisition_end < self.acquisition_start:
            raise ValueError("acquisition_end must not precede acquisition_start")
        keys = [asset.key for asset in self.assets]
        if len(keys) != len(set(keys)):
            raise ValueError("asset keys must be unique within a provider item")
        if self.datatake_id is not None and not self.datatake_id.strip():
            raise ValueError("datatake_id must not be blank")
        return self

    @property
    def identity(self) -> str:
        return json.dumps(
            [self.provider, self.provider_collection, self.provider_item_id],
            separators=(",", ":"),
            ensure_ascii=False,
        )

    @property
    def size_bytes(self) -> int:
        return sum(asset.size_bytes for asset in self.assets)

    @property
    def objects(self) -> tuple[AssetInventory, ...]:
        """Expose the exact asset inventory to the transfer layer."""

        return self.assets

    @property
    def acquired_at(self) -> datetime:
        return self.acquisition_start

    @property
    def name(self) -> str:
        return self.product_name or self.provider_item_id


@runtime_checkable
class InventoryProvider(Protocol):
    """Small adapter seam between provider discovery and pure planning."""

    def discover(
        self,
        request: SentinelRequestV1,
        time_range: ResolvedTimeRange,
    ) -> Iterable[DiscoveryItem | Mapping[str, Any]]: ...


class ItemOverlap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_item_id: str
    provider_collection: str
    intersection_area_m2: float = Field(ge=0)
    provider_area_m2: float = Field(gt=0)
    provider_overlap_pct: float = Field(ge=0, le=100)


class AcquisitionGroup(BaseModel):
    """Atomic storage-selection unit, normally one provider datatake."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_id: str
    grouping: Literal["datatake", "fallback"]
    provider_collection: str
    datatake_id: str | None = None
    items: tuple[DiscoveryItem, ...] = Field(min_length=1)
    overlaps: tuple[ItemOverlap, ...] = Field(min_length=1)
    newest_acquisition: datetime
    item_count: int = Field(ge=1)
    asset_count: int = Field(ge=1)
    size_bytes: int = Field(ge=0)

    @field_validator("newest_acquisition")
    @classmethod
    def _newest_utc(cls, value: datetime) -> datetime:
        return _utc(value, field_name="newest_acquisition")

    @model_validator(mode="after")
    def _totals_match(self) -> AcquisitionGroup:
        if self.item_count != len(self.items):
            raise ValueError("group item_count does not match its inventory")
        if self.asset_count != sum(len(item.assets) for item in self.items):
            raise ValueError("group asset_count does not match its inventory")
        if self.size_bytes != sum(item.size_bytes for item in self.items):
            raise ValueError("group size_bytes does not match its inventory")
        if len(self.overlaps) != len(self.items):
            raise ValueError("every grouped item requires overlap metrics")
        return self

    @property
    def assets(self) -> tuple[AssetInventory, ...]:
        return tuple(asset for item in self.items for asset in item.assets)

    @property
    def selected_items(self) -> tuple[DiscoveryItem, ...]:
        return self.items


class RejectedGroup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group: AcquisitionGroup
    reasons: tuple[str, ...] = Field(min_length=1)

    @property
    def reason(self) -> str:
        return self.reasons[0]


class PlanTotals(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group_count: int = Field(ge=0)
    item_count: int = Field(ge=0)
    asset_count: int = Field(ge=0)
    byte_count: int = Field(ge=0)

    @property
    def groups(self) -> int:
        return self.group_count

    @property
    def items(self) -> int:
        return self.item_count

    @property
    def assets(self) -> int:
        return self.asset_count

    @property
    def bytes(self) -> int:
        return self.byte_count


class PlanResult(BaseModel):
    """Deterministic complete-group prefix and complete rejection inventory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[PLAN_SCHEMA] = Field(default=PLAN_SCHEMA, alias="schema")
    collection_id: str
    request_sha256: str
    time_range: ResolvedTimeRange
    resolved_as_of: datetime | None = None
    selected_groups: tuple[AcquisitionGroup, ...] = ()
    rejected_groups: tuple[RejectedGroup, ...] = ()
    selected_totals: PlanTotals
    rejected_totals: PlanTotals
    discovered_totals: PlanTotals
    overflow_group_id: str | None = None

    @field_validator("resolved_as_of")
    @classmethod
    def _as_of_utc(cls, value: datetime | None) -> datetime | None:
        return _utc(value, field_name="resolved_as_of") if value is not None else None

    @model_validator(mode="after")
    def _totals_balance(self) -> PlanResult:
        selected = _totals(self.selected_groups)
        rejected = _totals(tuple(item.group for item in self.rejected_groups))
        if selected != self.selected_totals or rejected != self.rejected_totals:
            raise ValueError("plan totals do not match group inventories")
        if self.discovered_totals != PlanTotals(
            group_count=selected.group_count + rejected.group_count,
            item_count=selected.item_count + rejected.item_count,
            asset_count=selected.asset_count + rejected.asset_count,
            byte_count=selected.byte_count + rejected.byte_count,
        ):
            raise ValueError("discovered totals do not balance selected and rejected totals")
        return self

    @property
    def selected_items(self) -> tuple[DiscoveryItem, ...]:
        return tuple(item for group in self.selected_groups for item in group.items)

    @property
    def rejected_items(self) -> tuple[DiscoveryItem, ...]:
        return tuple(item for rejected in self.rejected_groups for item in rejected.group.items)

    @property
    def selected_assets(self) -> tuple[AssetInventory, ...]:
        return tuple(asset for item in self.selected_items for asset in item.assets)

    @property
    def rejected_assets(self) -> tuple[AssetInventory, ...]:
        return tuple(asset for item in self.rejected_items for asset in item.assets)


def _totals(groups: tuple[AcquisitionGroup, ...]) -> PlanTotals:
    return PlanTotals(
        group_count=len(groups),
        item_count=sum(group.item_count for group in groups),
        asset_count=sum(group.asset_count for group in groups),
        byte_count=sum(group.size_bytes for group in groups),
    )


def _datatake_id(item: DiscoveryItem) -> str | None:
    if item.datatake_id:
        return item.datatake_id.strip()
    for key in (
        "s1:datatake_id",
        "s2:datatake_id",
        "datatake_id",
        "datatakeIdentifier",
        "DatatakeIdentifier",
    ):
        value = item.properties.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _property_text(item: DiscoveryItem, field_name: str) -> str | None:
    value = item.properties.get(field_name)
    return str(value).strip() if value is not None and str(value).strip() else None


def _group_key(item: DiscoveryItem) -> tuple[str, ...]:
    datatake_id = _datatake_id(item)
    if datatake_id is not None:
        return (item.provider, item.provider_collection, "datatake", datatake_id)
    platform = item.platform or _property_text(item, "platform")
    if item.mission == "sentinel-1":
        orbit = item.absolute_orbit
        if orbit is None:
            raw_orbit = item.properties.get("sat:absolute_orbit")
            try:
                orbit = int(raw_orbit) if raw_orbit is not None else None
            except (TypeError, ValueError):
                orbit = None
        orbit_state = item.orbit_state or _property_text(item, "sat:orbit_state")
        if not platform or orbit is None or not orbit_state:
            raise ValueError(
                "Sentinel-1 items without a datatake require platform, absolute orbit, "
                "and orbit direction"
            )
        return (
            item.provider,
            item.provider_collection,
            "fallback",
            "sentinel-1",
            platform,
            str(orbit),
            orbit_state.lower(),
        )
    if not platform:
        raise ValueError("Sentinel-2 items without a datatake require platform")
    return (
        item.provider,
        item.provider_collection,
        "fallback",
        "sentinel-2",
        platform,
        item.acquisition_start.isoformat(timespec="microseconds"),
    )


def _group_id(key: tuple[str, ...]) -> str:
    return json.dumps(list(key), separators=(",", ":"), ensure_ascii=False)


def _item_reasons(
    request: SentinelRequestV1,
    time_range: ResolvedTimeRange,
    item: DiscoveryItem,
    overlap: GeodesicOverlap,
) -> tuple[str, ...]:
    reasons: list[str] = []
    # STAC items commonly represent an instant with equal start/end. Such an
    # instant at the inclusive lower bound is inside the half-open request.
    instant = item.acquisition_start == item.acquisition_end
    intersects_time = item.acquisition_start < time_range.end and (
        item.acquisition_end > time_range.start
        or (instant and item.acquisition_start >= time_range.start)
    )
    if not intersects_time:
        reasons.append("outside_time_range")
    if overlap.intersection_area_m2 <= 0 or (
        overlap.provider_overlap_pct < request.aoi.minimum_product_overlap_pct
    ):
        reasons.append("minimum_product_overlap")

    if item.mission == "sentinel-1":
        mission = request.missions.sentinel_1
        if not mission.enabled:
            reasons.append("mission_disabled")
        if mission.product_types and item.product_type not in mission.product_types:
            reasons.append("product_type")
        requested_polarizations = set(mission.polarizations)
        if requested_polarizations and not requested_polarizations.issubset(
            set(item.polarizations)
        ):
            reasons.append("polarizations")
        if mission.orbit_states and item.orbit_state not in mission.orbit_states:
            reasons.append("orbit_state")
    else:
        mission = request.missions.sentinel_2
        if not mission.enabled:
            reasons.append("mission_disabled")
        if mission.max_cloud_cover_pct is not None and (
            item.cloud_cover_pct is None or item.cloud_cover_pct > mission.max_cloud_cover_pct
        ):
            reasons.append("cloud_cover")
    return tuple(reasons)


def _as_group(
    key: tuple[str, ...],
    values: list[tuple[DiscoveryItem, GeodesicOverlap]],
) -> AcquisitionGroup:
    ordered = sorted(
        values,
        key=lambda value: (
            -value[0].acquisition_start.timestamp(),
            value[0].provider_item_id,
        ),
    )
    items = tuple(value[0] for value in ordered)
    overlaps = tuple(
        ItemOverlap(
            provider_item_id=item.provider_item_id,
            provider_collection=item.provider_collection,
            intersection_area_m2=overlap.intersection_area_m2,
            provider_area_m2=overlap.provider_area_m2,
            provider_overlap_pct=overlap.provider_overlap_pct,
        )
        for item, overlap in ordered
    )
    return AcquisitionGroup(
        group_id=_group_id(key),
        grouping="datatake" if key[2] == "datatake" else "fallback",
        provider_collection=key[1],
        datatake_id=key[3] if key[2] == "datatake" else None,
        items=items,
        overlaps=overlaps,
        newest_acquisition=max(item.acquisition_start for item in items),
        item_count=len(items),
        asset_count=sum(len(item.assets) for item in items),
        size_bytes=sum(item.size_bytes for item in items),
    )


def _inventory_items(
    source: InventoryProvider | Iterable[DiscoveryItem | Mapping[str, Any]],
    request: SentinelRequestV1,
    time_range: ResolvedTimeRange,
) -> tuple[DiscoveryItem, ...]:
    if isinstance(source, InventoryProvider):
        raw_items = source.discover(request, time_range)
    else:
        raw_items = source
    items = tuple(
        item if isinstance(item, DiscoveryItem) else DiscoveryItem.model_validate(item)
        for item in raw_items
    )
    identities = [item.identity for item in items]
    if len(identities) != len(set(identities)):
        raise ValueError("provider discovery returned duplicate item identities")
    return items


def plan_collection(
    request: SentinelRequestV1,
    source: InventoryProvider | Iterable[DiscoveryItem | Mapping[str, Any]],
    *,
    as_of: datetime | None = None,
) -> PlanResult:
    """Build the newest-first strict prefix of complete acquisition groups.

    At the first group that would exceed ``storage.maximum``, that complete
    group and every older group are rejected. The planner never skips the
    overflowing group to fill the remaining capacity with smaller old data.
    """

    time_range = request.resolve_time(as_of=as_of)
    items = _inventory_items(source, request, time_range)
    grouped: dict[tuple[str, ...], list[tuple[DiscoveryItem, GeodesicOverlap]]] = defaultdict(list)
    item_reasons: dict[str, tuple[str, ...]] = {}
    for item in items:
        overlap = geodesic_overlap(request.aoi.resolved_geometry, item.footprint)
        grouped[_group_key(item)].append((item, overlap))
        reasons = _item_reasons(request, time_range, item, overlap)
        if reasons:
            item_reasons[item.identity] = reasons

    groups = tuple(_as_group(key, values) for key, values in grouped.items())
    groups = tuple(
        sorted(
            groups,
            key=lambda group: (
                -group.newest_acquisition.timestamp(),
                group.provider_collection,
                group.group_id,
            ),
        )
    )
    selected: list[AcquisitionGroup] = []
    rejected: list[RejectedGroup] = []
    eligible: list[AcquisitionGroup] = []
    for group in groups:
        reasons = tuple(
            dict.fromkeys(
                reason for item in group.items for reason in item_reasons.get(item.identity, ())
            )
        )
        if reasons:
            rejected.append(RejectedGroup(group=group, reasons=reasons))
        else:
            eligible.append(group)

    maximum = request.storage.maximum
    used = 0
    overflow_group_id: str | None = None
    for group in eligible:
        if overflow_group_id is not None:
            rejected.append(RejectedGroup(group=group, reasons=("storage_prefix_stopped",)))
            continue
        if maximum is not None and used + group.size_bytes > maximum:
            overflow_group_id = group.group_id
            rejected.append(RejectedGroup(group=group, reasons=("storage_maximum_exceeded",)))
            continue
        selected.append(group)
        used += group.size_bytes

    # Selected and rejected inventories are independently deterministic. Keep
    # rejection ordering aligned with the same global newest-first ordering.
    order = {group.group_id: index for index, group in enumerate(groups)}
    rejected.sort(key=lambda item: order[item.group.group_id])
    selected_groups = tuple(selected)
    rejected_groups = tuple(rejected)
    selected_totals = _totals(selected_groups)
    rejected_totals = _totals(tuple(item.group for item in rejected_groups))
    discovered_totals = PlanTotals(
        group_count=selected_totals.group_count + rejected_totals.group_count,
        item_count=selected_totals.item_count + rejected_totals.item_count,
        asset_count=selected_totals.asset_count + rejected_totals.asset_count,
        byte_count=selected_totals.byte_count + rejected_totals.byte_count,
    )
    return PlanResult(
        collection_id=request.collection_id,
        request_sha256=request.request_sha256,
        time_range=time_range,
        resolved_as_of=time_range.end if time_range.mode == "rolling" else None,
        selected_groups=selected_groups,
        rejected_groups=rejected_groups,
        selected_totals=selected_totals,
        rejected_totals=rejected_totals,
        discovered_totals=discovered_totals,
        overflow_group_id=overflow_group_id,
    )
