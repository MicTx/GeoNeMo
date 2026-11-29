# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from geonemo.packs.sentinel.planner import (
    AssetInventory,
    DiscoveryItem,
    PlanTotals,
    plan_collection,
)
from geonemo.packs.sentinel.request import REQUEST_SCHEMA, SentinelRequestV1


def _polygon(west: float, south: float, east: float, north: float) -> dict[str, Any]:
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south],
            ]
        ],
    }


def _request(*, maximum: str | None = None, overlap: float = 0) -> SentinelRequestV1:
    storage = {"maximum": maximum} if maximum is not None else {}
    return SentinelRequestV1.model_validate(
        {
            "schema": REQUEST_SCHEMA,
            "collection_id": "test-maritime",
            "aoi": {
                "bbox": [0, 0, 1, 1],
                "minimum_product_overlap_pct": overlap,
            },
            "time": {
                "start": "2026-01-01T00:00:00Z",
                "end": "2026-02-01T00:00:00Z",
            },
            "storage": storage,
        }
    )


def _item(
    item_id: str,
    *,
    acquired_day: int,
    size: int,
    datatake_id: str | None = None,
    absolute_orbit: int = 1,
    mission: str = "sentinel-1",
    footprint: dict[str, Any] | None = None,
    platform: str | None = None,
) -> DiscoveryItem:
    collection = "sentinel-1-grd" if mission == "sentinel-1" else "sentinel-2-l2a"
    return DiscoveryItem(
        provider_item_id=item_id,
        provider_collection=collection,
        mission=mission,
        acquisition_start=datetime(2026, 1, acquired_day, 12, tzinfo=UTC),
        acquisition_end=datetime(2026, 1, acquired_day, 12, 1, tzinfo=UTC),
        footprint=footprint or _polygon(0, 0, 1, 1),
        assets=(
            AssetInventory(
                key=f"{item_id}.SAFE/manifest.safe",
                href=f"s3://eodata/{item_id}.SAFE/manifest.safe",
                size_bytes=size,
            ),
        ),
        datatake_id=datatake_id,
        platform=platform or ("S1A" if mission == "sentinel-1" else "S2A"),
        absolute_orbit=absolute_orbit if mission == "sentinel-1" else None,
        orbit_state="ascending" if mission == "sentinel-1" else None,
    )


def test_inventory_requires_exact_non_duplicate_asset_sizes() -> None:
    with pytest.raises(ValidationError):
        AssetInventory(key="a", href="s3://bucket/a", size_bytes=-1)
    with pytest.raises(ValidationError, match="unique"):
        DiscoveryItem(
            provider_item_id="duplicate-assets",
            provider_collection="sentinel-1-grd",
            mission="sentinel-1",
            acquisition_start="2026-01-01T00:00:00Z",
            acquisition_end="2026-01-01T00:01:00Z",
            footprint=_polygon(0, 0, 1, 1),
            assets=(
                AssetInventory(key="same", href="s3://bucket/one", size_bytes=1),
                AssetInventory(key="same", href="s3://bucket/two", size_bytes=2),
            ),
            platform="S1A",
            absolute_orbit=1,
            orbit_state="ascending",
        )


def test_explicit_datatake_and_mission_fallback_grouping() -> None:
    explicit = plan_collection(
        _request(),
        [
            _item("a", acquired_day=4, size=2, datatake_id="take-1"),
            _item("b", acquired_day=4, size=3, datatake_id="take-1"),
        ],
    )
    assert len(explicit.selected_groups) == 1
    assert explicit.selected_groups[0].grouping == "datatake"
    assert explicit.selected_groups[0].item_count == 2
    assert explicit.selected_groups[0].size_bytes == 5

    s1_fallback = plan_collection(
        _request(),
        [
            _item("c", acquired_day=3, size=2, absolute_orbit=22),
            _item("d", acquired_day=3, size=3, absolute_orbit=22),
        ],
    )
    assert len(s1_fallback.selected_groups) == 1
    assert s1_fallback.selected_groups[0].grouping == "fallback"

    same_timestamp = datetime(2026, 1, 5, 12, tzinfo=UTC)
    s2_items = [
        _item("e", acquired_day=5, size=1, mission="sentinel-2"),
        _item("f", acquired_day=5, size=1, mission="sentinel-2"),
    ]
    assert all(item.acquisition_start == same_timestamp for item in s2_items)
    s2_fallback = plan_collection(_request(), s2_items)
    assert len(s2_fallback.selected_groups) == 1
    assert s2_fallback.selected_groups[0].grouping == "fallback"


def test_storage_selects_strict_newest_complete_group_prefix() -> None:
    request = _request(maximum="10B")
    inventories = [
        _item("old-small", acquired_day=2, size=2, absolute_orbit=3),
        _item("overflow", acquired_day=3, size=7, absolute_orbit=2),
        _item("new", acquired_day=4, size=4, absolute_orbit=1),
    ]

    first = plan_collection(request, inventories)
    second = plan_collection(request, reversed(inventories))

    assert [item.provider_item_id for item in first.selected_items] == ["new"]
    assert [group.group_id for group in first.selected_groups] == [
        group.group_id for group in second.selected_groups
    ]
    assert [item.provider_item_id for item in first.rejected_items] == [
        "overflow",
        "old-small",
    ]
    assert [rejected.reason for rejected in first.rejected_groups] == [
        "storage_maximum_exceeded",
        "storage_prefix_stopped",
    ]
    assert first.selected_totals == PlanTotals(
        group_count=1,
        item_count=1,
        asset_count=1,
        byte_count=4,
    )
    assert first.rejected_totals.byte_count == 9
    assert first.discovered_totals.byte_count == 13


def test_capacity_never_splits_a_complete_datatake() -> None:
    result = plan_collection(
        _request(maximum="5B"),
        [
            _item("part-a", acquired_day=5, size=3, datatake_id="complete"),
            _item("part-b", acquired_day=5, size=3, datatake_id="complete"),
        ],
    )

    assert result.selected_items == ()
    assert result.rejected_groups[0].group.item_count == 2
    assert result.rejected_groups[0].reason == "storage_maximum_exceeded"


def test_overlap_threshold_uses_provider_footprint_denominator() -> None:
    result = plan_collection(
        _request(overlap=60),
        [
            _item(
                "half-covered",
                acquired_day=5,
                size=3,
                footprint=_polygon(0, 0, 2, 1),
            )
        ],
    )

    assert result.selected_items == ()
    assert result.rejected_groups[0].reason == "minimum_product_overlap"
    overlap = result.rejected_groups[0].group.overlaps[0]
    assert overlap.provider_overlap_pct == pytest.approx(50, abs=0.1)


def test_half_open_time_range_excludes_interval_ending_at_start_but_keeps_instant() -> None:
    ending_at_start = _item("ended", acquired_day=1, size=1, absolute_orbit=2).model_copy(
        update={
            "acquisition_start": datetime(2025, 12, 31, 23, tzinfo=UTC),
            "acquisition_end": datetime(2026, 1, 1, tzinfo=UTC),
        }
    )
    instant_at_start = _item("instant", acquired_day=1, size=1, absolute_orbit=3).model_copy(
        update={
            "acquisition_start": datetime(2026, 1, 1, tzinfo=UTC),
            "acquisition_end": datetime(2026, 1, 1, tzinfo=UTC),
        }
    )

    result = plan_collection(_request(), [ending_at_start, instant_at_start])

    assert [item.provider_item_id for item in result.selected_items] == ["instant"]
    rejected = {
        item.provider_item_id: selection.reasons
        for selection in result.rejected_groups
        for item in selection.group.items
    }
    assert rejected["ended"] == ("outside_time_range",)


def test_provider_protocol_receives_resolved_rolling_window() -> None:
    request = SentinelRequestV1.model_validate(
        {
            "schema": REQUEST_SCHEMA,
            "collection_id": "rolling",
            "aoi": {"bbox": [0, 0, 1, 1]},
            "time": {"rolling_days": 2},
        }
    )

    class Provider:
        def __init__(self) -> None:
            self.window = None

        def discover(self, received_request: SentinelRequestV1, time_range: Any):
            assert received_request is request
            self.window = time_range
            return [_item("rolling-item", acquired_day=9, size=1)]

    provider = Provider()
    cutoff = datetime(2026, 1, 10, tzinfo=UTC)
    result = plan_collection(request, provider, as_of=cutoff)

    assert provider.window.start == datetime(2026, 1, 8, tzinfo=UTC)
    assert result.resolved_as_of == cutoff


def test_duplicate_provider_identity_fails_closed() -> None:
    item = _item("duplicate", acquired_day=5, size=1)
    with pytest.raises(ValueError, match="duplicate item identities"):
        plan_collection(_request(), [item, item])
