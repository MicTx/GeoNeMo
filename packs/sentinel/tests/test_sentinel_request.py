# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from geonemo.packs.sentinel.request import (
    REQUEST_SCHEMA,
    SentinelRequestV1,
    geodesic_overlap,
    load_request,
    parse_byte_size,
)


def _polygon(west: float, south: float, east: float, north: float) -> dict[str, object]:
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


def _request(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "schema": REQUEST_SCHEMA,
        "collection_id": "rotterdam-rolling",
        "aoi": {"bbox": [3.8, 51.7, 4.7, 52.1]},
        "time": {
            "start": "2026-07-01T00:00:00Z",
            "end": "2026-08-01T00:00:00Z",
        },
    }
    value.update(overrides)
    return value


def test_loads_accepted_yaml_and_null_s1_filters(tmp_path: Path) -> None:
    geometry = _polygon(3.8, 51.7, 4.7, 52.1)
    (tmp_path / "port.geojson").write_text(
        __import__("json").dumps({"type": "Feature", "geometry": geometry}),
        encoding="utf-8",
    )
    request_path = tmp_path / "request.yaml"
    request_path.write_text(
        """
schema: geonemo-sentinel-request/v1
collection_id: rotterdam-rolling
aoi:
  geometry_file: port.geojson
  minimum_product_overlap_pct: 2.5
time:
  rolling_days: 30
missions:
  sentinel_1:
    enabled: true
    product_types:
    polarizations: null
    orbit_states: null
  sentinel_2:
    enabled: true
    max_cloud_cover_pct: 80
storage:
  maximum: 1TiB
""".strip(),
        encoding="utf-8",
    )

    request = load_request(request_path)

    assert request.aoi.geometry_file == (tmp_path / "port.geojson").resolve()
    assert request.aoi.resolved_geometry["type"] == "Polygon"
    assert request.missions.sentinel_1.product_types == ()
    assert request.missions.sentinel_1.polarizations == ()
    assert request.missions.sentinel_1.orbit_states == ()
    assert request.missions.sentinel_2.enabled is True
    assert request.storage.maximum == 1024**4


def test_request_identity_uses_geometry_content_not_host_path(tmp_path: Path) -> None:
    geometry = _polygon(3.8, 51.7, 4.7, 52.1)
    first = tmp_path / "one" / "region.geojson"
    second = tmp_path / "two" / "copy.geojson"
    first.parent.mkdir()
    second.parent.mkdir()
    payload = __import__("json").dumps(geometry)
    first.write_text(payload, encoding="utf-8")
    second.write_text(payload, encoding="utf-8")

    direct = SentinelRequestV1.model_validate(_request(aoi={"geometry": geometry}))
    from_first = SentinelRequestV1.model_validate(_request(aoi={"geometry_file": first}))
    from_second = SentinelRequestV1.model_validate(_request(aoi={"geometry_file": second}))

    assert direct.request_sha256 == from_first.request_sha256 == from_second.request_sha256
    assert str(first) not in from_first.canonical_json
    assert str(second) not in from_second.canonical_json


def test_request_rejects_destination_and_ambiguous_aoi() -> None:
    with pytest.raises(ValidationError, match="destination"):
        SentinelRequestV1.model_validate(
            _request(storage={"maximum": "1TB", "destination": "/storage/private"})
        )
    with pytest.raises(ValidationError, match="exactly one"):
        SentinelRequestV1.model_validate(
            _request(aoi={"bbox": [0, 0, 1, 1], "geometry": _polygon(0, 0, 1, 1)})
        )


def test_mission_filter_scalar_is_not_split_into_characters() -> None:
    with pytest.raises(ValidationError, match="list or null"):
        SentinelRequestV1.model_validate(
            _request(missions={"sentinel_1": {"product_types": "IW_GRDH_1S"}})
        )


@pytest.mark.parametrize(
    "geometry",
    [
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1]]],
        },
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]],
        },
        {"type": "Point", "coordinates": [0, 0]},
    ],
)
def test_request_rejects_invalid_or_non_polygonal_geometry(geometry: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SentinelRequestV1.model_validate(_request(aoi={"geometry": geometry}))


def test_antimeridian_overlap_is_geodesic_and_provider_denominated() -> None:
    aoi = SentinelRequestV1.model_validate(
        _request(aoi={"bbox": [179, -1, -179, 1]})
    ).aoi.resolved_geometry
    provider = {
        "type": "Polygon",
        "coordinates": [
            [
                [179.5, -0.5],
                [-179.5, -0.5],
                [-179.5, 0.5],
                [179.5, 0.5],
                [179.5, -0.5],
            ]
        ],
    }

    complete = geodesic_overlap(aoi, provider)
    partial = geodesic_overlap(_polygon(0, 0, 1, 1), _polygon(0, 0, 2, 1))

    assert complete.provider_overlap_pct == pytest.approx(100, abs=1e-8)
    assert partial.provider_overlap_pct == pytest.approx(50, abs=0.1)
    assert partial.provider_area_m2 > partial.intersection_area_m2


def test_wide_bbox_is_rejected_instead_of_silently_using_its_complement() -> None:
    with pytest.raises(ValidationError, match="over 180 degrees"):
        SentinelRequestV1.model_validate(_request(aoi={"bbox": [-170, -10, 170, 10]}))

    crossing = SentinelRequestV1.model_validate(_request(aoi={"bbox": [170, -10, -170, 10]}))
    assert crossing.aoi.resolved_geometry["type"] in {"Polygon", "MultiPolygon"}


def test_exact_and_rolling_ranges_are_utc_and_half_open() -> None:
    exact = SentinelRequestV1.model_validate(
        _request(
            time={
                "start": "2026-07-01T01:00:00+01:00",
                "end": "2026-08-01T01:00:00+01:00",
            }
        )
    )
    resolved = exact.resolve_time()
    assert resolved.start == datetime(2026, 7, 1, tzinfo=UTC)
    assert resolved.contains(resolved.start)
    assert not resolved.contains(resolved.end)

    rolling = SentinelRequestV1.model_validate(_request(time={"rolling_days": 7}))
    identity = rolling.request_sha256
    first = rolling.resolve_time(as_of=datetime(2026, 8, 1, tzinfo=UTC))
    second = rolling.resolve_time(as_of=datetime(2026, 8, 2, tzinfo=UTC))
    assert (first.end - first.start).days == 7
    assert first.end != second.end
    assert rolling.request_sha256 == identity


def test_time_rejects_naive_mixed_and_reversed_ranges() -> None:
    with pytest.raises(ValidationError, match="UTC offset"):
        SentinelRequestV1.model_validate(
            _request(time={"start": "2026-01-01T00:00:00", "end": "2026-02-01T00:00:00Z"})
        )
    with pytest.raises(ValidationError, match="cannot be combined"):
        SentinelRequestV1.model_validate(
            _request(
                time={
                    "rolling_days": 7,
                    "start": "2026-01-01T00:00:00Z",
                    "end": "2026-02-01T00:00:00Z",
                }
            )
        )
    with pytest.raises(ValidationError, match="later"):
        SentinelRequestV1.model_validate(
            _request(
                time={
                    "start": "2026-02-01T00:00:00Z",
                    "end": "2026-01-01T00:00:00Z",
                }
            )
        )


def test_si_and_iec_byte_sizes_are_unambiguous() -> None:
    assert parse_byte_size("1TB") == 1000**4
    assert parse_byte_size("1 TiB") == 1024**4
    assert parse_byte_size("1.5KB") == 1500
    assert parse_byte_size(42) == 42
    with pytest.raises(ValueError, match="whole"):
        parse_byte_size("0.1B")
    with pytest.raises(ValueError):
        parse_byte_size("twelve GB")
