# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned Sentinel collection requests and geodesic geometry helpers."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationInfo,
    field_validator,
    model_validator,
)

REQUEST_SCHEMA = "geonemo-sentinel-request/v1"

_COLLECTION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_BYTE_SIZE = re.compile(
    r"^(?P<number>(?:\d+(?:\.\d*)?|\.\d+))\s*(?P<unit>[KMGTPE]?I?B)?$",
    re.IGNORECASE,
)
_SI_MULTIPLIERS = {
    "B": 1,
    "KB": 1000,
    "MB": 1000**2,
    "GB": 1000**3,
    "TB": 1000**4,
    "PB": 1000**5,
    "EB": 1000**6,
}
_IEC_MULTIPLIERS = {
    "KIB": 1024,
    "MIB": 1024**2,
    "GIB": 1024**3,
    "TIB": 1024**4,
    "PIB": 1024**5,
    "EIB": 1024**6,
}


def parse_byte_size(value: str | int) -> int:
    """Parse a non-negative, whole-byte SI or IEC size.

    SI suffixes (for example ``TB``) use powers of 1000. IEC suffixes (for
    example ``TiB``) use powers of 1024. A bare integer is already bytes.
    """

    if isinstance(value, bool):
        raise ValueError("byte size must not be a boolean")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("byte size must be non-negative")
        return value
    if not isinstance(value, str):
        raise TypeError("byte size must be text or an integer number of bytes")
    match = _BYTE_SIZE.fullmatch(value.strip())
    if match is None:
        raise ValueError("byte size must use a suffix such as GB or GiB")
    try:
        number = Decimal(match.group("number"))
    except InvalidOperation as exc:  # pragma: no cover - guarded by the regex
        raise ValueError("invalid byte size") from exc
    unit = (match.group("unit") or "B").upper()
    multiplier = {**_SI_MULTIPLIERS, **_IEC_MULTIPLIERS}.get(unit)
    if multiplier is None:
        raise ValueError(f"unsupported byte-size unit: {unit}")
    exact = number * multiplier
    integral = exact.to_integral_value()
    if exact != integral:
        raise ValueError("byte size must resolve to a whole number of bytes")
    result = int(integral)
    if result < 0:  # defensive; the grammar rejects a sign
        raise ValueError("byte size must be non-negative")
    return result


def _utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a UTC offset")
    return value.astimezone(UTC)


def _timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _clean_json_numbers(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean_json_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json_numbers(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("geometry coordinates must be finite")
        return 0.0 if value == 0 else value
    return value


def _positions(value: Any) -> list[tuple[float, float]]:
    """Collect and validate every GeoJSON position."""

    positions: list[tuple[float, float]] = []

    def walk(item: Any) -> None:
        if (
            isinstance(item, (list, tuple))
            and len(item) >= 2
            and isinstance(item[0], (int, float))
            and not isinstance(item[0], bool)
            and isinstance(item[1], (int, float))
            and not isinstance(item[1], bool)
        ):
            longitude = float(item[0])
            latitude = float(item[1])
            if not math.isfinite(longitude) or not math.isfinite(latitude):
                raise ValueError("geometry coordinates must be finite")
            if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
                raise ValueError("geometry coordinates must use WGS84 longitude/latitude")
            positions.append((longitude, latitude))
            return
        if not isinstance(item, (list, tuple)):
            raise ValueError("invalid GeoJSON coordinate nesting")
        for child in item:
            walk(child)

    walk(value)
    return positions


def _extract_polygonal_geojson(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, dict):
        raise ValueError("geometry must be a GeoJSON mapping")
    geometry_type = value.get("type")
    if geometry_type == "Feature":
        return _extract_polygonal_geojson(value.get("geometry"))
    if geometry_type == "FeatureCollection":
        features = value.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError("geometry FeatureCollection must not be empty")
        result: list[dict[str, Any]] = []
        for feature in features:
            result.extend(_extract_polygonal_geojson(feature))
        return result
    if geometry_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError("geometry must be a Polygon or MultiPolygon")
    if "coordinates" not in value:
        raise ValueError("geometry coordinates are required")
    coordinates = value["coordinates"]
    polygons = [coordinates] if geometry_type == "Polygon" else coordinates
    if not isinstance(polygons, (list, tuple)) or not polygons:
        raise ValueError("geometry must contain at least one polygon")
    for polygon in polygons:
        if not isinstance(polygon, (list, tuple)) or not polygon:
            raise ValueError("each polygon must contain at least one ring")
        for ring in polygon:
            if not isinstance(ring, (list, tuple)) or len(ring) < 4:
                raise ValueError("polygon rings require at least four positions")
            if ring[0] != ring[-1]:
                raise ValueError("polygon rings must be explicitly closed")
    _positions(coordinates)
    return [{"type": geometry_type, "coordinates": coordinates}]


def _unwrap_ring(coordinates: Any) -> list[tuple[float, float]]:
    values = [(float(position[0]), float(position[1])) for position in coordinates]
    if not values:
        return []
    result = [values[0]]
    for longitude, latitude in values[1:]:
        previous = result[-1][0]
        while longitude - previous > 180:
            longitude -= 360
        while longitude - previous < -180:
            longitude += 360
        result.append((longitude, latitude))
    if result[0] != result[-1]:
        result.append(result[0])
    return result


def _unwrap_polygon(polygon: Any) -> Any:
    from shapely.geometry import Polygon

    exterior = _unwrap_ring(polygon.exterior.coords)
    center = sum(longitude for longitude, _ in exterior[:-1]) / max(1, len(exterior) - 1)
    interiors: list[list[tuple[float, float]]] = []
    for ring in polygon.interiors:
        coordinates = _unwrap_ring(ring.coords)
        ring_center = sum(longitude for longitude, _ in coordinates[:-1]) / max(
            1, len(coordinates) - 1
        )
        shift = round((center - ring_center) / 360) * 360
        interiors.append([(longitude + shift, latitude) for longitude, latitude in coordinates])
    return Polygon(exterior, interiors)


def _polygon_parts(geometry: Any) -> list[Any]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        return [part for child in geometry.geoms for part in _polygon_parts(child)]
    return []


def _split_and_wrap(polygon: Any) -> list[Any]:
    from shapely import affinity
    from shapely.geometry import LineString
    from shapely.ops import split

    parts = [polygon]
    minimum, _, maximum, _ = polygon.bounds
    first_boundary = math.floor((minimum - 180) / 360) + 1
    last_boundary = math.ceil((maximum - 180) / 360)
    for index in range(first_boundary, last_boundary):
        longitude = 180 + 360 * index
        if not minimum < longitude < maximum:
            continue
        cutter = LineString([(longitude, -91), (longitude, 91)])
        split_parts: list[Any] = []
        for part in parts:
            try:
                split_parts.extend(_polygon_parts(split(part, cutter)))
            except ValueError:
                split_parts.append(part)
        parts = split_parts
    wrapped: list[Any] = []
    for part in parts:
        center = part.representative_point().x
        cycles = math.floor((center + 180) / 360)
        shifted = affinity.translate(part, xoff=-360 * cycles)
        wrapped.extend(_polygon_parts(shifted))
    return wrapped


def normalize_geometry(value: Any) -> dict[str, Any]:
    """Validate and return a canonical, antimeridian-split GeoJSON geometry."""

    from shapely import normalize
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union

    raw_geometries = _extract_polygonal_geojson(value)
    polygons: list[Any] = []
    for raw in raw_geometries:
        geometry = shape(raw)
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError("geometry must be non-empty and valid")
        for polygon in _polygon_parts(geometry):
            unwrapped = _unwrap_polygon(polygon)
            if unwrapped.is_empty or not unwrapped.is_valid:
                raise ValueError("geometry becomes invalid at the antimeridian")
            polygons.extend(_split_and_wrap(unwrapped))
    normalized = normalize(unary_union(polygons))
    if (
        normalized.is_empty
        or not normalized.is_valid
        or normalized.geom_type
        not in {
            "Polygon",
            "MultiPolygon",
        }
    ):
        raise ValueError("geometry must resolve to a valid Polygon or MultiPolygon")
    return _clean_json_numbers(mapping(normalized))


def geometry_from_bbox(bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union

    west, south, east, north = bbox
    if not all(math.isfinite(value) for value in bbox):
        raise ValueError("bbox values must be finite")
    if not (-180 <= west <= 180 and -180 <= east <= 180):
        raise ValueError("bbox longitudes must be between -180 and 180")
    if not (-90 <= south < north <= 90):
        raise ValueError("bbox latitudes must satisfy -90 <= south < north <= 90")
    if west == east:
        raise ValueError("bbox must have non-zero longitude width")
    if west < east:
        if east - west > 180:
            raise ValueError(
                "bbox widths over 180 degrees are ambiguous; use a Polygon or MultiPolygon"
            )
        geometry = box(west, south, east, north)
    else:
        geometry = unary_union([box(west, south, 180, north), box(-180, south, east, north)])
    return normalize_geometry(mapping(geometry))


def _load_geometry(path: Path) -> Any:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read geometry file: {path}") from exc
    return value


def _geodesic_area_m2(geometry: Any) -> float:
    from pyproj import Geod
    from shapely.geometry.polygon import orient

    geod = Geod(ellps="WGS84")
    area = 0.0
    for polygon in _polygon_parts(geometry):
        value, _ = geod.geometry_area_perimeter(orient(polygon, sign=1.0))
        area += abs(float(value))
    return area


class GeodesicOverlap(BaseModel):
    """Exact AOI overlap with percentage relative to the provider footprint."""

    model_config = ConfigDict(frozen=True)

    intersection_area_m2: float = Field(ge=0)
    provider_area_m2: float = Field(gt=0)
    provider_overlap_pct: float = Field(ge=0, le=100)


def geodesic_overlap(aoi: Any, provider_footprint: Any) -> GeodesicOverlap:
    """Measure antimeridian-safe overlap using provider area as denominator."""

    from shapely.geometry import shape

    aoi_shape = shape(normalize_geometry(aoi))
    provider_shape = shape(normalize_geometry(provider_footprint))
    provider_area = _geodesic_area_m2(provider_shape)
    if provider_area <= 0:
        raise ValueError("provider footprint must have positive geodesic area")
    intersection_area = _geodesic_area_m2(aoi_shape.intersection(provider_shape))
    percentage = max(0.0, min(100.0, intersection_area / provider_area * 100))
    return GeodesicOverlap(
        intersection_area_m2=intersection_area,
        provider_area_m2=provider_area,
        provider_overlap_pct=percentage,
    )


class AoiSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bbox: tuple[float, float, float, float] | None = None
    geometry: dict[str, Any] | None = None
    geometry_file: Path | None = None
    minimum_product_overlap_pct: float = Field(default=0.0, ge=0, le=100)

    _resolved_geometry: dict[str, Any] = PrivateAttr()

    @model_validator(mode="after")
    def _one_geometry(self, info: ValidationInfo) -> AoiSpec:
        supplied = sum(
            value is not None for value in (self.bbox, self.geometry, self.geometry_file)
        )
        if supplied != 1:
            raise ValueError("aoi requires exactly one of bbox, geometry, or geometry_file")
        if self.bbox is not None:
            resolved = geometry_from_bbox(self.bbox)
        elif self.geometry is not None:
            resolved = normalize_geometry(self.geometry)
        else:
            assert self.geometry_file is not None
            path = self.geometry_file.expanduser()
            base_dir = Path.cwd()
            if info.context and info.context.get("base_dir") is not None:
                base_dir = Path(info.context["base_dir"])
            if not path.is_absolute():
                path = base_dir / path
            path = path.resolve()
            self.geometry_file = path
            resolved = normalize_geometry(_load_geometry(path))
        self._resolved_geometry = resolved
        return self

    @property
    def resolved_geometry(self) -> dict[str, Any]:
        return self._resolved_geometry


class TimeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: datetime | None = None
    end: datetime | None = None
    rolling_days: float | None = Field(default=None, gt=0)

    @field_validator("start", "end")
    @classmethod
    def _aware_utc(cls, value: datetime | None, info: ValidationInfo) -> datetime | None:
        return _utc(value, field_name=info.field_name) if value is not None else None

    @model_validator(mode="after")
    def _exact_or_rolling(self) -> TimeSpec:
        if self.rolling_days is not None:
            if self.start is not None or self.end is not None:
                raise ValueError("rolling_days cannot be combined with start or end")
            return self
        if self.start is None or self.end is None:
            raise ValueError("time requires rolling_days or both start and end")
        if self.end <= self.start:
            raise ValueError("time.end must be later than time.start")
        return self

    @property
    def mode(self) -> Literal["exact", "rolling"]:
        return "rolling" if self.rolling_days is not None else "exact"

    def resolve(self, *, as_of: datetime | None = None) -> ResolvedTimeRange:
        if self.rolling_days is None:
            assert self.start is not None and self.end is not None
            return ResolvedTimeRange(start=self.start, end=self.end, mode="exact")
        cutoff = datetime.now(UTC) if as_of is None else _utc(as_of, field_name="as_of")
        return ResolvedTimeRange(
            start=cutoff - timedelta(days=self.rolling_days),
            end=cutoff,
            mode="rolling",
        )

    def canonical_value(self) -> dict[str, Any]:
        if self.rolling_days is not None:
            duration = timedelta(days=self.rolling_days)
            return {"rolling_microseconds": round(duration.total_seconds() * 1_000_000)}
        assert self.start is not None and self.end is not None
        return {"start": _timestamp(self.start), "end": _timestamp(self.end)}


class ResolvedTimeRange(BaseModel):
    model_config = ConfigDict(frozen=True)

    start: datetime
    end: datetime
    mode: Literal["exact", "rolling"]
    semantics: Literal["half-open"] = "half-open"

    @field_validator("start", "end")
    @classmethod
    def _aware_utc(cls, value: datetime, info: ValidationInfo) -> datetime:
        return _utc(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _ordered(self) -> ResolvedTimeRange:
        if self.end <= self.start:
            raise ValueError("resolved time end must be later than start")
        return self

    def contains(self, value: datetime) -> bool:
        timestamp = _utc(value, field_name="timestamp")
        return self.start <= timestamp < self.end


def _unique_text(values: tuple[str, ...], *, upper: bool = False) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = raw.strip()
        if upper:
            value = value.upper()
        if not value:
            raise ValueError("mission filters must not contain empty values")
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def _filter_values(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError("mission filters must be a list or null")
    return tuple(value)


class Sentinel1Mission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    product_types: tuple[str, ...] = ()
    polarizations: tuple[str, ...] = ()
    orbit_states: tuple[str, ...] = ()

    @field_validator("product_types", mode="before")
    @classmethod
    def _products(cls, value: Any) -> tuple[str, ...]:
        return _unique_text(_filter_values(value))

    @field_validator("polarizations", mode="before")
    @classmethod
    def _polarizations(cls, value: Any) -> tuple[str, ...]:
        result = _unique_text(_filter_values(value), upper=True)
        unknown = set(result) - {"HH", "HV", "VH", "VV"}
        if unknown:
            raise ValueError(f"unsupported Sentinel-1 polarizations: {sorted(unknown)}")
        return result

    @field_validator("orbit_states", mode="before")
    @classmethod
    def _orbits(cls, value: Any) -> tuple[str, ...]:
        result = tuple(item.lower() for item in _unique_text(_filter_values(value)))
        unknown = set(result) - {"ascending", "descending"}
        if unknown:
            raise ValueError(f"unsupported Sentinel-1 orbit states: {sorted(unknown)}")
        return result


class Sentinel2Mission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_cloud_cover_pct: float | None = Field(default=None, ge=0, le=100)


class MissionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentinel_1: Sentinel1Mission = Field(default_factory=Sentinel1Mission)
    sentinel_2: Sentinel2Mission = Field(default_factory=Sentinel2Mission)

    @model_validator(mode="after")
    def _one_enabled(self) -> MissionSpec:
        if not self.sentinel_1.enabled and not self.sentinel_2.enabled:
            raise ValueError("at least one Sentinel mission must be enabled")
        return self


class StorageSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    maximum: int | None = None

    @field_validator("maximum", mode="before")
    @classmethod
    def _size(cls, value: Any) -> int | None:
        if value is None:
            return None
        size = parse_byte_size(value)
        if size <= 0:
            raise ValueError("storage.maximum must be greater than zero")
        return size


class SentinelRequestV1(BaseModel):
    """The accepted ``geonemo-sentinel-request/v1`` request contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[REQUEST_SCHEMA] = Field(alias="schema")
    collection_id: str
    aoi: AoiSpec
    time: TimeSpec
    missions: MissionSpec = Field(default_factory=MissionSpec)
    storage: StorageSpec = Field(default_factory=StorageSpec)

    @field_validator("collection_id")
    @classmethod
    def _collection_id(cls, value: str) -> str:
        if not _COLLECTION_ID.fullmatch(value):
            raise ValueError("collection_id must be a safe 1-128 character identifier")
        return value

    def resolve_time(self, *, as_of: datetime | None = None) -> ResolvedTimeRange:
        return self.time.resolve(as_of=as_of)

    def canonical_value(self) -> dict[str, Any]:
        """Return logical identity, excluding host paths and rolling resolution time."""

        sentinel_1 = self.missions.sentinel_1
        sentinel_2 = self.missions.sentinel_2
        return {
            "schema": self.schema_version,
            "collection_id": self.collection_id,
            "aoi": {
                "geometry": self.aoi.resolved_geometry,
                "minimum_product_overlap_pct": self.aoi.minimum_product_overlap_pct,
            },
            "time": self.time.canonical_value(),
            "missions": {
                "sentinel_1": {
                    "enabled": sentinel_1.enabled,
                    "product_types": sorted(sentinel_1.product_types),
                    "polarizations": sorted(sentinel_1.polarizations),
                    "orbit_states": sorted(sentinel_1.orbit_states),
                },
                "sentinel_2": {
                    "enabled": sentinel_2.enabled,
                    "max_cloud_cover_pct": sentinel_2.max_cloud_cover_pct,
                },
            },
            "storage": {"maximum_bytes": self.storage.maximum},
        }

    @property
    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_value(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @property
    def request_sha256(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()


def load_request(path: str | Path) -> SentinelRequestV1:
    """Load a YAML/JSON request, resolving geometry files beside the request."""

    request_path = Path(path).expanduser().resolve()
    try:
        raw = yaml.safe_load(request_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"unable to read Sentinel request: {request_path}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Sentinel request must be a YAML/JSON mapping")
    return SentinelRequestV1.model_validate(raw, context={"base_dir": request_path.parent})


# Concise aliases used by adapters without coupling them to the version suffix.
SentinelRequest = SentinelRequestV1
