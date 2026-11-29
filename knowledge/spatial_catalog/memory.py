# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline factual spatial catalog used for protocol and agent tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from .base import SpatialPatch, SpatialQuery, SpatialRecord, validate_factual_fields
from .geometry import footprint_from_payload, shape_from_payload
from .snapshot import SnapshotManifest, SnapshotRequest, SnapshotWorkspace
from .types import FacetValue, SearchHit


class MemorySpatialCatalog:
    """Backend-neutral reference behavior with no PostGIS dependency."""

    authoritative_geometry = True
    coverage_counts_are_upper_bounds = False

    def __init__(self, *, collection: str) -> None:
        self.collection = collection
        self._revision = 0
        self._records: dict[str, SpatialRecord] = {}
        self._created_at: dict[str, datetime] = {}
        self._updated_at: dict[str, datetime] = {}

    def ensure_schema(self) -> None:
        return None

    def ping(self) -> bool:
        return True

    def upsert_many(self, records: list[SpatialRecord]) -> int:
        return self.replace_many(records)

    def replace_many(self, records: list[SpatialRecord]) -> int:
        now = datetime.now(UTC)
        for record in records:
            if record.collection != self.collection:
                raise ValueError("record collection does not match catalog")
            self._records[record.source_id] = replace(record, payload=dict(record.payload))
            self._created_at.setdefault(record.source_id, now)
            self._updated_at[record.source_id] = now
            self._revision += 1
        return len(records)

    def patch_many(self, patches: list[SpatialPatch]) -> int:
        now = datetime.now(UTC)
        for patch in patches:
            if patch.collection != self.collection:
                raise ValueError("patch collection does not match catalog")
            current = self._records.get(patch.source_id)
            if current is None:
                raise KeyError(f"unknown source_id: {patch.source_id}")
            changes: dict[str, Any] = {}
            for field_name in patch.present:
                if field_name == "metadata":
                    changes["payload"] = dict(patch.values[field_name] or {})
                else:
                    changes[field_name] = patch.values[field_name]
            self._records[patch.source_id] = replace(current, **changes)
            self._updated_at[patch.source_id] = now
            self._revision += 1
        return len(patches)

    @staticmethod
    def _document(record: SpatialRecord) -> dict[str, Any]:
        payload = {key: value for key, value in record.payload.items() if key != "vector_status"}
        footprint = record.footprint
        basis = record.geometry_basis
        if footprint is None:
            footprint, basis = footprint_from_payload(payload)
        return {
            "collection": record.collection,
            "source_id": record.source_id,
            "source_locator": record.source_locator
            or payload.get("source_locator")
            or payload.get("raster")
            or payload.get("path"),
            "source_checksum": record.source_checksum or payload.get("source_checksum"),
            "footprint": footprint,
            "acquired_start": record.acquired_start
            or _as_datetime(payload.get("acquired_start_ts") or payload.get("acquired_start")),
            "acquired_end": record.acquired_end
            or _as_datetime(payload.get("acquired_end_ts") or payload.get("acquired_end")),
            "scene_id": record.scene_id or payload.get("scene_id"),
            "platform": record.platform or payload.get("platform"),
            "sensor": record.sensor or payload.get("sensor"),
            "modality": record.modality or payload.get("modality"),
            "product": record.product or payload.get("product"),
            "geometry_basis": basis,
            "horizontal_accuracy_m": record.horizontal_accuracy_m,
            "quality_flags": list(
                record.quality_flags or payload.get("catalog_quality_flags") or ()
            ),
            "metadata": payload,
        }

    def query_records(self, query: SpatialQuery) -> list[SearchHit]:
        validate_factual_fields([*query.facets, *query.require_fields])
        rows: list[tuple[float, SpatialRecord]] = []
        query_shape, _ = shape_from_payload({"geo_footprint": query.aoi})
        distance_shape, _ = shape_from_payload({"geo_footprint": query.distance_from})
        nearest_shape, _ = shape_from_payload({"geo_footprint": query.nearest_to})
        for record in self._records.values():
            document = self._document(record)
            if query.source_ids and record.source_id not in query.source_ids:
                continue
            if query.filename is not None and record.payload.get("filename") != query.filename:
                continue
            if (
                query.text
                and query.text.strip().casefold()
                not in str(record.payload.get("_collection_search_text", "")).casefold()
            ):
                continue
            if any(document.get(name) is None for name in query.require_fields):
                continue
            if any(document.get(name) != value for name, value in query.facets.items()):
                continue
            start = document["acquired_start"]
            end = document["acquired_end"]
            if query.acquired_start is not None and (end is None or end < query.acquired_start):
                continue
            if query.acquired_end is not None and (start is None or start > query.acquired_end):
                continue
            shape, _ = shape_from_payload({"geo_footprint": document["footprint"]})
            if query_shape is not None:
                if shape is None:
                    continue
                matches = {
                    "intersects": shape.intersects(query_shape),
                    "within": shape.within(query_shape),
                    "contains": shape.contains(query_shape),
                }[query.spatial_relation]
                if not matches:
                    continue
            if distance_shape is not None:
                if shape is None or _centroid_distance_m(shape, distance_shape) > query.distance_m:
                    continue
            score = (
                _centroid_distance_m(shape, nearest_shape)
                if shape is not None and nearest_shape is not None
                else 0.0
            )
            rows.append((score, record))
        rows.sort(key=lambda item: (item[0], item[1].source_id))
        return [self._hit(record) for _, record in rows[: query.limit]]

    def export_snapshot(
        self,
        request: SnapshotRequest,
        workspace: SnapshotWorkspace,
    ) -> SnapshotManifest:
        if request.collection != self.collection:
            raise ValueError("snapshot collection does not match catalog")
        documents = [
            {
                **self._document(record),
                "created_at": self._created_at[record.source_id],
                "updated_at": self._updated_at[record.source_id],
            }
            for record in self._records.values()
            if _matches_filter(self._document(record), request.filters)
        ]
        documents.sort(key=lambda item: (item["collection"], item["source_id"]))

        def pages():
            for start in range(0, len(documents), request.page_size):
                yield documents[start : start + request.page_size]

        return workspace.publish(request, pages())

    def count(self, flt: dict[str, Any] | None = None) -> int:
        validate_factual_fields(flt or {})
        return sum(
            _matches_filter(self._document(record), flt or {}) for record in self._records.values()
        )

    def collection_counts(self, *, limit: int = 64, after: str = "") -> dict[str, int]:
        if limit < 1:
            raise ValueError("collection count limit must be positive")
        count = len(self._records)
        return {self.collection: count} if count and self.collection > after else {}

    def statistics(self) -> dict[str, Any]:
        documents = [self._document(record) for record in self._records.values()]
        bounds = [
            value
            for document in documents
            if isinstance((value := document["metadata"].get("geo_bbox")), (list, tuple))
            and len(value) == 4
        ]
        acquired_start = [
            document["acquired_start"]
            for document in documents
            if document["acquired_start"] is not None
        ]
        acquired_end = [
            document["acquired_end"]
            for document in documents
            if document["acquired_end"] is not None
        ]
        return {
            "record_count": len(documents),
            "bounds": (
                min(float(value[0]) for value in bounds),
                min(float(value[1]) for value in bounds),
                max(float(value[2]) for value in bounds),
                max(float(value[3]) for value in bounds),
            )
            if bounds
            else None,
            "acquired_min": min(acquired_start) if acquired_start else None,
            "acquired_max": max(acquired_end) if acquired_end else None,
        }

    def facet(
        self,
        field: str,
        *,
        flt: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[FacetValue]:
        validate_factual_fields([field, *(flt or {})])
        counts: dict[Any, int] = {}
        for record in self._records.values():
            document = self._document(record)
            if not _matches_filter(document, flt or {}):
                continue
            value = document.get(field)
            if value is not None:
                counts[value] = counts.get(value, 0) + 1
        ranked = [
            FacetValue(value=value, count=count)
            for value, count in sorted(
                counts.items(),
                key=lambda item: (-item[1], str(item[0])),
            )
        ]
        return ranked[:limit]

    def embedding_record_count(self, created_before):
        return sum(value <= created_before for value in self._created_at.values())

    def source_watermark(self):
        """Offline counterpart of the authoritative catalog change counter."""
        return str(self._revision)

    def workflow_records(self, *, after_id=None, limit=256, filters=None, created_before=None):
        validate_factual_fields(filters or {})
        ids = sorted(
            key
            for key, record in self._records.items()
            if (after_id is None or key > after_id)
            and (created_before is None or self._created_at[key] <= created_before)
            and _matches_filter(self._document(record), filters or {})
        )
        return [self._hit(self._records[key]) for key in ids[:limit]]

    def scroll(
        self,
        *,
        limit: int = 100,
        offset: Any = None,
        flt: dict[str, Any] | None = None,
        order_by: str | None = None,
        descending: bool = False,
    ) -> tuple[list[SearchHit], Any]:
        validate_factual_fields(flt or {})
        records = [
            record
            for record in self._records.values()
            if _matches_filter(self._document(record), flt or {})
        ]

        def sort_value(record: SpatialRecord) -> Any:
            document = self._document(record)
            field = order_by or "source_id"
            value: Any = document.get(field)
            if value is None:
                value = document["metadata"]
                for part in field.split("."):
                    if not isinstance(value, dict):
                        return None
                    value = value.get(part)
            return value

        populated = [item for item in records if sort_value(item) is not None]
        missing = [item for item in records if sort_value(item) is None]
        populated.sort(key=lambda item: (sort_value(item), item.source_id), reverse=descending)
        missing.sort(key=lambda item: item.source_id)
        records = populated + missing
        start = int(offset or 0)
        page = records[start : start + limit]
        next_offset = start + len(page) if len(page) == limit else None
        return [self._hit(record) for record in page], next_offset

    def get_records(self, source_ids: list[str]) -> list[SearchHit]:
        return [
            self._hit(self._records[source_id])
            for source_id in source_ids
            if source_id in self._records
        ]

    def filter_source_ids(
        self,
        source_ids: list[str],
        flt: dict[str, Any] | None = None,
    ) -> set[str]:
        validate_factual_fields(flt or {})
        return {
            source_id
            for source_id in source_ids
            if source_id in self._records
            and _matches_filter(self._document(self._records[source_id]), flt or {})
        }

    def refresh_coverage(self, *, resolution: int = 5) -> int:
        return 0

    def coverage_candidates(
        self,
        *,
        resolution: int = 5,
        limit: int = 20,
        flt: dict[str, Any] | None = None,
    ) -> list[FacetValue]:
        return self.facet(f"h3_r{resolution}", flt=flt, limit=limit)

    def records_for_cell(
        self,
        cell: str,
        *,
        flt: dict[str, Any] | None = None,
        limit: int = 5000,
    ) -> tuple[list[SearchHit], bool]:
        rows, _ = self.scroll(limit=limit + 1, flt={**(flt or {}), "h3_r5": cell})
        return rows[:limit], len(rows) > limit

    def _hit(self, record: SpatialRecord) -> SearchHit:
        document = self._document(record)
        payload = {
            **document["metadata"],
            **{key: value for key, value in document.items() if key != "metadata"},
            "geo_footprint": document["footprint"],
            "path": document["source_locator"] or record.source_id,
            "raster": document["source_locator"] or record.source_id,
        }
        return SearchHit(id=record.source_id, score=0.0, payload=payload)


def _as_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=UTC)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


def _matches_filter(document: dict[str, Any], filters: dict[str, Any]) -> bool:
    for field_name, condition in filters.items():
        value = document.get(field_name, document["metadata"].get(field_name))
        if value is None and "." in field_name:
            value = document["metadata"]
            for part in field_name.split("."):
                if not isinstance(value, dict):
                    value = None
                    break
                value = value.get(part)
        if isinstance(condition, dict) and "exists" in condition:
            if (value is not None) != bool(condition["exists"]):
                return False
        elif isinstance(condition, dict):
            for operator, expected in condition.items():
                if value is None:
                    return False
                if operator == "contains" and str(expected).casefold() not in str(value).casefold():
                    return False
                if operator == "one_of" and value not in expected:
                    return False
                if operator == "gte" and not value >= expected:
                    return False
                if operator == "lte" and not value <= expected:
                    return False
                if operator == "gt" and not value > expected:
                    return False
                if operator == "lt" and not value < expected:
                    return False
        elif value != condition:
            return False
    return True


def _centroid_distance_m(left: Any, right: Any) -> float:
    from pyproj import Geod

    left_center = left.centroid
    right_center = right.centroid
    _, _, distance = Geod(ellps="WGS84").inv(
        left_center.x,
        left_center.y,
        right_center.x,
        right_center.y,
    )
    return abs(float(distance))
