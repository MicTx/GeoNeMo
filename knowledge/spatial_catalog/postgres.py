# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PostGIS-backed authoritative image catalog."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

from .base import SpatialPatch, SpatialQuery, SpatialRecord, validate_factual_fields
from .geometry import (
    footprint_from_payload,
    geodesic_area_km2,
    geometry_mapping,
    intersecting_h3_cells,
    shape_from_payload,
)
from .snapshot import SnapshotManifest, SnapshotRequest, SnapshotWorkspace
from .types import FacetValue, SearchHit

_FACET_COLUMNS = {
    "product",
    "modality",
    "sensor",
    "location_id",
    "port",
    "scene_id",
    "platform",
}
_ORDER_COLUMNS = {
    "acquired_start_ts": "acquired_start",
    "acquired_end_ts": "acquired_end",
    "geo_minx": "geo_minx",
    "geo_miny": "geo_miny",
    "geo_maxx": "geo_maxx",
    "geo_maxy": "geo_maxy",
}
_HIT_SELECT = (
    "source_id, raster, metadata, ST_AsGeoJSON(footprint)::jsonb, "
    "geometry_basis, horizontal_accuracy_m, footprint_area_km2, "
    "source_locator, source_checksum, acquired_start, acquired_end, scene_id, "
    "platform, sensor, modality, product, quality_flags, created_at, updated_at"
)


class PostgresSpatialCatalog:
    authoritative_geometry = True
    coverage_counts_are_upper_bounds = True

    def __init__(self, dsn: str, *, collection: str) -> None:
        self.dsn = dsn
        self.collection = collection
        self._schema_ready = False

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "PostGIS catalog requires the 'gkb' extra: uv pip install -e '.[gkb]'"
            ) from exc
        return psycopg.connect(self.dsn)

    def ping(self) -> bool:
        try:
            self.verify_schema()
            return True
        except Exception:  # noqa: BLE001
            return False

    def verify_schema(self) -> None:
        """Verify the catalog schema without running migrations or other DDL."""

        if self._schema_ready:
            return
        required_columns = (
            "collection",
            "source_id",
            "footprint",
            "coverage_r5_cells",
            "source_locator",
            "source_checksum",
            "platform",
            "created_at",
        )
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    to_regclass('catalog.image_records')::text,
                    to_regclass('catalog.coverage_cells')::text,
                    (
                        SELECT count(*)
                        FROM information_schema.columns
                        WHERE table_schema = 'catalog'
                          AND table_name = 'image_records'
                          AND column_name = ANY(%s)
                    ),
                    EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'postgis')
                """,
                (list(required_columns),),
            ).fetchone()
        if (
            not row
            or row[0] is None
            or row[1] is None
            or int(row[2]) != len(required_columns)
            or not row[3]
        ):
            raise ConnectionError(
                "catalog schema is unavailable or incompatible; "
                "run 'geonemo-services database migrate'"
            )
        self._schema_ready = True

    def schema_exists(self) -> bool:
        """Read-only probe used by migration dry runs."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT to_regclass('catalog.image_records') IS NOT NULL"
                ).fetchone()
            return bool(row and row[0])
        except Exception:  # noqa: BLE001
            return False

    def storage_stats(self) -> dict[str, int]:
        """Read-only relation size report for migration comparisons."""
        if not self.schema_exists():
            return {"image_records_bytes": 0, "coverage_cells_bytes": 0}
        with self._connect() as conn:
            row = conn.execute(
                "SELECT pg_total_relation_size('catalog.image_records'), "
                "pg_total_relation_size('catalog.coverage_cells')"
            ).fetchone()
        return {
            "image_records_bytes": int(row[0]),
            "coverage_cells_bytes": int(row[1]),
        }

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS postgis")
            conn.execute("CREATE SCHEMA IF NOT EXISTS catalog")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS catalog.image_records (
                    collection            text NOT NULL,
                    source_id             text NOT NULL,
                    raster                text,
                    source_locator        text,
                    source_checksum       text,
                    scene_id              text,
                    platform              text,
                    product               text,
                    modality              text,
                    sensor                text,
                    location_id           text,
                    port                  text,
                    acquired_start        timestamptz,
                    acquired_end          timestamptz,
                    acquisition_range     tstzrange GENERATED ALWAYS AS (
                        tstzrange(
                            CASE
                                WHEN acquired_start IS NOT NULL AND acquired_end IS NOT NULL
                                THEN LEAST(acquired_start, acquired_end)
                                ELSE acquired_start
                            END,
                            CASE
                                WHEN acquired_start IS NOT NULL AND acquired_end IS NOT NULL
                                THEN GREATEST(acquired_start, acquired_end)
                                ELSE acquired_end
                            END,
                            '[]'
                        )
                    ) STORED,
                    footprint             geometry(Geometry, 4326),
                    geo_minx              double precision,
                    geo_miny              double precision,
                    geo_maxx              double precision,
                    geo_maxy              double precision,
                    coverage_r5           text,
                    coverage_r5_cells     text[] NOT NULL DEFAULT '{}',
                    footprint_area_km2    double precision,
                    geometry_basis        text NOT NULL DEFAULT 'bbox_fallback',
                    horizontal_accuracy_m double precision,
                    quality_flags         text[] NOT NULL DEFAULT '{}',
                    metadata              jsonb NOT NULL DEFAULT '{}',
                    created_at            timestamptz NOT NULL DEFAULT now(),
                    updated_at            timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (collection, source_id)
                )
                """
            )
            for sql in (
                "ALTER TABLE catalog.image_records ADD COLUMN IF NOT EXISTS source_locator text",
                "ALTER TABLE catalog.image_records ADD COLUMN IF NOT EXISTS source_checksum text",
                "ALTER TABLE catalog.image_records ADD COLUMN IF NOT EXISTS platform text",
                "ALTER TABLE catalog.image_records "
                "ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now()",
                "ALTER TABLE catalog.image_records "
                "ADD COLUMN IF NOT EXISTS coverage_r5_cells text[] NOT NULL DEFAULT '{}'",
            ):
                conn.execute(sql)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS catalog.coverage_cells (
                    collection     text NOT NULL,
                    resolution     smallint NOT NULL,
                    cell           text NOT NULL,
                    modality       text NOT NULL DEFAULT '',
                    product        text NOT NULL DEFAULT '',
                    time_bucket    date NOT NULL DEFAULT DATE '0001-01-01',
                    record_count   bigint NOT NULL,
                    refreshed_at   timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (
                        collection, resolution, cell, modality, product, time_bucket
                    )
                )
                """
            )
            for sql in (
                "CREATE INDEX IF NOT EXISTS idx_catalog_footprint "
                "ON catalog.image_records USING GIST (footprint)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_time "
                "ON catalog.image_records USING GIST (acquisition_range)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_collection "
                "ON catalog.image_records (collection)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_scene "
                "ON catalog.image_records (collection, scene_id)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_product "
                "ON catalog.image_records (collection, product)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_modality "
                "ON catalog.image_records (collection, modality)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_sensor "
                "ON catalog.image_records (collection, sensor)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_platform "
                "ON catalog.image_records (collection, platform)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_location "
                "ON catalog.image_records (collection, location_id)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_port "
                "ON catalog.image_records (collection, port)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_acquired "
                "ON catalog.image_records (collection, acquired_start DESC)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_footprint_geography "
                "ON catalog.image_records USING GIST ((footprint::geography))",
                "CREATE INDEX IF NOT EXISTS idx_catalog_coverage_r5 "
                "ON catalog.image_records (collection, coverage_r5)",
                "CREATE INDEX IF NOT EXISTS idx_catalog_coverage_r5_cells "
                "ON catalog.image_records USING GIN (coverage_r5_cells)",
            ):
                conn.execute(sql)
            from geonemo.core.events.catalog import apply_catalog_events

            apply_catalog_events(conn)
        self._schema_ready = True

    @staticmethod
    def _timestamp(value: Any) -> datetime | None:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=UTC)
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), tz=UTC)
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
            except ValueError:
                return None
        return None

    def upsert_many(self, records: list[SpatialRecord]) -> int:
        if not records:
            return 0
        if any(record.collection != self.collection for record in records):
            raise ValueError("record collection does not match catalog")
        self.verify_schema()
        from psycopg.types.json import Jsonb

        sql = """
            INSERT INTO catalog.image_records (
                collection, source_id, raster, source_locator, source_checksum,
                scene_id, platform, product, modality, sensor, location_id, port,
                acquired_start, acquired_end, footprint,
                geo_minx, geo_miny, geo_maxx, geo_maxy, coverage_r5,
                coverage_r5_cells, footprint_area_km2, geometry_basis,
                horizontal_accuracy_m, quality_flags, metadata
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326),
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
            ON CONFLICT (collection, source_id) DO UPDATE SET
                raster=EXCLUDED.raster, source_locator=EXCLUDED.source_locator,
                source_checksum=EXCLUDED.source_checksum, scene_id=EXCLUDED.scene_id,
                platform=EXCLUDED.platform,
                product=EXCLUDED.product, modality=EXCLUDED.modality,
                sensor=EXCLUDED.sensor, location_id=EXCLUDED.location_id,
                port=EXCLUDED.port, acquired_start=EXCLUDED.acquired_start,
                acquired_end=EXCLUDED.acquired_end, footprint=EXCLUDED.footprint,
                geo_minx=EXCLUDED.geo_minx, geo_miny=EXCLUDED.geo_miny,
                geo_maxx=EXCLUDED.geo_maxx, geo_maxy=EXCLUDED.geo_maxy,
                coverage_r5=EXCLUDED.coverage_r5,
                coverage_r5_cells=EXCLUDED.coverage_r5_cells,
                footprint_area_km2=EXCLUDED.footprint_area_km2,
                geometry_basis=EXCLUDED.geometry_basis,
                horizontal_accuracy_m=EXCLUDED.horizontal_accuracy_m,
                quality_flags=EXCLUDED.quality_flags,
                metadata=EXCLUDED.metadata,
                updated_at=now()
        """
        params = []
        source_ids = [record.source_id for record in records]
        old_cells: set[str] = set()
        self.verify_schema()
        with self._connect() as conn:
            for cells, center_cell in conn.execute(
                "SELECT coverage_r5_cells, coverage_r5 FROM catalog.image_records "
                "WHERE collection = %s AND source_id = ANY(%s)",
                (self.collection, source_ids),
            ).fetchall():
                old_cells.update(cells or [])
                if center_cell:
                    old_cells.add(center_cell)
        new_cells: set[str] = set()
        for record in records:
            payload = {
                key: value for key, value in record.payload.items() if key != "vector_status"
            }
            footprint = record.footprint
            basis = record.geometry_basis
            if footprint is None:
                footprint, basis = footprint_from_payload(payload)
            shape, normalized_basis = shape_from_payload(
                {**payload, "geo_footprint": footprint} if footprint else payload
            )
            if shape is not None:
                footprint = geometry_mapping(shape)
                if normalized_basis == "bbox_fallback":
                    basis = normalized_basis
            bbox = list(shape.bounds) if shape is not None else [None] * 4
            coverage_r5 = None
            coverage_r5_cells: list[str] = []
            if shape is not None:
                import h3

                center = shape.centroid
                coverage_r5 = h3.latlng_to_cell(center.y, center.x, 5)
                coverage_r5_cells = intersecting_h3_cells(shape, 5) or [coverage_r5]
                new_cells.update(coverage_r5_cells)
            params.append(
                (
                    record.collection,
                    record.source_id,
                    payload.get("raster") or payload.get("path"),
                    record.source_locator
                    or payload.get("source_locator")
                    or payload.get("raster")
                    or payload.get("path"),
                    record.source_checksum or payload.get("source_checksum"),
                    record.scene_id or payload.get("scene_id"),
                    record.platform or payload.get("platform"),
                    record.product or payload.get("product"),
                    record.modality or payload.get("modality"),
                    record.sensor or payload.get("sensor"),
                    payload.get("location_id"),
                    payload.get("port"),
                    record.acquired_start
                    or self._timestamp(
                        payload.get("acquired_start_ts") or payload.get("acquired_start")
                    ),
                    record.acquired_end
                    or self._timestamp(
                        payload.get("acquired_end_ts") or payload.get("acquired_end")
                    ),
                    json.dumps(footprint) if footprint else None,
                    *bbox,
                    coverage_r5,
                    coverage_r5_cells,
                    geodesic_area_km2(shape),
                    basis,
                    record.horizontal_accuracy_m
                    if record.horizontal_accuracy_m is not None
                    else payload.get("horizontal_accuracy_m"),
                    list(record.quality_flags or payload.get("catalog_quality_flags") or []),
                    Jsonb(payload),
                )
            )
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(sql, params)
        self._refresh_coverage_cells(old_cells | new_cells, resolution=5)
        return len(records)

    def replace_many(self, records: list[SpatialRecord]) -> int:
        """Authoritatively replace factual fields for existing identities."""
        return self.upsert_many(records)

    def patch_many(self, patches: list[SpatialPatch]) -> int:
        """Apply explicit presence-aware changes without default-null overwrite."""
        if not patches:
            return 0
        self.verify_schema()
        from psycopg.types.json import Jsonb

        columns = {
            "source_locator": "source_locator",
            "source_checksum": "source_checksum",
            "acquired_start": "acquired_start",
            "acquired_end": "acquired_end",
            "scene_id": "scene_id",
            "platform": "platform",
            "sensor": "sensor",
            "modality": "modality",
            "product": "product",
            "geometry_basis": "geometry_basis",
            "horizontal_accuracy_m": "horizontal_accuracy_m",
            "quality_flags": "quality_flags",
            "metadata": "metadata",
        }
        changed = 0
        with self._connect() as conn:
            for patch in patches:
                if patch.collection != self.collection:
                    raise ValueError("patch collection does not match catalog")
                assignments: list[str] = []
                values: list[Any] = []
                footprint_changed = "footprint" in patch.present
                for field_name in sorted(patch.present):
                    value = patch.values[field_name]
                    if field_name == "footprint":
                        assignments.append("footprint=ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)")
                        values.append(json.dumps(value) if value is not None else None)
                    elif field_name == "metadata":
                        assignments.append("metadata=%s")
                        values.append(
                            Jsonb(
                                {
                                    key: item
                                    for key, item in (value or {}).items()
                                    if key != "vector_status"
                                }
                            )
                        )
                    elif field_name == "quality_flags":
                        assignments.append("quality_flags=%s")
                        values.append(list(value or ()))
                    elif field_name in {"acquired_start", "acquired_end"}:
                        assignments.append(f"{columns[field_name]}=%s")
                        values.append(self._timestamp(value) if value is not None else None)
                    else:
                        if (
                            field_name == "horizontal_accuracy_m"
                            and value is not None
                            and (
                                not isinstance(value, (int, float))
                                or not math.isfinite(value)
                                or value < 0
                            )
                        ):
                            raise ValueError(
                                "horizontal_accuracy_m must be finite and non-negative"
                            )
                        assignments.append(f"{columns[field_name]}=%s")
                        values.append(value)
                if not assignments:
                    continue
                assignments.append("updated_at=now()")
                values.extend([self.collection, patch.source_id])
                result = conn.execute(
                    "UPDATE catalog.image_records SET "
                    + ", ".join(assignments)
                    + " WHERE collection=%s AND source_id=%s",
                    values,
                )
                if result.rowcount != 1:
                    raise KeyError(f"unknown source_id: {patch.source_id}")
                if footprint_changed:
                    conn.execute(
                        """
                        UPDATE catalog.image_records SET
                            geo_minx=ST_XMin(ST_Envelope(footprint)),
                            geo_miny=ST_YMin(ST_Envelope(footprint)),
                            geo_maxx=ST_XMax(ST_Envelope(footprint)),
                            geo_maxy=ST_YMax(ST_Envelope(footprint)),
                            footprint_area_km2=CASE
                                WHEN footprint IS NULL THEN 0
                                ELSE ST_Area(footprint::geography) / 1000000.0
                            END
                        WHERE collection=%s AND source_id=%s
                        """,
                        (self.collection, patch.source_id),
                    )
                changed += 1
        return changed

    def _refresh_coverage_cells(self, cells: set[str], *, resolution: int) -> int:
        if not cells:
            return 0
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM catalog.coverage_cells "
                "WHERE collection = %s AND resolution = %s AND cell = ANY(%s)",
                (self.collection, resolution, list(cells)),
            )
            conn.execute(
                "INSERT INTO catalog.coverage_cells "
                "(collection, resolution, cell, modality, product, time_bucket, record_count) "
                "SELECT collection, %s, coverage.cell, COALESCE(modality, ''), "
                "COALESCE(product, ''), "
                "COALESCE(date_trunc('month', acquired_start)::date, DATE '0001-01-01'), "
                "count(*) FROM catalog.image_records "
                "CROSS JOIN LATERAL unnest("
                "CASE WHEN cardinality(coverage_r5_cells) > 0 "
                "THEN coverage_r5_cells ELSE ARRAY[coverage_r5] END"
                ") AS coverage(cell) "
                "WHERE collection = %s AND coverage.cell = ANY(%s) "
                "GROUP BY collection, coverage.cell, modality, product, "
                "date_trunc('month', acquired_start)::date",
                (resolution, self.collection, list(cells)),
            )
        return len(cells)

    def _where(self, flt: dict[str, Any] | None) -> tuple[str, list[Any]]:
        clauses = ["collection = %s"]
        params: list[Any] = [self.collection]
        filters = flt or {}
        validate_factual_fields(filters)
        spatial_keys = {"geo_minx", "geo_miny", "geo_maxx", "geo_maxy"}
        spatial_envelope_applied = False
        if spatial_keys.issubset(filters):
            minx = filters["geo_maxx"].get("gte")
            miny = filters["geo_maxy"].get("gte")
            maxx = filters["geo_minx"].get("lte")
            maxy = filters["geo_miny"].get("lte")
            if None not in (minx, miny, maxx, maxy):
                clauses.append(
                    "footprint && ST_MakeEnvelope(%s, %s, %s, %s, 4326) "
                    "AND ST_Intersects("
                    "footprint, ST_MakeEnvelope(%s, %s, %s, %s, 4326))"
                )
                params.extend([minx, miny, maxx, maxy, minx, miny, maxx, maxy])
                spatial_envelope_applied = True
        start_condition = filters.get("acquired_end_ts")
        end_condition = filters.get("acquired_start_ts")
        query_start = start_condition.get("gte") if isinstance(start_condition, dict) else None
        query_end = end_condition.get("lte") if isinstance(end_condition, dict) else None
        if query_start is not None or query_end is not None:
            clauses.append(
                "acquisition_range && "
                "tstzrange("
                "COALESCE(to_timestamp(%s), '-infinity'::timestamptz), "
                "COALESCE(to_timestamp(%s), 'infinity'::timestamptz), '[]')"
            )
            params.extend([query_start, query_end])
        ranges = {
            "acquired_start_ts": "EXTRACT(EPOCH FROM acquired_start)",
            "acquired_end_ts": "EXTRACT(EPOCH FROM acquired_end)",
            "geo_minx": "geo_minx",
            "geo_miny": "geo_miny",
            "geo_maxx": "geo_maxx",
            "geo_maxy": "geo_maxy",
        }
        for key, condition in filters.items():
            if key in spatial_keys and spatial_envelope_applied:
                continue
            if key in _FACET_COLUMNS:
                if isinstance(condition, dict) and "exists" in condition:
                    clauses.append(f"{key} IS {'NOT ' if condition['exists'] else ''}NULL")
                elif isinstance(condition, dict) and condition.get("contains") is not None:
                    clauses.append(f"{key} ILIKE %s")
                    params.append(f"%{condition['contains']}%")
                elif isinstance(condition, dict) and condition.get("one_of") is not None:
                    clauses.append(f"{key} = ANY(%s)")
                    params.append([str(value) for value in condition["one_of"]])
                else:
                    clauses.append(f"{key} = %s")
                    params.append(condition)
            elif key in ranges and isinstance(condition, dict):
                if "exists" in condition:
                    clauses.append(f"{ranges[key]} IS {'NOT ' if condition['exists'] else ''}NULL")
                    continue
                for op, sql_op in (("gte", ">="), ("lte", "<="), ("gt", ">"), ("lt", "<")):
                    if (key == "acquired_end_ts" and op == "gte" and query_start is not None) or (
                        key == "acquired_start_ts" and op == "lte" and query_end is not None
                    ):
                        continue
                    if condition.get(op) is not None:
                        clauses.append(f"{ranges[key]} {sql_op} %s")
                        params.append(condition[op])
            elif key == "source_id":
                if isinstance(condition, dict) and condition.get("contains") is not None:
                    clauses.append("source_id ILIKE %s")
                    params.append(f"%{condition['contains']}%")
                elif isinstance(condition, dict) and condition.get("one_of") is not None:
                    clauses.append("source_id = ANY(%s)")
                    params.append([str(value) for value in condition["one_of"]])
                else:
                    clauses.append("source_id = %s")
                    params.append(condition)
            elif key in {"h3_r5", "h3_r7"} and not isinstance(condition, dict):
                clauses.append("(metadata -> %s) ? %s")
                params.extend([key, str(condition)])
            else:
                # Less common fields remain queryable from JSON metadata.
                if isinstance(condition, dict) and "exists" in condition:
                    clauses.append(
                        "metadata #> %s IS NOT NULL"
                        if condition["exists"]
                        else "metadata #> %s IS NULL"
                    )
                    params.append(key.split("."))
                elif isinstance(condition, dict):
                    if condition.get("contains") is not None:
                        clauses.append("metadata #>> %s ILIKE %s")
                        params.extend([key.split("."), f"%{condition['contains']}%"])
                    if condition.get("one_of") is not None:
                        clauses.append("metadata #>> %s = ANY(%s)")
                        params.extend(
                            [key.split("."), [str(value) for value in condition["one_of"]]]
                        )
                    for op, sql_op in (
                        ("gte", ">="),
                        ("lte", "<="),
                        ("gt", ">"),
                        ("lt", "<"),
                    ):
                        if condition.get(op) is not None:
                            clauses.append(
                                "jsonb_typeof(metadata #> %s) = 'number' "
                                f"AND (metadata #>> %s)::double precision {sql_op} %s"
                            )
                            params.extend([key.split("."), key.split("."), condition[op]])
                elif not isinstance(condition, dict):
                    clauses.append("metadata #>> %s = %s")
                    params.extend([key.split("."), str(condition)])
        return " AND ".join(clauses), params

    def count(self, flt: dict[str, Any] | None = None) -> int:
        self.verify_schema()
        where, params = self._where(flt)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT count(*) FROM catalog.image_records WHERE {where}",
                params,
            ).fetchone()
        return int(row[0] if row else 0)

    def collection_counts(self, *, limit: int = 64, after: str = "") -> dict[str, int]:
        """List authoritative non-empty collections without relying on process state.

        In name order, starting after ``after``, so a caller can page through them.
        """

        if not 1 <= limit <= 1000:
            raise ValueError("collection count limit must be between 1 and 1000")
        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT collection, count(*)
                FROM catalog.image_records
                WHERE collection COLLATE "C" > %s
                GROUP BY collection
                ORDER BY collection COLLATE "C"
                LIMIT %s
                """,
                (after, limit),
            ).fetchall()
        return {str(collection): int(count) for collection, count in rows}

    def statistics(self) -> dict[str, Any]:
        self.verify_schema()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT count(*), min(geo_minx), min(geo_miny), max(geo_maxx),
                       max(geo_maxy), min(acquired_start), max(acquired_end)
                FROM catalog.image_records WHERE collection = %s
                """,
                (self.collection,),
            ).fetchone()
        if row is None:
            return {"record_count": 0, "bounds": None, "acquired_min": None, "acquired_max": None}
        bounds = (
            tuple(float(value) for value in row[1:5])
            if all(value is not None for value in row[1:5])
            else None
        )
        return {
            "record_count": int(row[0]),
            "bounds": bounds,
            "acquired_min": row[5],
            "acquired_max": row[6],
        }

    def facet(
        self,
        field: str,
        *,
        flt: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[FacetValue]:
        validate_factual_fields([field])
        self.verify_schema()
        where, params = self._where(flt)
        if field in _FACET_COLUMNS:
            query = (
                f"SELECT {field}, count(*) FROM catalog.image_records "
                f"WHERE {where} AND {field} IS NOT NULL "
                f"GROUP BY {field} ORDER BY count(*) DESC, {field} LIMIT %s"
            )
            query_params = [*params, limit]
        elif field in {"h3_r5", "h3_r7"}:
            query = (
                "SELECT cell.value, count(*) FROM catalog.image_records "
                "CROSS JOIN LATERAL jsonb_array_elements_text("
                "CASE WHEN jsonb_typeof(metadata -> %s) = 'array' "
                "THEN metadata -> %s ELSE jsonb_build_array(metadata ->> %s) END"
                ") AS cell(value) "
                f"WHERE {where} AND metadata ? %s "
                "GROUP BY cell.value ORDER BY count(*) DESC, cell.value LIMIT %s"
            )
            query_params = [field, field, field, *params, field, limit]
        else:
            query = (
                "SELECT metadata ->> %s AS value, count(*) FROM catalog.image_records "
                f"WHERE {where} AND metadata ? %s "
                "GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT %s"
            )
            query_params = [field, *params, field, limit]
        with self._connect() as conn:
            rows = conn.execute(query, query_params).fetchall()
        return [FacetValue(value=row[0], count=int(row[1])) for row in rows]

    @staticmethod
    def _row_hit(row: Any) -> SearchHit:
        payload = {key: value for key, value in (row[2] or {}).items() if key != "vector_status"}
        source_locator = row[7] or row[1] or payload.get("source_locator")
        payload.update(
            source_id=row[0],
            source_locator=source_locator,
            source_checksum=row[8],
            path=payload.get("path") or source_locator or row[0],
            raster=row[1] or source_locator or payload.get("raster") or row[0],
            geo_footprint=row[3],
            geometry_basis=row[4],
            horizontal_accuracy_m=row[5],
            footprint_area_km2=row[6],
            acquired_start=row[9],
            acquired_end=row[10],
            acquired_start_ts=row[9].timestamp() if row[9] is not None else None,
            acquired_end_ts=row[10].timestamp() if row[10] is not None else None,
            scene_id=row[11],
            platform=row[12],
            sensor=row[13],
            modality=row[14],
            product=row[15],
            catalog_quality_flags=list(row[16] or ()),
            created_at=row[17],
            updated_at=row[18],
        )
        return SearchHit(id=row[0], score=0.0, payload=payload)

    def query_records(self, query: SpatialQuery) -> list[SearchHit]:
        """Run an indexed factual query without persisting its geometry."""
        self.verify_schema()
        clauses = ["collection = %s"]
        params: list[Any] = [self.collection]
        if query.source_ids:
            clauses.append("source_id = ANY(%s)")
            params.append(list(query.source_ids))
        if query.filename is not None:
            clauses.append("metadata ->> 'filename' = %s")
            params.append(query.filename)
        if query.text and query.text.strip():
            # Position performs literal substring matching: % and _ are not patterns.
            clauses.append(
                "strpos(lower(COALESCE(metadata ->> '_collection_search_text', '')), %s) > 0"
            )
            params.append(query.text.strip().casefold())
        presence_columns = {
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
        }
        for field_name in query.require_fields:
            if field_name not in presence_columns:
                raise ValueError(f"unsupported required factual field: {field_name}")
            clauses.append(f"{field_name} IS NOT NULL")
        for field_name, value in query.facets.items():
            if field_name not in _FACET_COLUMNS:
                raise ValueError(f"unsupported indexed facet: {field_name}")
            clauses.append(f"{field_name} = %s")
            params.append(value)
        if query.acquired_start is not None or query.acquired_end is not None:
            clauses.append(
                "acquisition_range && tstzrange("
                "COALESCE(%s::timestamptz, '-infinity'::timestamptz), "
                "COALESCE(%s::timestamptz, 'infinity'::timestamptz), '[]')"
            )
            params.extend([query.acquired_start, query.acquired_end])
        if query.aoi is not None:
            geometry_sql = "ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)"
            predicates = {
                "intersects": (
                    f"footprint && {geometry_sql} AND ST_Intersects(footprint, {geometry_sql})"
                ),
                "within": (
                    f"footprint && {geometry_sql} AND ST_CoveredBy(footprint, {geometry_sql})"
                ),
                "contains": f"footprint && {geometry_sql} AND ST_Covers(footprint, {geometry_sql})",
            }
            clauses.append(predicates[query.spatial_relation])
            encoded = json.dumps(query.aoi)
            params.extend([encoded, encoded])
        if query.distance_from is not None:
            clauses.append(
                "ST_DWithin("
                "footprint::geography, "
                "ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)::geography, %s)"
            )
            params.extend([json.dumps(query.distance_from), query.distance_m])
        order = "source_id"
        if query.nearest_to is not None:
            clauses.append("footprint IS NOT NULL")
            order = "footprint <-> ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326), source_id"
            order_param = json.dumps(query.nearest_to)
        else:
            order_param = None
        query_params = list(params)
        if order_param is not None:
            query_params.append(order_param)
        query_params.append(query.limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_HIT_SELECT} FROM catalog.image_records "
                f"WHERE {' AND '.join(clauses)} ORDER BY {order} LIMIT %s",
                query_params,
            ).fetchall()
        return [self._row_hit(row) for row in rows]

    def export_snapshot(
        self,
        request: SnapshotRequest,
        workspace: SnapshotWorkspace,
    ) -> SnapshotManifest:
        """Export one MVCC-consistent factual view into a local workspace."""
        if request.collection != self.collection:
            raise ValueError("snapshot collection does not match catalog")
        self.verify_schema()
        where, base_params = self._where(request.filters)
        with self._connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")

            def pages():
                last_source_id = ""
                while True:
                    rows = conn.execute(
                        """
                        SELECT collection, source_id,
                            COALESCE(source_locator, raster),
                            source_checksum,
                            encode(
                                ST_AsEWKB(
                                    ST_Normalize(ST_Force2D(footprint)),
                                    'XDR'
                                ),
                                'hex'
                            ),
                            acquired_start, acquired_end, scene_id, platform,
                            sensor, modality, product, geometry_basis,
                            horizontal_accuracy_m, quality_flags, metadata,
                            created_at, updated_at
                        FROM catalog.image_records
                        WHERE """
                        + where
                        + " AND source_id > %s "
                        "ORDER BY collection, source_id LIMIT %s",
                        [*base_params, last_source_id, request.page_size],
                    ).fetchall()
                    if not rows:
                        break
                    page = [
                        {
                            "collection": row[0],
                            "source_id": row[1],
                            "source_locator": row[2],
                            "source_checksum": row[3],
                            "footprint": row[4],
                            "acquired_start": row[5],
                            "acquired_end": row[6],
                            "scene_id": row[7],
                            "platform": row[8],
                            "sensor": row[9],
                            "modality": row[10],
                            "product": row[11],
                            "geometry_basis": row[12],
                            "horizontal_accuracy_m": row[13],
                            "quality_flags": list(row[14] or ()),
                            "metadata": {
                                key: value
                                for key, value in (row[15] or {}).items()
                                if key != "vector_status"
                            },
                            "created_at": row[16],
                            "updated_at": row[17],
                        }
                        for row in rows
                    ]
                    yield page
                    last_source_id = str(rows[-1][1])

            manifest = workspace.publish(request, pages())
        return manifest

    def embedding_record_count(self, created_before):
        self.verify_schema()
        with self._connect() as conn:
            return conn.execute(
                "SELECT count(*) FROM catalog.image_records WHERE collection=%s AND created_at<=%s",
                (self.collection, created_before),
            ).fetchone()[0]

    def source_watermark(self):
        """Read the existing authoritative change counter without changing schemas."""
        self.verify_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision FROM catalog.event_revisions WHERE collection=%s",
                (self.collection,),
            ).fetchone()
        return str(row[0] if row else 0)

    def workflow_records(self, *, after_id=None, limit=256, filters=None, created_before=None):
        """Authoritative keyset scan; independent of mutable offset and embedding order."""
        self.verify_schema()
        where, params = self._where(filters)
        if created_before is not None:
            where += " AND created_at<=%s"
            params.append(created_before)
        if after_id is not None:
            where += " AND source_id>%s"
            params.append(after_id)
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_HIT_SELECT} FROM catalog.image_records WHERE {where} "
                "ORDER BY source_id LIMIT %s",
                params,
            ).fetchall()
        return [self._row_hit(row) for row in rows]

    def scroll(
        self,
        *,
        limit: int = 100,
        offset: Any = None,
        flt: dict[str, Any] | None = None,
        order_by: str | None = None,
        descending: bool = False,
    ) -> tuple[list[SearchHit], Any]:
        self.verify_schema()
        where, params = self._where(flt)
        start = int(offset or 0)
        direction = "DESC" if descending else "ASC"
        standard_orders = {
            **_ORDER_COLUMNS,
            "source_id": "source_id",
            "acquired_start": "acquired_start",
            "updated_at": "updated_at",
        }
        order = standard_orders.get(order_by or "")
        if order is None:
            path = (order_by or "source_id").split(".")
            order = (
                "CASE WHEN jsonb_typeof(metadata #> %s) = 'number' "
                "THEN (metadata #>> %s)::double precision END "
                f"{direction} NULLS LAST, metadata #>> %s {direction} NULLS LAST"
            )
            params.extend([path, path, path])
        order_clause = (
            f"{order} {direction} NULLS LAST, source_id ASC"
            if order in standard_orders.values()
            else f"{order}, source_id ASC"
        )
        params.extend([limit, start])
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_HIT_SELECT} FROM catalog.image_records WHERE {where} "
                f"ORDER BY {order_clause} LIMIT %s OFFSET %s",
                params,
            ).fetchall()
        hits = [self._row_hit(row) for row in rows]
        next_offset = start + len(hits) if len(hits) == limit else None
        return hits, next_offset

    def get_records(self, source_ids: list[str]) -> list[SearchHit]:
        if not source_ids:
            return []
        self.verify_schema()
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_HIT_SELECT} FROM catalog.image_records WHERE collection = %s "
                "AND source_id = ANY(%s)",
                (self.collection, source_ids),
            ).fetchall()
        return [self._row_hit(row) for row in rows]

    def filter_source_ids(
        self,
        source_ids: list[str],
        flt: dict[str, Any] | None = None,
    ) -> set[str]:
        if not source_ids:
            return set()
        self.verify_schema()
        where, params = self._where(flt)
        params.append(source_ids)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source_id FROM catalog.image_records "
                f"WHERE {where} AND source_id = ANY(%s)",
                params,
            ).fetchall()
        return {str(row[0]) for row in rows}

    def coverage_candidates(
        self,
        *,
        resolution: int = 5,
        limit: int = 20,
        flt: dict[str, Any] | None = None,
    ) -> list[FacetValue]:
        self.verify_schema()
        summary_fields = {
            "modality",
            "product",
            "acquired_start_ts",
            "acquired_end_ts",
        }
        if set(flt or {}) - summary_fields:
            where, query_params = self._where(flt)
            query_params.append(limit)
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT coverage.cell, count(*) FROM catalog.image_records "
                    "CROSS JOIN LATERAL unnest("
                    "CASE WHEN cardinality(coverage_r5_cells) > 0 "
                    "THEN coverage_r5_cells ELSE ARRAY[coverage_r5] END"
                    ") AS coverage(cell) "
                    f"WHERE {where} AND coverage.cell IS NOT NULL "
                    "GROUP BY coverage.cell "
                    "ORDER BY count(*) DESC, coverage.cell LIMIT %s",
                    query_params,
                ).fetchall()
            return [FacetValue(value=row[0], count=int(row[1])) for row in rows]
        clauses = ["collection = %s", "resolution = %s"]
        params: list[Any] = [self.collection, resolution]
        filters = flt or {}
        validate_factual_fields(filters)
        for field in ("modality", "product"):
            value = filters.get(field)
            if value is not None and not isinstance(value, dict):
                clauses.append(f"{field} = %s")
                params.append(str(value))
        start = filters.get("acquired_end_ts")
        if isinstance(start, dict) and start.get("gte") is not None:
            clauses.append("time_bucket >= date_trunc('month', to_timestamp(%s))::date")
            params.append(start["gte"])
        end = filters.get("acquired_start_ts")
        if isinstance(end, dict) and end.get("lte") is not None:
            clauses.append("time_bucket <= date_trunc('month', to_timestamp(%s))::date")
            params.append(end["lte"])
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT cell, sum(record_count) FROM catalog.coverage_cells "
                f"WHERE {' AND '.join(clauses)} "
                "GROUP BY cell ORDER BY sum(record_count) DESC, cell LIMIT %s",
                params,
            ).fetchall()
        return [FacetValue(value=row[0], count=int(row[1])) for row in rows]

    def coverage_bounds_complete(self) -> bool:
        """Whether every spatial row has conservative coarse-cell memberships."""
        self.verify_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT count(*) = 0 FROM catalog.image_records "
                "WHERE collection = %s AND footprint IS NOT NULL "
                "AND cardinality(coverage_r5_cells) = 0",
                (self.collection,),
            ).fetchone()
        return bool(row and row[0])

    def records_for_cell(
        self,
        cell: str,
        *,
        flt: dict[str, Any] | None = None,
        limit: int = 5000,
    ) -> tuple[list[SearchHit], bool]:
        """Retrieve a conservative H3-envelope region using the footprint index."""
        import h3

        self.verify_schema()
        boundary = h3.cell_to_boundary(cell)
        lons = [float(lon) for lat, lon in boundary]
        lats = [float(lat) for lat, lon in boundary]
        minx, miny, maxx, maxy = min(lons), min(lats), max(lons), max(lats)
        where, params = self._where(flt)
        params.extend([minx, miny, maxx, maxy, minx, miny, maxx, maxy, limit + 1])
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_HIT_SELECT} FROM catalog.image_records WHERE {where} "
                "AND footprint && ST_MakeEnvelope(%s, %s, %s, %s, 4326) "
                "AND ST_Intersects("
                "footprint, ST_MakeEnvelope(%s, %s, %s, %s, 4326)) "
                "ORDER BY source_id LIMIT %s",
                params,
            ).fetchall()
        return [self._row_hit(row) for row in rows[:limit]], len(rows) > limit

    def refresh_coverage(self, *, resolution: int = 5) -> int:
        """Refresh exact intersected-cell memberships and coarse summaries."""
        if resolution != 5:
            raise ValueError("Materialized coverage currently supports H3 resolution 5")
        self.verify_schema()
        cells: set[str] = set()
        last_source_id = ""
        while True:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT source_id, ST_AsGeoJSON(footprint)::jsonb, "
                    "coverage_r5, coverage_r5_cells "
                    "FROM catalog.image_records "
                    "WHERE collection = %s AND source_id > %s "
                    "ORDER BY source_id LIMIT 1000",
                    (self.collection, last_source_id),
                ).fetchall()
                if not rows:
                    break
                updates: list[tuple[list[str], str, str]] = []
                for source_id, footprint, center_cell, old_memberships in rows:
                    shape, _ = shape_from_payload({"geo_footprint": footprint})
                    memberships = intersecting_h3_cells(shape, resolution)
                    if not memberships and center_cell:
                        memberships = [center_cell]
                    cells.update(old_memberships or [])
                    cells.update(memberships)
                    updates.append((memberships, self.collection, source_id))
                with conn.cursor() as cur:
                    cur.executemany(
                        "UPDATE catalog.image_records SET coverage_r5_cells = %s "
                        "WHERE collection = %s AND source_id = %s",
                        updates,
                    )
                last_source_id = str(rows[-1][0])
        self._refresh_coverage_cells(cells, resolution=resolution)
        return len(cells)
