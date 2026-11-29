# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact, rebuildable navigation. Canonical retrieval is a separate contract."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from geonemo.client.gkb import (
    GkbBrowseFreshness,
    GkbBrowsePage,
    GkbBrowseRequest,
    GkbBrowseRow,
    GkbMapRequest,
    GkbProjectSummaries,
    GkbProjectSummary,
    GkbRelationship,
    GkbRelationshipRequest,
    GkbRelationships,
    GkbTimelineBucket,
    GkbTimelineOverview,
    GkbTimelineRequest,
)
from geonemo.core.tracing import get_tracer

from .artifacts import KnowledgeArtifact
from .query import _artifact_relations
from .repository import LooseFile, PackRange

PAGE_BYTES = 240 * 1024
FALLBACK_WORK = 512
FALLBACK_BYTES = 8 * 1024 * 1024
FALLBACK_SECONDS = 0.2


class BrowseCursorError(ValueError):
    """The client cursor cannot address the requested browse snapshot."""


def _fingerprint(request: GkbBrowseRequest) -> str:
    value = request.model_dump(mode="json", exclude={"cursor"})
    if value.get("created_before") is None:
        value.pop("created_before", None)
    value["sort"] = value.get("sort") or "auto"
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def _cursor(scope, snapshot, keys, direction="next") -> str:
    value = json.dumps([1, scope, snapshot, keys, direction], separators=(",", ":"))
    return base64.urlsafe_b64encode(value.encode()).decode().rstrip("=")


def _decode(request: GkbBrowseRequest):
    if not request.cursor:
        return None
    try:
        value = json.loads(
            base64.urlsafe_b64decode(request.cursor + "=" * (-len(request.cursor) % 4))
        )
        version, scope, snapshot, keys, direction = value
        if version != 1 or scope != _fingerprint(request) or direction not in {"next", "previous"}:
            raise BrowseCursorError
        if not isinstance(snapshot, dict) or not isinstance(keys, list):
            raise BrowseCursorError
        expires = datetime.fromisoformat(snapshot["expires"])
        if (
            expires.tzinfo is None
            or expires < datetime.now(UTC)
            or expires > datetime.now(UTC) + timedelta(minutes=5)
        ):
            raise BrowseCursorError
        if snapshot.get("mode") == "postgres":
            sequence = snapshot.get("sequence")
            if type(sequence) is not int or not 0 <= sequence < 2**63:
                raise BrowseCursorError
        elif snapshot.get("mode") == "filesystem":
            if not isinstance(snapshot.get("window"), str) or snapshot.get("scope") != scope:
                raise BrowseCursorError
        else:
            raise BrowseCursorError
        return snapshot, keys, direction
    except (ValueError, TypeError, KeyError, binascii.Error, UnicodeError) as exc:
        raise BrowseCursorError(
            "invalid or expired GKB browse cursor; refresh the results"
        ) from exc


def _order(request):
    created = ("created_at", request.sort != "created_asc")
    identity = ("artifact_id", False)
    if request.sort == "project_created_desc":
        return [("project_id", False), created, identity]
    if request.sort == "auto" or request.sort is None:
        return [("summary_order", False), ("score", True), created, identity]
    if request.sort == "relevance":
        return [("score", True), created, identity]
    return [created, identity]


def _seek(order, keys, reverse):
    if len(order) != len(keys):
        raise BrowseCursorError("invalid GKB cursor sort values")
    clauses, params = [], []
    for index, (column, descending) in enumerate(order):
        key = keys[index]
        if column == "created_at":
            try:
                key = datetime.fromisoformat(key)
            except (TypeError, ValueError) as exc:
                raise BrowseCursorError("invalid GKB cursor date") from exc
            if key.tzinfo is None:
                raise BrowseCursorError("invalid GKB cursor date")
        elif column in {"score", "summary_order"}:
            if isinstance(key, bool) or not isinstance(key, (int, float)) or not math.isfinite(key):
                raise BrowseCursorError("invalid GKB cursor rank")
        elif not isinstance(key, str) or len(key) > 255:
            raise BrowseCursorError("invalid GKB cursor identity")
        equality = [f"{order[prior][0]} = %s" for prior in range(index)]
        operator = "<" if descending != reverse else ">"
        clauses.append("(" + " AND ".join([*equality, f"{column} {operator} %s"]) + ")")
        params.extend([*keys[:index], key])
    return " OR ".join(clauses), params


def geometry_bounds(geometry: dict | None) -> dict | None:
    """Small WGS84 extents, splitting short date-line crossings."""
    if not geometry or geometry.get("crs", "EPSG:4326") != "EPSG:4326":
        return None
    points: list[tuple[float, float]] = []

    def visit(value):
        if not isinstance(value, (list, tuple)):
            return
        if len(value) >= 2 and all(isinstance(item, (int, float)) for item in value[:2]):
            x, y = float(value[0]), float(value[1])
            if math.isfinite(x) and math.isfinite(y) and -180 <= x <= 180 and -90 <= y <= 90:
                points.append((x, y))
        else:
            for child in value:
                visit(child)

    visit(geometry.get("coordinates"))
    if not points:
        return None
    xs, ys = zip(*points, strict=True)
    west, east, south, north = min(xs), max(xs), min(ys), max(ys)
    crosses = east - west > 180 and west > -180 and east < 180
    boxes = (
        [
            (min(x for x in xs if x >= 0), south, 180, north),
            (-180, south, max(x for x in xs if x < 0), north),
        ]
        if crosses
        else [(west, south, east, north)]
    )
    return {"boxes": boxes, "crosses_antimeridian": crosses}


def compact_row(artifact: KnowledgeArtifact, committed_at=None) -> GkbBrowseRow:
    """Extract small navigation fields once, never copy extensions or Markdown."""
    metadata = artifact.metadata
    source, run = metadata.get("source") or {}, metadata.get("run") or {}
    when = metadata.get("valid_time") or {}
    tags, places = metadata.get("tags") or [], metadata.get("place_names") or []
    title, summary = str(metadata["title"]), str(metadata["summary"])
    return GkbBrowseRow(
        artifact_id=artifact.artifact_id,
        content_hash=artifact.content_hash,
        schema_version=artifact.schema_version,
        project_id=metadata.get("project_id") or "default",
        document_type=str(metadata["document_type"])[:128],
        kind=str(metadata["kind"])[:128],
        visibility=str(metadata["visibility"])[:32],
        title=title[:256],
        summary=summary[:512],
        producer_truncated=len(str((metadata.get("source") or {}).get("name") or "")) > 128,
        source_version_truncated=len(str((metadata.get("source") or {}).get("version") or ""))
        > 128,
        title_truncated=len(title) > 256,
        summary_truncated=len(summary) > 512,
        producer=str(source.get("name") or "Unknown")[:128],
        source_version=str(source.get("version"))[:128] if source.get("version") else None,
        agent=str(run.get("agent_id") or run.get("agent"))[:128]
        if run.get("agent_id") or run.get("agent")
        else None,
        run=str(run.get("run_id") or run.get("id"))[:128]
        if run.get("run_id") or run.get("id")
        else None,
        confidence=metadata["confidence"],
        review_state=str(metadata["review_state"])[:32] if metadata.get("review_state") else None,
        created_at=metadata["created_at"],
        committed_at=committed_at or metadata.get("committed_at"),
        valid_from=when.get("from"),
        valid_to=when.get("to"),
        geometry_bounds=geometry_bounds(metadata.get("geometry")),
        evidence_count=len(metadata.get("evidence") or []),
        outgoing_relation_count=len(_artifact_relations(metadata)),
        tags=tuple(str(value)[:128] for value in tags[:3]),
        tag_count=len(tags),
        places=tuple(str(value)[:128] for value in places[:3]),
        place_count=len(places),
    )


def compact_backfill(metadata: dict[str, Any], content_hash: str, committed_at) -> dict:
    """Host-local migration adapter; existing canonical bytes are unchanged."""
    artifact = KnowledgeArtifact(
        artifact_id=metadata["artifact_id"],
        markdown="",
        content_hash=content_hash,
        schema_version=str(metadata["gkb_schema"]),
        metadata=metadata,
    )
    return compact_row(artifact, committed_at).model_dump(mode="json")


class GkbBrowser:
    """Small bounded browse path; never invokes semantic ranking or full-hit hydration."""

    def __init__(self, repository, catalog=None, error_reporter=None):
        self.repository, self.catalog, self.error_reporter = repository, catalog, error_reporter
        self.cache: OrderedDict[str, tuple[float, GkbBrowsePage]] = OrderedDict()
        self.windows: OrderedDict[str, tuple[float, list[GkbBrowseRow], dict]] = OrderedDict()
        self.guard = threading.RLock()
        self.fallback_slots = threading.BoundedSemaphore(2)

    def _warn(self, exc, operation):
        if self.error_reporter:
            self.error_reporter.capture(exc, component="gkb-browse", operation=operation)

    def page(self, request: GkbBrowseRequest) -> GkbBrowsePage:
        started = time.monotonic()
        with get_tracer("geonemo.gkb.browse").start_as_current_span(
            "gkb.browse", record_exception=False, set_status_on_exception=False
        ) as span:
            result = self._page(request)
            encoding_started = time.monotonic()
            response_bytes = len(result.model_dump_json().encode())
            encoding_ms = (time.monotonic() - encoding_started) * 1000
            for key, value in {
                "gkb.access_path": result.access_path,
                "gkb.rows": len(result.rows),
                "gkb.complete": result.freshness.complete,
                "gkb.indexed": result.freshness.indexed
                if result.freshness.indexed is not None
                else -1,
                "gkb.committed": result.freshness.committed
                if result.freshness.committed is not None
                else -1,
                "gkb.response_bytes": response_bytes,
                "gkb.encoding_ms": encoding_ms,
                "gkb.duration_ms": (time.monotonic() - started) * 1000,
            }.items():
                span.set_attribute(key, value)
            return result

    def _page(self, request: GkbBrowseRequest) -> GkbBrowsePage:
        decoded = _decode(request)
        try:
            if self.catalog and self.catalog.browse_schema_ready():
                result = self._postgres_page(request, decoded)
                with self.guard:
                    key = request.model_dump_json()
                    self.cache[key] = (time.monotonic(), result)
                    self.cache.move_to_end(key)
                    while len(self.cache) > 10:
                        self.cache.popitem(last=False)
                return result
        except BrowseCursorError:
            raise
        except Exception as exc:  # noqa: BLE001 - bounded canonical degradation
            self._warn(exc, "page:projection")
        with self.guard:
            cached = self.cache.get(request.model_dump_json())
            if cached and time.monotonic() - cached[0] < 300:
                return cached[1].model_copy(
                    update={
                        "freshness": cached[1].freshness.model_copy(update={"complete": False}),
                        "warnings": (
                            "Showing a cached indexed snapshot; updates are unavailable.",
                        ),
                    }
                )
        if not self.fallback_slots.acquire(timeout=0.05):
            return GkbBrowsePage(
                access_path="filesystem_fallback",
                freshness=GkbBrowseFreshness(snapshot="unavailable", complete=False),
                warnings=("Canonical discovery is busy; refresh to retry this partial view.",),
            )
        try:
            return self._filesystem_page(request, decoded)
        finally:
            self.fallback_slots.release()

    def _coverage_known(self):
        root = getattr(self.repository, "root", None)
        if root is None:
            return True
        orphans = root / ".operations" / "catalog-orphans"
        try:
            if not orphans.exists():
                return True
            with os.scandir(orphans) as entries:
                return next(entries, None) is None
        except OSError:
            return False

    def _sequence(self, conn, request):
        sequence = conn.execute(
            """
            SELECT coalesce((
                SELECT o.event_id - 1 FROM gkb_artifact_outbox o
                WHERE NOT o.browse_ready AND (%s::text IS NULL OR o.project_id = %s)
                    AND EXISTS (SELECT 1 FROM gkb_artifacts a
                        WHERE a.artifact_id = o.artifact_id
                          AND a.commit_sequence = o.event_id)
                ORDER BY o.event_id LIMIT 1
            ), (SELECT coalesce(max(event_id), 0) FROM gkb_artifact_outbox))
        """,
            (request.project_id, request.project_id),
        ).fetchone()[0]
        return int(sequence)

    @staticmethod
    def _snapshot(sequence):
        return {
            "mode": "postgres",
            "sequence": sequence,
            "expires": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        }

    def timeline_overview(self, request: GkbTimelineRequest) -> GkbTimelineOverview:
        if not self.catalog or not self.catalog.browse_schema_ready():
            raise RuntimeError("GKB timeline projection unavailable")
        predicates, params, _, _ = self._predicates(request)
        with self.catalog._connect(connect_timeout=3) as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '2000ms'")
            counts = conn.execute(
                "SELECT coalesce(sum(artifact_count), 0), coalesce(sum(indexed_count), 0) "
                "FROM gkb_projects WHERE (%s::text IS NULL OR project_id = %s)",
                (request.project_id, request.project_id),
            ).fetchone()
            sequence = self._sequence(conn, request)
            predicates.append("s.browse_sequence <= %s")
            params.append(sequence)
            eligible = "FROM gkb_artifact_search s WHERE " + " AND ".join(predicates)
            _, minimum, maximum = conn.execute(
                "SELECT count(*), min(s.created_at), max(s.created_at) " + eligible,
                params,
            ).fetchone()
            full_before = maximum + timedelta(microseconds=1) if maximum else None
            start = request.range_from or minimum
            end = request.range_before or full_before
            buckets = ()
            matching = 0
            if start is not None and end is not None and end > start:
                # Integer microseconds avoid floating boundary drift. At least one
                # microsecond per bucket keeps identical timestamp extents usable.
                duration = end - start
                micros = duration // timedelta(microseconds=1)
                number = min(request.bucket_count, micros)
                width = (micros + number - 1) // number
                rows = conn.execute(
                    "SELECT floor(extract(epoch FROM (s.created_at - %s::timestamptz)) "
                    "* 1000000 / %s)::bigint AS bucket, count(*) "
                    + eligible
                    + " AND s.created_at >= %s AND s.created_at < %s GROUP BY bucket",
                    (start, width, *params, start, end),
                ).fetchall()
                by_bucket = dict(rows)
                matching = sum(by_bucket.values())
                buckets = tuple(
                    GkbTimelineBucket(
                        start=start + timedelta(microseconds=i * width),
                        end=min(end, start + timedelta(microseconds=(i + 1) * width)),
                        count=by_bucket.get(i, 0),
                    )
                    for i in range(number)
                    if start + timedelta(microseconds=i * width) < end
                )
        complete = counts[0] == counts[1] and self._coverage_known()
        return GkbTimelineOverview(
            matching_count=matching,
            full_from=minimum,
            full_before=full_before,
            buckets=buckets,
            freshness=GkbBrowseFreshness(
                committed=counts[0],
                indexed=counts[1],
                snapshot=json.dumps(self._snapshot(sequence)),
                complete=complete,
            ),
            warnings=()
            if complete
            else ("Indexing new findings; counts may omit recent records.",),
        )

    def _predicates(self, request):
        predicates = [
            "s.browse_summary IS NOT NULL",
            # Keep the registry check from flattening into a whole-corpus hash
            # join/sort instead of using the bounded ordered browse index.
            "EXISTS (SELECT 1 FROM gkb_artifacts a WHERE a.artifact_id = s.artifact_id "
            "AND a.content_hash = s.content_hash OFFSET 0)",
        ]
        params: list[Any] = []
        for value, predicate in (
            (request.project_id, "s.project_id = %s"),
            (request.artifact_id, "s.artifact_id = %s"),
            (request.created_from, "s.created_at >= %s"),
            (request.created_to, "s.created_at <= %s"),
            (request.created_before, "s.created_at < %s"),
        ):
            if value is not None:
                predicates.append(predicate)
                params.append(value)
        score, score_params = "0.0", []
        if request.text:
            predicates.append("s.search_tsv @@ websearch_to_tsquery('english', %s)")
            params.append(request.text)
            score = "ts_rank_cd(s.search_tsv, websearch_to_tsquery('english', %s))"
            score_params = [request.text]
        if request.bbox:
            predicates.append("s.geometry && ST_MakeEnvelope(%s, %s, %s, %s, 4326)")
            params.extend(request.bbox)
        if request.when_from or request.when_to:
            predicates.append(
                "tstzrange(s.valid_from, s.valid_to, '[]') && tstzrange(%s, %s, '[]')"
            )
            params.extend([request.when_from, request.when_to])
        if isinstance(request, GkbMapRequest):
            # Match the same split canonical extents the renderer uses. Raw PostGIS
            # polygons can span the long way around the date line, so their envelope
            # alone is not a safe prefilter for these compact bounds.
            overlaps = []
            for box in request.viewport_boxes:
                overlaps.append(
                    "((box->>0)::float8 <= %s AND (box->>2)::float8 >= %s "
                    "AND (box->>1)::float8 <= %s AND (box->>3)::float8 >= %s)"
                )
                west, south, east, north = box
                params.extend((east, west, north, south))
            predicates.append(
                "EXISTS (SELECT 1 FROM jsonb_array_elements("
                "coalesce(s.browse_summary->'geometry_bounds'->'boxes', '[]'::jsonb)) box "
                "WHERE " + " OR ".join(overlaps) + ")"
            )
        return predicates, params, score, score_params

    def map_page(self, request: GkbMapRequest) -> GkbBrowsePage:
        if not self.catalog or not self.catalog.browse_schema_ready():
            raise RuntimeError("GKB viewport projection unavailable")
        return self._postgres_page(request, _decode(request))

    def _postgres_page(self, request, decoded):
        predicates, params, score, score_params = self._predicates(request)
        reverse = decoded is not None and decoded[2] == "previous"
        order = _order(request)
        seek, seek_params = _seek(order, decoded[1], reverse) if decoded else ("TRUE", [])
        with (
            get_tracer("geonemo.gkb.browse").start_as_current_span(
                "gkb.browse.database", record_exception=False, set_status_on_exception=False
            ) as span,
            self.catalog._connect(connect_timeout=3) as conn,
        ):
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '2000ms'")
            counts = conn.execute(
                "SELECT coalesce(sum(artifact_count), 0), coalesce(sum(indexed_count), 0) "
                "FROM gkb_projects WHERE (%s::text IS NULL OR project_id = %s)",
                (request.project_id, request.project_id),
            ).fetchone()
            if decoded:
                snapshot = decoded[0]
                if snapshot.get("mode") != "postgres" or not isinstance(
                    snapshot.get("sequence"), int
                ):
                    raise BrowseCursorError("GKB browse access path changed; refresh the results")
            else:
                sequence = self._sequence(conn, request)
                snapshot = self._snapshot(sequence)
            predicates.append("s.browse_sequence <= %s")
            params.append(snapshot["sequence"])
            ordering = ", ".join(
                f"{column} {'DESC' if descending != reverse else 'ASC'}"
                for column, descending in order
            )
            rows = conn.execute(
                f"""
                WITH page AS (
                    SELECT s.browse_summary, s.artifact_id, s.created_at, s.project_id,
                        CASE WHEN s.document_type = 'summary' THEN 0 ELSE 1 END AS summary_order,
                        {score} AS score
                    FROM gkb_artifact_search s
                    WHERE {" AND ".join(predicates)}
                ) SELECT browse_summary, {", ".join(column for column, _ in order)}
                FROM page WHERE {seek} ORDER BY {ordering} LIMIT %s
            """,
                (*score_params, *params, *seek_params, request.limit + 1),
            ).fetchall()  # noqa: S608
            span.set_attribute("gkb.database_rows", len(rows))
            span.set_attribute("gkb.database_queries", 2 if decoded else 3)
        more = len(rows) > request.limit
        rows = rows[: request.limit]
        values, keys, size = [], [], 0
        for row in rows:
            compact = GkbBrowseRow.model_validate(row[0]).model_copy(
                update={
                    "relevance": float(row[1 + [column for column, _ in order].index("score")])
                    if any(column == "score" for column, _ in order)
                    else 0,
                }
            )
            encoded = compact.model_dump_json().encode()
            if size + len(encoded) > PAGE_BYTES:
                more = True
                break
            values.append(compact)
            keys.append(
                [
                    float(item)
                    if column == "score"
                    else item.isoformat()
                    if isinstance(item, datetime)
                    else item
                    for (column, _), item in zip(order, row[1:], strict=True)
                ]
            )
            size += len(encoded)
        if reverse:
            values.reverse()
            keys.reverse()
        scope = _fingerprint(request)
        freshness = GkbBrowseFreshness(
            committed=counts[0],
            indexed=counts[1],
            snapshot=json.dumps(snapshot),
            complete=counts[0] == counts[1] and self._coverage_known(),
        )
        return GkbBrowsePage(
            rows=tuple(values),
            access_path="postgres_projection",
            freshness=freshness,
            next_cursor=_cursor(scope, snapshot, keys[-1])
            if keys and (more if not reverse else decoded is not None)
            else None,
            previous_cursor=_cursor(scope, snapshot, keys[0], "previous")
            if keys and (more if reverse else decoded is not None)
            else None,
            warnings=()
            if freshness.complete
            else ("Indexing new findings; this snapshot may omit recent records.",),
        )

    def _discover(self, request):
        """Bound filesystem entries as well as parsing; no whole-root glob or sort."""
        root = getattr(self.repository, "root", None)
        if root is None:
            for index, artifact in enumerate(
                self.repository.iter_artifacts(project_id=request.project_id)
            ):
                if index >= 100:
                    break
                yield artifact
            return
        if request.artifact_id:
            artifact = self.repository.get(request.artifact_id)
            if artifact and (
                not request.project_id
                or artifact.metadata.get("project_id", "default") == request.project_id
            ):
                yield artifact
            return
        stack = [
            root / "projects" / request.project_id if request.project_id else root / "projects"
        ]
        started, work, read_bytes = time.monotonic(), 0, 0
        seen = set()
        while stack and work < FALLBACK_WORK and time.monotonic() - started < FALLBACK_SECONDS:
            directory = stack.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        work += 1
                        if work > FALLBACK_WORK or time.monotonic() - started >= FALLBACK_SECONDS:
                            return
                        if entry.is_symlink():
                            continue
                        path = Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name not in {"summaries", "lineage", "packs"}:
                                stack.append(path)
                            continue
                        locators = []
                        if entry.name == "artifacts.idx.jsonl":
                            with path.open(encoding="utf-8") as stream:
                                for line in stream:
                                    work += 1
                                    if work > FALLBACK_WORK or len(line) > 16_384:
                                        break
                                    record = json.loads(line)
                                    locator = PackRange(
                                        self.repository._within_root(path.parent / record["pack"]),
                                        int(record["offset"]),
                                        int(record["length"]),
                                        record["sha256"],
                                    )
                                    identity = str(record["artifact_id"])
                                    if identity not in seen:
                                        locators.append((identity, locator))
                                    if len(locators) >= 100:
                                        break
                        elif path.suffix == ".md" and "journal" in path.parts:
                            locators = [(path.stem, LooseFile(self.repository._within_root(path)))]
                        for identity, locator in locators:
                            if identity in seen:
                                continue
                            length = getattr(locator, "length", None) or locator.path.stat().st_size
                            if length > 1_000_000 or read_bytes + length > FALLBACK_BYTES:
                                return
                            read_bytes += length
                            if locator.path.is_symlink():
                                continue
                            artifact = self.repository._read_locator(locator)
                            if artifact.artifact_id not in seen:
                                seen.add(artifact.artifact_id)
                                yield artifact
                            if len(seen) >= 100 or time.monotonic() - started >= FALLBACK_SECONDS:
                                return
            except (OSError, ValueError, KeyError) as exc:
                self._warn(exc, "page:canonical")

    def _filesystem_page(self, request, decoded):
        scope = _fingerprint(request)
        now = time.monotonic()
        if decoded:
            snapshot, keys, direction = decoded
            with self.guard:
                window = self.windows.get(snapshot.get("window"))
            if (
                snapshot.get("mode") != "filesystem"
                or snapshot.get("scope") != scope
                or not window
                or now - window[0] > 300
                or len(keys) != 1
                or type(keys[0]) is not int
                or not 0 <= keys[0] <= len(window[1])
            ):
                raise BrowseCursorError("GKB browse snapshot expired; refresh the results")
            offset = keys[0]
        else:
            with self.guard:
                windows = list(self.windows.values())
            window = next(
                (
                    item
                    for item in reversed(windows)
                    if item[2]["scope"] == scope and now - item[0] < 5
                ),
                None,
            )
            if not window:
                selected, relations = [], {}
                for artifact in self._discover(request):
                    metadata = artifact.metadata
                    if request.artifact_id and artifact.artifact_id != request.artifact_id:
                        continue
                    if request.text and request.text.casefold() not in artifact.markdown.casefold():
                        continue
                    row = compact_row(artifact)
                    if request.created_from and row.created_at < request.created_from:
                        continue
                    if request.created_before and row.created_at >= request.created_before:
                        continue
                    if request.created_to and row.created_at > request.created_to:
                        continue
                    if request.when_from and row.valid_to and row.valid_to < request.when_from:
                        continue
                    if request.when_to and row.valid_from and row.valid_from > request.when_to:
                        continue
                    if request.bbox and (
                        not row.geometry_bounds
                        or not any(
                            box[2] >= request.bbox[0]
                            and box[0] <= request.bbox[2]
                            and box[3] >= request.bbox[1]
                            and box[1] <= request.bbox[3]
                            for box in row.geometry_bounds.boxes
                        )
                    ):
                        continue
                    selected.append(row)
                    remaining = 500 - sum(len(items) for items in relations.values())
                    relations[row.artifact_id] = _artifact_relations(metadata)[:remaining]
                for column, descending in reversed(_order(request)):
                    selected.sort(
                        key=lambda row: (
                            (0 if row.document_type == "summary" else 1)
                            if column == "summary_order"
                            else 0
                            if column == "score"
                            else getattr(row, column)
                        ),
                        reverse=descending,
                    )
                snapshot = {
                    "mode": "filesystem",
                    "window": os.urandom(12).hex(),
                    "scope": scope,
                    "expires": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
                }
                window = (now, selected, {**snapshot, "relations": relations})
                with self.guard:
                    self.windows[snapshot["window"]] = window
                    while len(self.windows) > 10:
                        self.windows.popitem(last=False)
            snapshot, offset = (
                {key: value for key, value in window[2].items() if key != "relations"},
                0,
            )
        reverse = decoded is not None and direction == "previous"
        candidates = (
            window[1][max(0, offset - request.limit) : offset][::-1]
            if reverse
            else window[1][offset : offset + request.limit]
        )
        values, size = [], 0
        for row in candidates:
            size += len(row.model_dump_json().encode())
            if size > PAGE_BYTES:
                break
            values.append(row)
        if reverse:
            values.reverse()
            offset -= len(values)
        return GkbBrowsePage(
            rows=tuple(values),
            access_path="filesystem_fallback",
            freshness=GkbBrowseFreshness(snapshot=json.dumps(snapshot), complete=False),
            next_cursor=_cursor(scope, snapshot, [offset + len(values)])
            if offset + len(values) < len(window[1])
            else None,
            previous_cursor=_cursor(scope, snapshot, [offset], "previous") if offset else None,
            warnings=(
                "Showing a bounded canonical discovery window; ordering and coverage are partial.",
            ),
        )

    def projects(self, limit=200, cursor=None):
        if cursor is not None and (len(cursor) > 128 or "/" in cursor or ".." in cursor):
            raise BrowseCursorError("invalid project cursor")
        try:
            if self.catalog and self.catalog.browse_schema_ready():
                with self.catalog._connect(connect_timeout=3) as conn:
                    conn.execute("SET LOCAL statement_timeout = '2000ms'")
                    rows = conn.execute(
                        "SELECT project_id, artifact_count, indexed_count, latest_activity "
                        "FROM gkb_projects WHERE project_id > %s ORDER BY project_id LIMIT %s",
                        (cursor or "", limit + 1),
                    ).fetchall()
                return GkbProjectSummaries(
                    items=tuple(
                        GkbProjectSummary(
                            project_id=row[0],
                            artifact_count=row[1],
                            indexed_count=row[2],
                            latest_activity=row[3],
                        )
                        for row in rows[:limit]
                    ),
                    next_cursor=rows[limit - 1][0] if len(rows) > limit else None,
                    complete=True,
                    access_path="postgres_projection",
                )
        except Exception as exc:  # noqa: BLE001
            self._warn(exc, "projects:projection")
        root = getattr(self.repository, "root", None)
        names = []
        if root and (root / "projects").is_dir():
            with os.scandir(root / "projects") as entries:
                for index, entry in enumerate(entries):
                    if index >= 200:
                        break
                    if not entry.is_symlink() and entry.is_dir() and entry.name > (cursor or ""):
                        names.append(entry.name)
        return GkbProjectSummaries(
            items=tuple(GkbProjectSummary(project_id=name) for name in sorted(names)[:limit]),
            complete=False,
            access_path="filesystem_fallback",
        )

    @staticmethod
    def _bounded_relationships(items, complete):
        values, size = [], 0
        for item in items:
            size += len(item.model_dump_json().encode())
            if size > PAGE_BYTES:
                complete = False
                break
            values.append(item)
        return GkbRelationships(items=tuple(values), complete=complete)

    def relationships(self, request: GkbRelationshipRequest):
        ids = list(dict.fromkeys(request.artifact_ids))
        try:
            if self.catalog and self.catalog.browse_schema_ready():
                with self.catalog._connect(connect_timeout=3) as conn:
                    conn.execute("SET LOCAL statement_timeout = '2000ms'")
                    rows = conn.execute(
                        """
                        SELECT r.artifact_id, r.target_artifact_id, r.relation_type, r.confidence
                        FROM gkb_artifact_relations r
                        JOIN gkb_artifacts a ON a.artifact_id = r.artifact_id
                        WHERE r.artifact_id = ANY(%s) AND (%s::text IS NULL OR a.project_id = %s)
                        ORDER BY r.artifact_id, r.target_artifact_id, r.relation_type LIMIT 501
                    """,
                        (ids, request.project_id, request.project_id),
                    ).fetchall()
                return self._bounded_relationships(
                    items=tuple(
                        GkbRelationship(
                            source_artifact_id=row[0],
                            target_artifact_id=row[1],
                            relation_type=row[2][:128],
                            confidence=row[3],
                        )
                        for row in rows[:500]
                    ),
                    complete=len(rows) <= 500,
                )
        except Exception as exc:  # noqa: BLE001
            self._warn(exc, "relationships:projection")
        values = {}
        with self.guard:
            for _, records, window in self.windows.values():
                projects = {row.artifact_id: row.project_id for row in records}
                for source in ids:
                    if request.project_id and projects.get(source) != request.project_id:
                        continue
                    for relation in window["relations"].get(source, []):
                        item = GkbRelationship(
                            source_artifact_id=source,
                            target_artifact_id=relation["target"],
                            relation_type=relation["type"][:128],
                            confidence=relation["confidence"],
                        )
                        values[(source, item.target_artifact_id, item.relation_type)] = item
                        if len(values) >= 500:
                            return self._bounded_relationships(
                                items=tuple(values.values()), complete=False
                            )
        return self._bounded_relationships(items=tuple(values.values()), complete=False)
