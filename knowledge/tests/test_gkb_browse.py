# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded navigation, stable cursors and cache integrity without live services."""

import json
import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from geonemo.client.artifacts import ArtifactDraft, KnowledgeArtifact, Source
from geonemo.client.gkb import GkbBrowseRequest, GkbRelationshipRequest
from geonemo.knowledge.gkb.browse import (
    GkbBrowser,
    _cursor,
    _decode,
    _fingerprint,
    _order,
    _seek,
    compact_row,
    geometry_bounds,
)
from geonemo.knowledge.gkb.compaction import compact_day
from geonemo.knowledge.gkb.query import ArtifactQuery, FilesystemArtifactQuery
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository, LooseFile


def artifact(identity="gkb_test", **kwargs):
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id=identity,
            project_id="test",
            kind="observation",
            title="Test",
            summary="Synthetic",
            confidence=0.8,
            finding="Offline evidence.",
            source=Source("test", "1"),
            created_at=datetime(2026, 10, 1, tzinfo=UTC),
            **kwargs,
        )
    )


class Projection:
    def __init__(self, values, counts=(3, 3)):
        self.values, self.counts, self.statements = values, counts, []
        self.browse_schema_ready = lambda: True

    def _connect(self, **_kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def execute(self, sql, params=()):
        self.statements.append((sql, params))
        self.sql = sql
        return self

    def fetchone(self):
        return self.counts if "sum(artifact_count)" in self.sql else (100,)

    def fetchall(self):
        return self.values


def projected_rows(count=3):
    rows = [compact_row(artifact(f"gkb_{index}")) for index in range(count)]
    return [(row.model_dump(mode="json"), 1, 0.0, row.created_at, row.artifact_id) for row in rows]


def test_ready_browse_never_reads_canonical_or_embeddings_and_uses_only_page_lookahead():
    repository = SimpleNamespace(get=Mock(side_effect=AssertionError("canonical read")))
    catalog = Projection(projected_rows())
    browser = GkbBrowser(repository, catalog)
    page = browser.page(GkbBrowseRequest(limit=2))
    assert [row.artifact_id for row in page.rows] == ["gkb_0", "gkb_1"]
    assert page.freshness.complete and page.next_cursor and not page.previous_cursor
    statement, params = catalog.statements[-1]
    assert params[-1] == 3 and "OFFSET" not in statement.replace("OFFSET 0", "")
    assert "metadata" not in statement
    assert len(page.model_dump_json().encode()) < 256 * 1024
    assert "markdown" not in page.model_dump_json()
    repository.get.assert_not_called()


def test_postgres_numeric_default_score_round_trips_in_browse_cursor():
    # PostgreSQL's uncast 0.0 literal is numeric, which psycopg returns as Decimal.
    rows = [(row[0], row[1], Decimal("0.0"), *row[3:]) for row in projected_rows(2)]
    repository = SimpleNamespace(
        iter_artifacts=Mock(side_effect=AssertionError("canonical fallback"))
    )
    browser = GkbBrowser(repository, Projection(rows))
    first = browser.page(GkbBrowseRequest(limit=1))
    second = browser.page(GkbBrowseRequest(limit=1, cursor=first.next_cursor))
    assert first.access_path == second.access_path == "postgres_projection"
    assert first.next_cursor and _decode(GkbBrowseRequest(limit=1, cursor=first.next_cursor))
    repository.iter_artifacts.assert_not_called()


def test_optional_backlog_uses_valid_indexed_snapshot_and_database_failure_reuses_it():
    catalog = Projection(projected_rows(1), counts=(3, 1))
    repository = SimpleNamespace(iter_artifacts=Mock(side_effect=AssertionError("scan")))
    browser = GkbBrowser(repository, catalog)
    request = GkbBrowseRequest()
    page = browser.page(request)
    assert not page.freshness.complete and page.rows and page.access_path == "postgres_projection"
    catalog.browse_schema_ready = Mock(side_effect=ConnectionError("unavailable"))
    cached = browser.page(request)
    assert cached.rows == page.rows and "cached" in cached.warnings[0]
    repository.iter_artifacts.assert_not_called()


@pytest.mark.parametrize(
    "sort", ["auto", "relevance", "created_desc", "created_asc", "project_created_desc"]
)
def test_cursors_bind_scope_snapshot_and_mixed_sort_directions(sort):
    request = GkbBrowseRequest(sort=sort, limit=1)
    browser = GkbBrowser(SimpleNamespace(), Projection(projected_rows(2)))
    if sort == "auto":
        page = browser.page(request)
        cursor = page.next_cursor
    else:
        from datetime import timedelta

        snapshot = {
            "mode": "postgres",
            "sequence": 1,
            "expires": (datetime.now(UTC) + timedelta(minutes=4)).isoformat(),
        }
        keys = [
            "test"
            if column == "project_id"
            else "gkb_test"
            if column == "artifact_id"
            else datetime.now(UTC).isoformat()
            if column == "created_at"
            else 0
            for column, _ in _order(request)
        ]
        cursor = _cursor(_fingerprint(request), snapshot, keys)
    decoded = _decode(request.model_copy(update={"cursor": cursor}))
    next_sql, _ = _seek(_order(request), decoded[1], False)
    previous_sql, _ = _seek(_order(request), decoded[1], True)
    assert "artifact_id > %s" in next_sql and "artifact_id < %s" in previous_sql
    with pytest.raises(ValueError, match="cursor"):
        _decode(request.model_copy(update={"project_id": "other", "cursor": cursor}))


@pytest.mark.parametrize("cursor", ["bad", "%%%%", "e30", "W10", "WzEsMl0"])
def test_malformed_cursors_fail_closed(cursor):
    with pytest.raises(ValueError):
        _decode(GkbBrowseRequest(cursor=cursor))


def test_geometry_has_small_date_line_aware_bounds_and_finite_coordinates():
    assert geometry_bounds({"type": "MultiPoint", "coordinates": [[179, 1], [-179, 2]]}) == {
        "boxes": [(179.0, 1.0, 180, 2.0), (-180, 1.0, -179.0, 2.0)],
        "crosses_antimeridian": True,
    }
    assert geometry_bounds({"coordinates": [[-180, -90], [180, 90]]})["boxes"] == [
        (-180, -90, 180, 90)
    ]
    assert geometry_bounds({"coordinates": [float("nan"), 1]}) is None


def test_cold_fallback_is_bounded_and_projects_never_parse_history(tmp_path, monkeypatch):
    repository = FilesystemKnowledgeRepository(tmp_path)
    for index in range(5):
        repository.commit(artifact(f"gkb_{index}"))
    import geonemo.knowledge.gkb.browse as module

    monkeypatch.setattr(module, "FALLBACK_WORK", 12)
    reader = Mock(wraps=repository._read_locator)
    monkeypatch.setattr(repository, "_read_locator", reader)
    browser = GkbBrowser(repository)
    projects = browser.projects()
    reader.assert_not_called()
    assert projects.items[0].artifact_count is None and not projects.complete
    page = browser.page(GkbBrowseRequest())
    assert not page.freshness.complete and reader.call_count <= 5
    assert len(page.model_dump_json().encode()) < 256 * 1024


def test_fallback_snapshot_paging_and_explicit_relations(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path)
    for index in range(4):
        repository.commit(artifact(f"gkb_{index}", derived_from=["gkb_external"]))
    browser = GkbBrowser(repository)
    first = browser.page(GkbBrowseRequest(limit=2))
    second = browser.page(GkbBrowseRequest(limit=2, cursor=first.next_cursor))
    back = browser.page(GkbBrowseRequest(limit=2, cursor=second.previous_cursor))
    assert back.rows == first.rows
    assert not set(row.artifact_id for row in first.rows) & set(
        row.artifact_id for row in second.rows
    )
    edges = browser.relationships(GkbRelationshipRequest(artifact_ids=("gkb_0",)))
    assert all(edge.relation_type == "derived_from" for edge in edges.items)
    assert not edges.complete


def test_cached_record_is_not_mutable_and_restored_mtime_corruption_invalidates(
    tmp_path, monkeypatch
):
    repository = FilesystemKnowledgeRepository(tmp_path)
    original = artifact()
    repository.commit(original)
    locator = repository.locate(original.artifact_id)
    reader = Mock(wraps=repository._parse_locator)
    monkeypatch.setattr(repository, "_parse_locator", reader)
    first = repository.get(original.artifact_id)
    first.metadata["title"] = "Mutated"
    assert repository.get(original.artifact_id) == original
    assert reader.call_count == 1
    stamp = locator.path.stat()
    locator.path.write_text(original.markdown.replace("gkb_schema:", "bad_schema:"))
    os.utime(locator.path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError):
        repository.get(original.artifact_id)
    assert reader.call_count == 2


def test_cached_record_survives_compaction_and_rejects_symlinks(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path)
    original = artifact()
    repository.commit(original, committed_at=datetime(2026, 10, 1, tzinfo=UTC))
    assert repository.get(original.artifact_id) == original
    compact_day(repository, project_id="test", day=datetime(2026, 10, 1).date())
    assert repository.get(original.artifact_id) == original
    path = tmp_path / "symlink.md"
    path.symlink_to(repository.locate(original.artifact_id).path)
    with pytest.raises(ValueError):
        repository._read_locator(LooseFile(path))


def test_legacy_filesystem_query_parses_each_record_once(tmp_path, monkeypatch):
    repository = FilesystemKnowledgeRepository(tmp_path)
    for index in range(3):
        repository.commit(artifact(f"gkb_{index}"))
    reader = Mock(wraps=repository._read_locator)
    monkeypatch.setattr(repository, "_read_locator", reader)
    assert len(FilesystemArtifactQuery(repository).search(ArtifactQuery(limit=3))) == 3
    assert reader.call_count == 3


@pytest.mark.parametrize(
    "frontmatter", ["scalar: 2026-10-01\nunicode: 'é'\n", "a: &a [1, 2]\nb: *a", "scalar: .inf"]
)
def test_c_safe_yaml_loader_matches_python_safe_loader(frontmatter):
    if not hasattr(yaml, "CSafeLoader"):
        pytest.skip("LibYAML is optional")
    assert yaml.load(frontmatter, Loader=yaml.CSafeLoader) == yaml.load(
        frontmatter, Loader=yaml.SafeLoader
    )


@pytest.mark.parametrize("loader", [yaml.SafeLoader, getattr(yaml, "CSafeLoader", yaml.SafeLoader)])
def test_safe_yaml_loaders_reject_object_construction(loader):
    with pytest.raises(yaml.YAMLError):
        yaml.load("!!python/object/apply:os.system ['false']", Loader=loader)


def test_corrupt_projection_degrades_with_partial_coverage_instead_of_cursor_error():
    rows = projected_rows()
    rows[0][0]["content_hash"] = "invalid"
    browser = GkbBrowser(SimpleNamespace(iter_artifacts=lambda **_: iter(())), Projection(rows))
    page = browser.page(GkbBrowseRequest(limit=2))
    assert not page.freshness.complete
    assert page.access_path == "filesystem_fallback"


@pytest.mark.parametrize("frontmatter", ["a: [", "a: *missing", "a: \u0000"])
@pytest.mark.parametrize("loader", [yaml.SafeLoader, getattr(yaml, "CSafeLoader", yaml.SafeLoader)])
def test_safe_yaml_loaders_reject_malformed_alias_and_control_inputs(frontmatter, loader):
    with pytest.raises(yaml.YAMLError):
        yaml.load(frontmatter, Loader=loader)


def test_safe_loader_selection_preserves_complete_canonical_bytes_and_hash(monkeypatch):
    # A large unregistered extension, near its metadata value budget, through both YAML loaders.
    original = KnowledgeArtifact.from_draft(
        ArtifactDraft(
            kind="observation",
            title="Saved candidates",
            summary="Scores are uncalibrated",
            source=Source("test"),
            confidence=1,
            finding="Complete saved result; source footprint is not observable coverage.",
            project_id="project-1",
            artifact_id="gkb_saved",
            created_at=datetime(2026, 10, 1, tzinfo=UTC),
            valid_time={"from": "2026-08-13T07:13:21.024Z", "to": "2026-08-13T07:13:21.024Z"},
            extensions={
                "example.opaque/v1": {
                    "items": [
                        {
                            "id": f"candidate-{i}",
                            "geometry": {"type": "Point", "coordinates": [4.1, 51.1]},
                            "confidence": 0.8,
                            "calibrated": False,
                        }
                        for i in range(200)
                    ],
                    "completed_at": "2026-10-01T20:00:00Z",
                    "digests": ["4" * 64],
                }
            },
        )
    )
    optimized = KnowledgeArtifact.parse(original.markdown)
    monkeypatch.delattr(yaml, "CSafeLoader", raising=False)
    fallback = KnowledgeArtifact.parse(original.markdown)
    assert fallback == optimized == original
    assert fallback.content_hash == optimized.content_hash


def test_trace_separates_database_encoding_reads_and_parse_without_private_attributes(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    import geonemo.knowledge.gkb.browse as browse_module
    import geonemo.knowledge.gkb.repository as repository_module

    spans = []

    @contextmanager
    def span(name, **options):
        assert options["record_exception"] is False
        assert options["set_status_on_exception"] is False
        attributes = {}
        spans.append((name, attributes))
        yield SimpleNamespace(set_attribute=attributes.__setitem__)

    tracer = SimpleNamespace(start_as_current_span=span)
    monkeypatch.setattr(browse_module, "get_tracer", lambda _: tracer)
    monkeypatch.setattr(repository_module, "get_tracer", lambda _: tracer)
    repository = FilesystemKnowledgeRepository(tmp_path)
    original = artifact()
    repository.commit(original)
    spans.clear()
    assert repository.get(original.artifact_id) == original
    assert repository.get(original.artifact_id) == original
    assert [name for name, _ in spans].count("gkb.canonical.lookup") == 2
    assert [name for name, _ in spans].count("gkb.canonical.read") == 1
    assert [name for name, _ in spans].count("gkb.canonical.parse") == 1
    assert [a["gkb.cache_hit"] for name, a in spans if name == "gkb.canonical.context"] == [
        False,
        True,
    ]
    browser = GkbBrowser(repository, Projection(projected_rows(3)))
    result = browser.page(GkbBrowseRequest(limit=2))
    attributes = next(a for name, a in spans if name == "gkb.browse")
    assert attributes["gkb.response_bytes"] == len(result.model_dump_json().encode())
    assert attributes["gkb.encoding_ms"] >= 0
    database = next(a for name, a in spans if name == "gkb.browse.database")
    assert database["gkb.database_rows"] == 3 and database["gkb.database_queries"] == 3
    assert str(tmp_path) not in str(spans) and original.markdown not in str(spans)
    from geonemo.core.tracing import _NoopTracer

    with _NoopTracer().start_as_current_span(
        "offline", record_exception=False, set_status_on_exception=False
    ) as noop:
        noop.set_attribute("gkb.cache_hit", True)


def test_concurrent_canonical_cache_fills_are_bounded_and_return_independent_metadata(
    tmp_path, monkeypatch
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    repository = FilesystemKnowledgeRepository(tmp_path)
    original = artifact()
    repository.commit(original)
    parse = repository._parse_locator
    guard, entered, release = threading.Lock(), threading.Event(), threading.Event()
    active = maximum = 0

    def blocked(locator):
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(active, maximum)
            if active == 4:
                entered.set()
        try:
            assert release.wait(timeout=2)
            return parse(locator)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(repository, "_parse_locator", blocked)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(repository.get, original.artifact_id) for _ in range(8)]
        try:
            assert entered.wait(timeout=2)
        finally:
            release.set()
        results = [future.result(timeout=2) for future in futures]
    assert maximum == 4 and all(result == original for result in results)
    results[0].metadata["summary"] = "changed by consumer"
    assert results[1].metadata["summary"] == original.metadata["summary"]
    assert repository.get(original.artifact_id) == original


@pytest.mark.parametrize("loader", [yaml.SafeLoader, getattr(yaml, "CSafeLoader", yaml.SafeLoader)])
@pytest.mark.parametrize("case", ["depth", "size"])
def test_safe_loader_selection_preserves_canonical_depth_and_size_limits(loader, case, monkeypatch):
    from geonemo.client._models import MAX_METADATA_DEPTH, MAX_PUBLIC_TEXT_LENGTH

    monkeypatch.setattr(yaml, "CSafeLoader", loader, raising=False)
    markdown = artifact().markdown
    if case == "depth":
        depth = MAX_METADATA_DEPTH + 1
        nested = "[" * depth + "0" + "]" * depth
        markdown = markdown.replace(
            "---\n", f"---\nextensions:\n  unknown.example/nested: {nested}\n", 1
        )
        with pytest.raises(ValueError, match="nested too deeply"):
            KnowledgeArtifact.parse(markdown)
    else:
        with pytest.raises(ValueError, match="exceeds the size limit"):
            KnowledgeArtifact.parse(markdown + "x" * MAX_PUBLIC_TEXT_LENGTH)


def test_many_same_subject_findings_do_not_infer_competitors_during_browse(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path)
    for index in range(60):
        repository.commit(artifact(f"gkb_subject_{index}", subject="Shared evidence subject"))
    legacy = FilesystemArtifactQuery(repository).search(ArtifactQuery(limit=50))
    assert sum(len(hit.relations) for hit in legacy) == 50 * 49
    browser = GkbBrowser(repository)
    page = browser.page(GkbBrowseRequest(project_id="test", limit=50))
    relationships = browser.relationships(
        GkbRelationshipRequest(
            project_id="test", artifact_ids=tuple(row.artifact_id for row in page.rows)
        )
    )
    assert page.rows and not relationships.items and not relationships.complete


def test_new_time_filter_preserves_legacy_cursor_scope_when_unset():
    import hashlib

    request = GkbBrowseRequest()
    legacy = request.model_dump(mode="json", exclude={"cursor", "created_before"})
    legacy["sort"] = legacy.get("sort") or "auto"
    assert (
        _fingerprint(request)
        == hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()[:24]
    )
    assert _fingerprint(request) != _fingerprint(
        request.model_copy(update={"created_before": datetime(2026, 10, 2, tzinfo=UTC)})
    )


def test_viewport_queries_split_canonical_bounds_without_canonical_access():
    from geonemo.client.gkb import GkbMapRequest

    catalog = Projection(projected_rows())
    repository = SimpleNamespace(get=Mock(side_effect=AssertionError("canonical")))
    request = GkbMapRequest(viewport_boxes=((170, -20, 180, 20), (-180, -20, -170, 20)))
    page = GkbBrowser(repository, catalog).map_page(request)
    assert page.access_path == "postgres_projection"
    sql, params = catalog.statements[-1]
    assert "jsonb_array_elements" in sql and "EXISTS" in sql
    assert params[-10:-2] == (180, 170, 20, -20, -170, -180, 20, -20)
    repository.get.assert_not_called()
    assert _fingerprint(request) != _fingerprint(
        request.model_copy(update={"viewport_boxes": ((0, 0, 1, 1),)})
    )


def test_exclusive_created_filter_used_in_postgres_and_canonical_fallback(tmp_path):
    boundary = datetime(2026, 10, 1, tzinfo=UTC)
    request = GkbBrowseRequest(created_before=boundary)
    catalog = Projection(projected_rows())
    GkbBrowser(SimpleNamespace(), catalog).page(request)
    assert "s.created_at < %s" in catalog.statements[-1][0]
    repository = FilesystemKnowledgeRepository(tmp_path)
    repository.commit(artifact())
    assert not GkbBrowser(repository, None).page(request).rows


def test_timeline_aggregates_full_scope_and_zero_buckets_without_markdown():
    from geonemo.client.gkb import GkbTimelineRequest

    minimum = datetime(2026, 10, 1, tzinfo=UTC)

    class TimelineProjection(Projection):
        def fetchone(self):
            if "min(s.created_at)" in self.sql:
                return 10000, minimum, minimum + timedelta(days=3)
            return super().fetchone()

        def fetchall(self):
            return [(0, 120), (3, 20)]

    catalog = TimelineProjection([], counts=(10000, 10000))
    repository = SimpleNamespace(get=Mock(side_effect=AssertionError("canonical")))
    result = GkbBrowser(repository, catalog).timeline_overview(
        GkbTimelineRequest(
            bucket_count=4,
            range_from=minimum,
            range_before=minimum + timedelta(days=4),
            project_id="test",
            text="evidence",
        )
    )
    assert result.matching_count == 140
    assert [b.count for b in result.buckets] == [120, 0, 0, 20]
    assert result.full_from == minimum and result.freshness.complete
    sql, params = catalog.statements[-1]
    assert "s.created_at >= %s AND s.created_at < %s" in sql
    assert "search_tsv" in sql and "s.browse_sequence <= %s" in sql
    assert "canonical_markdown" not in sql and "LIMIT" not in sql
    repository.get.assert_not_called()


def test_timeline_identical_timestamps_have_nonempty_extent_and_missing_projection_fails():
    from geonemo.client.gkb import GkbMapRequest, GkbTimelineRequest

    t = datetime(2026, 10, 1, tzinfo=UTC)

    class SameProjection(Projection):
        def fetchone(self):
            return (163, t, t) if "min(s.created_at)" in self.sql else super().fetchone()

        def fetchall(self):
            return [(0, 163)]

    result = GkbBrowser(SimpleNamespace(), SameProjection([])).timeline_overview(
        GkbTimelineRequest()
    )
    assert len(result.buckets) == 1 and result.buckets[0].count == 163
    assert result.full_before > result.full_from
    browser = GkbBrowser(SimpleNamespace(), None)
    with pytest.raises(RuntimeError):
        browser.timeline_overview(GkbTimelineRequest())
    with pytest.raises(RuntimeError):
        browser.map_page(GkbMapRequest(viewport_boxes=((0, 0, 1, 1),)))
