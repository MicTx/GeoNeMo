# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic PostgreSQL acceptance; connects only to the isolated task socket."""

import argparse
import importlib.util
import json
import math
import statistics
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psycopg
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from geonemo.client.artifacts import ArtifactDraft, KnowledgeArtifact, Source
from geonemo.client.gkb import GkbBrowseRequest
from geonemo.knowledge.api.gkb import router
from geonemo.knowledge.gkb.browse import GkbBrowser
from geonemo.knowledge.gkb.catalog import PostgresArtifactCatalog
from geonemo.knowledge.gkb.connections import ConnectionPool
from geonemo.knowledge.gkb.projectors import ArtifactSearchProjector
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository

DSN = "dbname=gkb125 user=postgres host=/tmp/gkb125-pg-socket"
ROOT = Path("/tmp/gkb125-pg-canonical")
OUT = Path("/tmp/gkb125-pg-results.json")
BASE = datetime(2026, 10, 1, tzinfo=UTC)
repository: FilesystemKnowledgeRepository
catalog = PostgresArtifactCatalog(DSN)
results = json.loads(OUT.read_text()) if OUT.exists() else {}


def connect():
    c = psycopg.connect(DSN)
    assert c.execute(
        "select current_database(), current_setting('listen_addresses')"
    ).fetchone() == ("gkb125", "")
    c.commit()
    return c


def save():
    OUT.write_text(json.dumps(results, indent=2, default=str) + "\n")


class MetadataSchemaV2(PostgresArtifactCatalog):
    """Seed canonical metadata before compact navigation without an old backend."""

    def _ensure_browse_schema(self, _conn):
        # ensure_schema creates the canonical metadata baseline and records v2.
        # Leave the separately committed navigation backfill for migration().
        pass


def seed():
    with connect() as c:
        exists = c.execute("select to_regclass('gkb_artifacts')").fetchone()[0]
        if exists:
            assert c.execute("select count(*) from gkb_artifacts").fetchone()[0] == 0
    baseline = MetadataSchemaV2(DSN)
    try:
        baseline.ensure_schema()
    finally:
        baseline.close()
    with connect() as c:
        assert c.execute("select max(version) from gkb_schema_migrations").fetchone()[0] == 2
        for p in range(20):
            c.execute(
                "insert into gkb_projects(project_id,name) values(%s,%s) on conflict do nothing",
                (f"project_{p:02}", f"project_{p:02}"),
            )
    spec = importlib.util.spec_from_file_location(
        "benchmark_fixture", Path(__file__).with_name("benchmark-gkb.py")
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    large_extensions = fixture.fixture(478).metadata["extensions"]
    existing = {p.stem: p for p in ROOT.rglob("*.md")}
    counts = {
        "records": 10000,
        "projects": 20,
        "large_ship_findings": 500,
        "candidates_per_finding": 478,
    }
    with connect() as c:
        c.execute(
            """create temp table seed (id text, hash text, metadata jsonb, markdown text,
            seq bigint, uri text)"""
        )
        with c.cursor().copy("copy seed from stdin") as cp:
            for i in range(10000):
                created = BASE + timedelta(minutes=i // 3)
                a = KnowledgeArtifact.from_draft(
                    ArtifactDraft(
                        artifact_id=f"gkb_acceptance_{i:05}",
                        project_id=f"project_{i % 20:02}",
                        kind="observation",
                        document_type="summary" if i % 10 == 0 else "finding",
                        title=f"Synthetic finding {i}",
                        summary="Synthetic database acceptance",
                        finding="Synthetic evidence, independent of a provider.",
                        source=Source("acceptance", "1"),
                        created_at=created,
                        confidence=0.8,
                        geometry={"type": "Point", "coordinates": [float(i % 100), float(i % 70)]},
                        valid_time={
                            "from": created.isoformat(),
                            "to": (created + timedelta(hours=1)).isoformat(),
                        },
                        extensions=large_extensions if i % 20 == 0 else {},
                    )
                )
                uri = (
                    existing[a.artifact_id].as_uri()
                    if a.artifact_id in existing
                    else (repository.commit(a, history_checked=True))
                )
                cp.write_row(
                    (a.artifact_id, a.content_hash, Jsonb(a.metadata), a.markdown, i + 1, uri)
                )
        c.execute("""insert into gkb_artifacts(
            artifact_id,project_id,artifact_uri,content_hash,schema_version,
            document_type,kind,visibility,title,summary,source,created_at,committed_at,commit_sequence,metadata)
            select id,metadata->>'project_id',uri,hash,metadata->>'gkb_schema',
            metadata->>'document_type',metadata->>'kind',metadata->>'visibility',metadata->>'title',
            metadata->>'summary',metadata->'source',(metadata->>'created_at')::timestamptz,
            (metadata->>'created_at')::timestamptz,seq,metadata from seed""")
        c.execute("""insert into gkb_artifact_search(
            artifact_id,content_hash,schema_version,project_id,
            visibility,document_type,kind,title,summary,source,confidence,created_at,committed_at,
            valid_from,valid_to,geometry,original_geometry,canonical_markdown,metadata,parser_version)
            select id,hash,metadata->>'gkb_schema',metadata->>'project_id',metadata->>'visibility',
            metadata->>'document_type',metadata->>'kind',metadata->>'title',metadata->>'summary',metadata->'source',
            (metadata->>'confidence')::real,(metadata->>'created_at')::timestamptz,
            (metadata->>'created_at')::timestamptz,(metadata->'valid_time'->>'from')::timestamptz,
            (metadata->'valid_time'->>'to')::timestamptz,ST_SetSRID(ST_GeomFromGeoJSON(metadata->'geometry'),4326),
            metadata->'geometry',markdown,metadata,'1' from seed""")
        c.execute("""insert into gkb_artifact_outbox(
            event_id,artifact_id,artifact_uri,content_hash,status)
            select seq,id,uri,hash,'pending' from seed""")
        c.execute("select setval(pg_get_serial_sequence('gkb_artifact_outbox','event_id'),10000)")
        results["versions"] = {
            "postgres": c.execute("show server_version").fetchone()[0],
            "postgis": c.execute(
                "select extversion from pg_extension where extname='postgis'"
            ).fetchone()[0],
        }
    results["fixture"] = counts
    save()
    print("Seeded schema v2 with 10,000 canonical synthetic records.", flush=True)


def migration():
    import geonemo.knowledge.gkb.browse as browse

    real = browse.compact_backfill
    calls = 0

    def interrupt(*args):
        nonlocal calls
        calls += 1
        if calls == 201:
            raise RuntimeError("synthetic interruption after first durable batch")
        return real(*args)

    try:
        with patch.object(browse, "compact_backfill", interrupt):
            catalog.ensure_schema()
    except RuntimeError as e:
        assert "synthetic interruption" in str(e)
    else:
        raise AssertionError("migration interruption was not reached")
    with connect() as c:
        checkpoint = c.execute(
            "select count(*) from gkb_artifact_search where browse_summary is not null"
        ).fetchone()[0]
        version = c.execute("select max(version) from gkb_schema_migrations").fetchone()[0]
        assert (checkpoint, version) == (200, 2)
    start = time.perf_counter()
    catalog.ensure_schema()
    duration = (time.perf_counter() - start) * 1000
    with connect() as c:
        totals = c.execute(
            "select sum(artifact_count),sum(indexed_count) from gkb_projects"
        ).fetchone()
        ready = c.execute("select count(*) from gkb_artifact_outbox where browse_ready").fetchone()[
            0
        ]
        assert totals == (10000, 10000) and ready == 10000
    a = repository.get("gkb_acceptance_00000")
    before = a.content_hash
    projector = ArtifactSearchProjector(catalog)
    projector.project(a)
    projector.project(a)
    # Re-running migration and projection must preserve counts and canonical bytes.
    PostgresArtifactCatalog(DSN).ensure_schema()
    with connect() as c:
        assert (
            c.execute("select sum(artifact_count),sum(indexed_count) from gkb_projects").fetchone()
            == totals
        )
        assert (
            c.execute("select count(*) from gkb_artifact_outbox where browse_ready").fetchone()[0]
            == ready
        )
    assert repository.get(a.artifact_id).content_hash == before
    browser = GkbBrowser(repository, catalog)
    initial = browser.page(GkbBrowseRequest(limit=50, sort="created_desc"))
    new = KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id="gkb_acceptance_new",
            project_id="project_03",
            kind="observation",
            title="New publication",
            summary="Synthetic backlog",
            finding="Synthetic evidence.",
            source=Source("acceptance", "1"),
            created_at=BASE + timedelta(days=4),
            confidence=0.8,
        )
    )
    uri = repository.commit(new)
    catalog.register(new, artifact_uri=uri)
    pending = browser.page(GkbBrowseRequest(limit=50, sort="created_desc"))
    assert not pending.freshness.complete and pending.access_path == "postgres_projection"
    projector.project(new)
    current = browser.page(GkbBrowseRequest(limit=50, sort="created_desc"))
    assert current.freshness.complete and current.rows[0].artifact_id == new.artifact_id
    pinned = browser.page(
        GkbBrowseRequest(limit=50, sort="created_desc", cursor=initial.next_cursor)
    )
    assert new.artifact_id not in {r.artifact_id for r in pinned.rows}
    with (
        patch.object(
            catalog, "browse_schema_ready", side_effect=ConnectionError("synthetic outage")
        ),
        patch.object(repository, "get", side_effect=AssertionError("outage canonical read")),
    ):
        cached = browser.page(GkbBrowseRequest(limit=50, sort="created_desc"))
        assert cached.rows == current.rows and not cached.freshness.complete
    results["migration"] = {
        "interrupted_durable_rows": checkpoint,
        "version_at_interruption": version,
        "resumed_ms": round(duration, 3),
        "final_rows": 10000,
        "replay_counts_stable": True,
        "canonical_hash_unchanged": True,
        "publication_lag_recovery": True,
        "concurrent_publication_snapshot_pinned": True,
        "validated_outage_snapshot": True,
    }
    save()
    print("Interrupted/resumed migration and duplicate projection replay passed.", flush=True)


plans = {}
real_connect = catalog._connect


@contextmanager
def capture_connect(**kwargs):
    with real_connect(**kwargs) as c:

        class Proxy:
            def execute(self, sql, params=(), **options):
                key = (
                    "semantic"
                    if "WITH nearest" in str(sql)
                    else "browse"
                    if "WITH page AS" in str(sql)
                    else None
                )
                if key:
                    plans.setdefault(key, []).append(
                        c.execute(
                            "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql, params, **options
                        ).fetchone()[0][0]
                    )
                return c.execute(sql, params, **options)

        yield Proxy()


def nodes(plan):
    yield plan
    for child in plan.get("Plans", []):
        yield from nodes(child)


def browse():
    with connect() as c:
        c.execute("analyze")
    browser = GkbBrowser(repository, catalog)
    app = FastAPI()
    app.include_router(router)
    app.state.runtime = SimpleNamespace(
        settings=SimpleNamespace(gkb_enabled=True), gkb_browser=browser
    )
    request = GkbBrowseRequest(limit=50)
    with (
        patch.object(repository, "get", side_effect=AssertionError("canonical browse read")),
        patch.object(catalog, "_connect", capture_connect),
    ):
        for sort in ["auto", "relevance", "created_desc", "created_asc", "project_created_desc"]:
            first = browser.page(request.model_copy(update={"sort": sort}))
            second = browser.page(
                request.model_copy(update={"sort": sort, "cursor": first.next_cursor})
            )
            back = browser.page(
                request.model_copy(update={"sort": sort, "cursor": second.previous_cursor})
            )
            assert back.rows == first.rows
            assert not {r.artifact_id for r in first.rows} & {r.artifact_id for r in second.rows}
        first = browser.page(
            GkbBrowseRequest(project_id="project_00", limit=50, sort="created_desc")
        )
    assert any(
        node.get("Index Name") == "idx_gkb_browse_default" and node.get("Actual Rows") == 51
        for node in nodes(plans["browse"][0]["Plan"])
    )
    with (
        TestClient(app) as client,
        patch.object(repository, "get", side_effect=AssertionError("canonical browse read")),
    ):
        timings = []
        for i in range(65):
            started = time.perf_counter()
            response = client.post("/v1/gkb/catalog-page", json={"limit": 50})
            elapsed = (time.perf_counter() - started) * 1000
            assert (
                response.status_code == 200
                and response.json()["access_path"] == "postgres_projection"
            )
            assert response.json()["freshness"]["complete"]
            assert len(response.json()["rows"]) == 50
            assert len(response.content) < 256 * 1024
            if i >= 5:
                timings.append(elapsed)
        samples = sorted(timings)
    results["browse"] = {
        "samples_ms": timings,
        "p50_ms": statistics.median(timings),
        "p95_ms": samples[math.ceil(len(samples) * 0.95) - 1],
        "response_bytes": len(response.content),
        "canonical_reads": 0,
        "all_sort_next_previous_passed": True,
        "default_index_rows_with_lookahead": 51,
        "plans": plans["browse"],
        "indexes": sorted(
            {
                n["Index Name"]
                for p in plans["browse"]
                for n in nodes(p["Plan"])
                if "Index Name" in n
            }
        ),
    }
    save()
    print(
        "Browse API p95:",
        results["browse"]["p95_ms"],
        "ms; indexes:",
        results["browse"]["indexes"],
        flush=True,
    )


def pool_check():
    pool = ConnectionPool(DSN + " options=-csearch_path=gkb125_empty,public")
    try:
        with pool.connection() as c:
            settings = {
                k: c.execute("show " + k).fetchone()[0]
                for k in ["search_path", "statement_timeout", "lock_timeout"]
            }
            pid = c.execute("select pg_backend_pid()").fetchone()[0]
        assert settings == {
            "search_path": "gkb125_empty,public",
            "statement_timeout": "10s",
            "lock_timeout": "2s",
        }
        start = time.perf_counter()
        try:
            with pool.connection() as c:
                c.execute("set local statement_timeout='50ms'")
                c.execute("select pg_sleep(.2)")
        except psycopg.errors.QueryCanceled:
            elapsed = (time.perf_counter() - start) * 1000
        else:
            raise AssertionError("database deadline did not cancel query")
        with pool.connection() as c:
            assert c.execute("select pg_backend_pid()").fetchone()[0] == pid
            assert c.execute("show statement_timeout").fetchone()[0] == "10s"
            assert c.execute("select 1").fetchone()[0] == 1
        results["pool"] = {
            "settings_preserved": True,
            "backend_reused": True,
            "query_canceled_ms": elapsed,
            "rollback_reuse_clean": True,
        }
        save()
    finally:
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {
        "seed": seed,
        "migration": migration,
        "browse": browse,
        "pool": pool_check,
    }
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--canonical-root", type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = args.canonical_root.resolve()
    if not ROOT.is_relative_to(Path("/tmp")):
        parser.error("the synthetic canonical root must be under /tmp")
    repository = FilesystemKnowledgeRepository(ROOT)
    OUT = args.output
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    try:
        with connect():
            pass
        stages[args.stage]()
    finally:
        catalog.close()
