# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The read-only event feed API, its pruning and the read-only service credential."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.testclient import TestClient
from typer.testing import CliRunner

from geonemo.client.artifacts import ArtifactDraft, EvidenceRef, Source, stable_artifact_id
from geonemo.core.access.security import AccessService
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.core.events import feed as feeds
from geonemo.core.events.catalog import CatalogEventSource
from geonemo.core.events.feed import CursorExpired, EventFeeds
from geonemo.core.events.models import Origin, publishing
from geonemo.knowledge.gkb import KnowledgeArtifact
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository


class Outbox:
    """The catalog's event tables, answering the feed's queries in memory."""

    def __init__(self):
        self.revisions: dict[str, int] = {}
        self.rows: list[dict] = []
        self.statements: list[str] = []

    def append(self, collection, *, days_old=0):
        revision = self.revisions.get(collection, 0) + 1
        self.revisions[collection] = revision
        created = datetime.now(UTC) - timedelta(days=days_old)
        record = {
            "id": f"catalog:{collection}:{revision}",
            "type": "catalog.record.changed.v1",
            "occurred_at": created.isoformat(),
            "collection": collection,
            "revision": revision,
            "record_id": f"scene-{revision}",
            "before": None,
            "after": {"product": "S2MSI2A", "footprint": None},
        }
        self.rows.append({"record": record, "created_at": created})

    def _connect(self):
        return _Connection(self)


class _Connection:
    def __init__(self, outbox):
        self.outbox = outbox
        self.result: list[tuple] = []
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def commit(self):
        pass

    def fetchone(self):
        return self.result[0] if self.result else None

    def fetchall(self):
        return self.result

    def execute(self, sql, params=()):
        outbox = self.outbox
        outbox.statements.append(" ".join(sql.split()))
        records = [row["record"] for row in outbox.rows]
        if sql.startswith("SET TRANSACTION"):
            self.result = []
        elif "FROM catalog.event_revisions" in sql:
            (collection,) = params
            known = collection in outbox.revisions
            self.result = [(outbox.revisions[collection],)] if known else []
        elif "SELECT min(" in sql:
            (collection,) = params
            revisions = [r["revision"] for r in records if r["collection"] == collection]
            self.result = [(min(revisions) if revisions else None,)]
        elif "WITH aged AS" in sql:
            cutoff, batch = params
            through: dict[str, int] = {}
            for row in outbox.rows:
                if row["created_at"] < cutoff:
                    record = row["record"]
                    through[record["collection"]] = max(
                        through.get(record["collection"], 0), record["revision"]
                    )
            doomed = sorted(
                (
                    row
                    for row in outbox.rows
                    if row["record"]["revision"] <= through.get(row["record"]["collection"], 0)
                ),
                key=lambda row: (row["record"]["collection"], row["record"]["revision"]),
            )[:batch]
            outbox.rows = [row for row in outbox.rows if row not in doomed]
            self.rowcount = len(doomed)
        elif "SELECT record FROM catalog.event_outbox" in sql:
            collection, after, limit = params
            rows = sorted(
                (r for r in records if r["collection"] == collection and r["revision"] > after),
                key=lambda r: r["revision"],
            )
            self.result = [(record,) for record in rows[:limit]]
        else:  # pragma: no cover - a query the fake does not know
            raise AssertionError(sql)
        return self


def _artifact(number: int) -> KnowledgeArtifact:
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id=stable_artifact_id(f"feed-api-{number}"),
            kind="observation",
            title=f"Observation {number}",
            summary="An event feed API fixture.",
            source=Source("event-feed-test", "1"),
            confidence=0.8,
            finding=f"Finding {number}.",
            evidence=[EvidenceRef("s3://evidence/scene.tif")],
            limitations=["Synthetic evidence."],
            project_id="coast",
            created_at=datetime(2026, 7, 24, 12, tzinfo=UTC),
        )
    )


@pytest.fixture
def system(monkeypatch, tmp_path):
    monkeypatch.setattr("geonemo.core.api.app.configure_tracing", lambda **kwargs: None)
    settings = Settings(_env_file=None, auth_enabled=True, gkb_enabled=True)
    store = MemoryAccessStore()
    access = AccessService(settings, store)
    captured = []
    runtime = SimpleNamespace(
        settings=settings,
        access=access,
        spatial_catalog=Outbox(),
        repository=FilesystemKnowledgeRepository(tmp_path / "gkb"),
        error_reporter=SimpleNamespace(capture=lambda exc, **kw: captured.append((exc, kw))),
    )
    # These tests prune explicitly; reads prune on their own in the test below.
    runtime.event_feeds = EventFeeds(runtime, clock=lambda: 0.0)
    runtime.event_feeds._next_prune = float("inf")
    app = create_app(settings=settings, runtime=runtime)
    issued = access.issue_service_token("agent-controller")
    return SimpleNamespace(
        runtime=runtime,
        access=access,
        store=store,
        app=app,
        captured=captured,
        token=issued["token"],
        headers={"Authorization": "Bearer " + issued["token"]},
    )


def test_catalog_feed_pages_in_revision_order_and_expires_dropped_positions(system):
    outbox = system.runtime.spatial_catalog
    for _ in range(3):
        outbox.append("north", days_old=8)
    for _ in range(2):
        outbox.append("north")
    outbox.append("south")
    with TestClient(system.app) as client:
        first = client.get("/v1/events/catalog/north", params={"limit": 2}, headers=system.headers)
        assert first.status_code == 200, first.text
        body = first.json()
        assert [item["revision"] for item in body["items"]] == [1, 2]
        assert (body["latest"], body["earliest"]) == (5, 1)
        assert body["items"][0]["id"] == "catalog:north:1"
        assert body["items"][0]["after"] == {"product": "S2MSI2A", "footprint": None}
        rest = client.get(
            "/v1/events/catalog/north", params={"after": 2}, headers=system.headers
        ).json()
        assert [item["revision"] for item in rest["items"]] == [3, 4, 5]
        south = client.get("/v1/events/catalog/south", headers=system.headers).json()
        assert [item["id"] for item in south["items"]] == ["catalog:south:1"]
        empty = client.get("/v1/events/catalog/east", headers=system.headers).json()
        assert empty == {"items": [], "latest": 0, "earliest": None}

        assert CatalogEventSource(outbox).prune() == 3
        kept = client.get(
            "/v1/events/catalog/north", params={"after": 3}, headers=system.headers
        ).json()
        assert [item["revision"] for item in kept["items"]] == [4, 5]
        assert kept["earliest"] == 4
        for after in (2, 6):
            expired = client.get(
                "/v1/events/catalog/north", params={"after": after}, headers=system.headers
            )
            assert expired.status_code == 410
            assert expired.json()["detail"] == {
                "code": "CURSOR_EXPIRED",
                "message": "the feed no longer keeps every event after this position",
                "latest": 5,
                "earliest": 4,
            }
    # Bounds and page come from one read-only snapshot.
    assert outbox.statements[0] == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"


def test_a_collection_whose_events_were_all_dropped_expires_older_positions():
    outbox = Outbox()
    outbox.append("north", days_old=9)
    source = CatalogEventSource(outbox)
    assert source.prune() == 1
    page = source.read("north", after=1)
    assert (page.items, page.latest, page.earliest) == ([], 1, None)
    with pytest.raises(CursorExpired) as expired:
        source.read("north", after=0)
    assert (expired.value.latest, expired.value.earliest) == (1, None)


def test_catalog_pruning_drops_a_prefix_per_collection():
    outbox = Outbox()
    outbox.append("north")  # revision 1 is recent ...
    outbox.append("north", days_old=8)  # ... but revision 2 is old, so both go
    outbox.append("north")
    outbox.append("south", days_old=8)
    outbox.append("south")
    assert CatalogEventSource(outbox).prune(batch=1) == 3
    remaining = sorted((r["record"]["collection"], r["record"]["revision"]) for r in outbox.rows)
    assert remaining == [("north", 3), ("south", 2)]


def test_gkb_feed_serves_sequences_and_origins(system):
    repository = system.runtime.repository
    with publishing(Origin(instance_id="producer", run_id="run-1", ancestry=["producer"])):
        repository.commit(_artifact(0))
    repository.commit(_artifact(1))
    repository.commit(_artifact(2))
    with TestClient(system.app) as client:
        page = client.get(
            "/v1/events/gkb/coast", params={"limit": 2}, headers=system.headers
        ).json()
        assert [item["sequence"] for item in page["items"]] == [1, 2]
        assert (page["latest"], page["earliest"]) == (3, 1)
        first = page["items"][0]
        assert first["id"].startswith("gkb:") and first["type"] == "gkb.project.changed.v1"
        assert first["artifact_id"] == _artifact(0).artifact_id
        assert first["origin"]["instance_id"] == "producer"
        assert first["origin"]["ancestry"] == ["producer"]
        assert page["items"][1]["origin"]["instance_id"] is None
        after = client.get(
            "/v1/events/gkb/coast", params={"after": 3}, headers=system.headers
        ).json()
        assert after["items"] == []
        ahead = client.get("/v1/events/gkb/coast", params={"after": 4}, headers=system.headers)
        assert ahead.status_code == 410 and ahead.json()["detail"]["latest"] == 3


def test_feed_routes_validate_names_bounds_and_capabilities(system):
    internal = "geonemo_emb_" + "a" * 64
    with TestClient(system.app) as client:
        for path, params in (
            ("/v1/events/catalog/.hidden", {}),
            ("/v1/events/catalog/" + internal, {}),
            ("/v1/events/catalog/north", {"limit": 0}),
            ("/v1/events/catalog/north", {"limit": 501}),
            ("/v1/events/catalog/north", {"after": -1}),
            ("/v1/events/gkb/-coast", {}),
            ("/v1/events/gkb/" + "p" * 129, {}),
        ):
            response = client.get(path, params=params, headers=system.headers)
            assert response.status_code == 422, (path, params, response.text)
        system.runtime.settings.gkb_enabled = False
        disabled = client.get("/v1/events/gkb/coast", headers=system.headers)
        assert disabled.status_code == 503
        assert disabled.json()["detail"]["code"] == "DISABLED_CAPABILITY"
        system.runtime.spatial_catalog = SimpleNamespace(
            _connect=lambda: (_ for _ in ()).throw(ConnectionError("down"))
        )
        down = client.get("/v1/events/catalog/north", headers=system.headers)
        assert down.status_code == 503 and down.json()["detail"]["code"] == "UNAVAILABLE"
        assert system.captured[-1][1] == {
            "component": "event-feeds",
            "operation": "read-catalog-events",
        }
        assert client.get("/v1/events/catalog/north").status_code == 401


def test_service_credential_is_read_only_scoped_and_revocable(system):
    principal = system.access.authenticate(system.token, system.access.api_resource)
    assert principal.scopes == {"services:read"} and principal.read_only
    assert principal.user_id == "service:agent-controller"
    with pytest.raises(HTTPException):
        principal.require("tools:execute")
    with pytest.raises(HTTPException):
        system.access.authenticate(system.token, system.access.mcp_resource)
    stored = json.dumps(list(system.store.records.values()), default=str)
    assert system.token not in stored
    with TestClient(system.app) as client:
        assert client.get("/v1/events/gkb/coast", headers=system.headers).status_code == 200
        # Search routes accept POST with only the read scope; a service credential cannot.
        refused = client.post("/v1/catalog/search", json={"query": "ships"}, headers=system.headers)
        assert refused.status_code == 403 and refused.json()["detail"].endswith("read-only")
        assert client.delete("/v1/auth/tokens/x", headers=system.headers).status_code == 403
        replaced = system.access.issue_service_token("agent-controller")
        assert replaced["replaced"] and replaced["scopes"] == ["services:read"]
        assert client.get("/v1/events/gkb/coast", headers=system.headers).status_code == 401
        headers = {"Authorization": "Bearer " + replaced["token"]}
        assert client.get("/v1/events/gkb/coast", headers=headers).status_code == 200
        assert system.access.revoke_service_token("agent-controller") == {
            "name": "agent-controller",
            "revoked": True,
        }
        assert client.get("/v1/events/gkb/coast", headers=headers).status_code == 401
    assert system.access.revoke_service_token("agent-controller")["revoked"] is False
    for invalid in ("", "../x", "a" * 65, "-x"):
        with pytest.raises(ValueError):
            system.access.issue_service_token(invalid)


def test_service_token_commands_print_the_token_once_and_revoke_by_name(monkeypatch):
    from geonemo.core import cli

    settings = Settings(_env_file=None)
    access = AccessService(settings, MemoryAccessStore())
    monkeypatch.setattr(cli, "_access_service", lambda: access)
    runner = CliRunner()
    issued = runner.invoke(cli.app, ["access", "issue-service-token", "--name", "feeds"])
    assert issued.exit_code == 0, issued.output
    value = json.loads(issued.output)
    assert value["scopes"] == ["services:read"] and value["replaced"] is False
    assert access.authenticate(value["token"], access.api_resource).read_only
    assert value["token"] not in json.dumps(list(access.store.records.values()), default=str)
    revoked = runner.invoke(cli.app, ["access", "revoke-service-token", "--name", "feeds"])
    assert json.loads(revoked.output) == {"name": "feeds", "revoked": True}
    bad = runner.invoke(cli.app, ["access", "issue-service-token", "--name", "../feeds"])
    assert bad.exit_code != 0


def test_feed_reads_prune_at_most_once_an_hour(monkeypatch):
    calls = []
    clock = [1000.0]
    monkeypatch.setattr(feeds, "prune_event_feeds", lambda runtime: calls.append(1) or {})
    outbox = Outbox()
    outbox.append("north")
    service = EventFeeds(SimpleNamespace(spatial_catalog=outbox), clock=lambda: clock[0])
    service.catalog("north", after=0, limit=10)
    clock[0] += 10
    service.catalog("north", after=0, limit=10)
    assert len(calls) == 1
    clock[0] += feeds.PRUNE_INTERVAL_SECONDS
    service.catalog("north", after=0, limit=10)
    assert len(calls) == 2


def test_a_feed_read_drops_events_past_the_retention(tmp_path):
    outbox = Outbox()
    outbox.append("north", days_old=8)
    outbox.append("north")
    runtime = SimpleNamespace(
        settings=SimpleNamespace(gkb_enabled=False), spatial_catalog=outbox, repository=None
    )
    service = EventFeeds(runtime)
    assert [item["revision"] for item in service.catalog("north", after=0, limit=10).items] == [
        1,
        2,
    ]
    with pytest.raises(CursorExpired):
        service.catalog("north", after=0, limit=10)
    assert service.catalog("north", after=1, limit=10).earliest == 2


def test_the_feed_index_is_built_concurrently_only_when_missing_or_invalid(monkeypatch):
    from geonemo.core import core_schema

    class Connection:
        def __init__(self, outbox, index):
            self.outbox, self.index, self.statements = outbox, index, []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=()):
            self.statements.append(sql)
            self.row = (
                (self.outbox,)
                if "to_regclass" in sql
                else (None if self.index is None else (self.index,))
            )
            return self

        def fetchone(self):
            return self.row

    seen = []

    def connect(outbox, index):
        def factory(url, **kwargs):
            assert kwargs["autocommit"] is True
            seen.append(Connection(outbox, index))
            return seen[-1]

        return factory

    settings = Settings(_env_file=None)
    for outbox, index, expected in (
        (None, None, []),
        ("catalog.event_outbox", True, []),
        ("catalog.event_outbox", None, ["CREATE"]),
        ("catalog.event_outbox", False, ["DROP", "CREATE"]),
    ):
        monkeypatch.setattr("psycopg.connect", connect(outbox, index))
        assert core_schema.ensure_event_feed_index(settings) is (outbox is not None)
        changes = [s.split()[0] for s in seen[-1].statements if s.split()[0] != "SELECT"]
        assert changes == expected
    assert "CONCURRENTLY" in core_schema.EVENT_FEED_INDEX_STATEMENT
