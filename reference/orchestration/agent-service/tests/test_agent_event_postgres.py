# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task-owned PostgreSQL tests for atomic event routing and shared catalog writes."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from shapely.geometry import box, mapping

from geonemo.client.source_events import SourceEvent
from geonemo.core.events.catalog import CatalogEventSource
from geonemo.core.events.feed import CursorExpired
from geonemo.knowledge.spatial_catalog.base import SpatialPatch, SpatialRecord
from geonemo.knowledge.spatial_catalog.postgres import PostgresSpatialCatalog
from geonemo.reference.orchestration.agent_service.events.cursors import PostgresCursorStore
from geonemo.reference.orchestration.agent_service.events.store import PostgresEventStore
from geonemo.reference.orchestration.agent_service.events.wake_models import (
    WaitingState,
    WakePolicy,
)
from test_agent_hosting import IMAGE_PREFIX, IMAGE_REF, _archive, admit_agent_root
from test_agent_instance_postgres import postgres_store, seed  # noqa: F401


def test_postgres_wake_transactions_rollback_and_recover(postgres_store):  # noqa: F811
    postgres_store.ensure_schema()
    _, release, _ = seed(postgres_store)
    instance = postgres_store.create_instance(
        base=release,
        admitted=admit_agent_root(
            _archive(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)
        ),
        name="Event test",
        specialization={},
        initial_prompt="Discover",
        project_id="project",
        collections=["north"],
        swarm_name=None,
        ttl_seconds=None,
        request_digest="events",
        idempotency_key="events",
    )
    store = PostgresEventStore(postgres_store)
    event = SourceEvent(
        id="catalog:north:1", type="catalog.record.changed.v1", collection="north", revision=1
    )
    with pytest.raises(ConnectionError):
        with store.transaction() as tx:
            tx.insert(event)
            tx.save(instance.id, WaitingState(policy=WakePolicy(catalog_changes=True)))
            raise ConnectionError("crash before commit")
    with store.transaction() as tx:
        assert tx.unrouted() == [] and (not tx.state(instance.id).policy.enabled)

    def deliver(_):
        with PostgresEventStore(postgres_store).transaction() as tx:
            tx.insert(event)
            tx.decision(instance.id, event.id, "suppressed_self")
            tx.routed(event.id)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(deliver, range(4)))
    with PostgresEventStore(postgres_store).transaction() as tx:
        assert tx.unrouted() == []
        assert tx.event(event.id) == event
        rows, total = tx.decisions(instance.id)
        assert total == 1 and rows[0]["decision"] == "suppressed_self"
        assert tx.stats()["model_runs_while_sleeping"] == 0
        tx.prune()


def test_catalog_transactional_meaningful_events_through_the_feed(postgres_store):  # noqa: F811
    catalog = PostgresSpatialCatalog(postgres_store.dsn, collection="north")
    catalog.ensure_schema()
    source = CatalogEventSource(catalog)

    def read(after):
        return [
            SourceEvent.model_validate(item) for item in source.read("north", after=after).items
        ]

    row = SpatialRecord(
        source_id="older-backfill",
        collection="north",
        product="S2MSI2A",
        footprint=mapping(box(0, 0, 1, 1)),
        payload={"_media_assets": {"inventory": "one"}},
    )
    catalog.upsert_many([row])
    first = read(0)
    assert len(first) == 1 and first[0].revision == 1 and (first[0].before is None)
    assert read(1) == []
    catalog.upsert_many([row])
    catalog.patch_many(
        [
            SpatialPatch(
                source_id="older-backfill",
                collection="north",
                present=frozenset({"metadata"}),
                values={
                    "metadata": {
                        "_media_assets": {"inventory": "one"},
                        "_embedding_status": "ready",
                    },
                },
            )
        ]
    )
    assert read(1) == []
    # Reading never claims: the same position reads the same events again.
    assert read(0)[0].id == first[0].id
    catalog.patch_many(
        [
            SpatialPatch(
                source_id="older-backfill",
                collection="north",
                present=frozenset({"source_checksum"}),
                values={"source_checksum": "new-source-hash"},
            )
        ]
    )
    changed = read(1)
    assert len(changed) == 1 and changed[0].revision == 2
    assert changed[0].before["source_checksum"] is None
    assert changed[0].after["source_checksum"] == "new-source-hash"
    with pytest.raises(ConnectionError):
        with catalog._connect() as conn:
            conn.execute("UPDATE catalog.image_records SET source_checksum='rolled-back'")
            raise ConnectionError("transaction interrupted")
    assert read(2) == []
    catalog.patch_many(
        [
            SpatialPatch(
                source_id="older-backfill",
                collection="north",
                present=frozenset({"footprint"}),
                values={"footprint": mapping(box(2, 2, 3, 3))},
            )
        ]
    )
    shifted = read(2)
    assert len(shifted) == 1 and shifted[0].revision == 3
    assert shifted[0].before["footprint"] != shifted[0].after["footprint"]
    page = source.read("north", after=0, limit=2)
    assert [item["revision"] for item in page.items] == [1, 2]
    assert (page.latest, page.earliest) == (3, 1)
    # Pruning by age drops the oldest revisions as a prefix; older positions expire.
    with catalog._connect() as conn:
        conn.execute(
            "UPDATE catalog.event_outbox SET created_at=now()-interval '8 days' "
            "WHERE (record->>'revision')::bigint <= 2"
        )
    assert source.prune() == 2
    with pytest.raises(CursorExpired):
        source.read("north", after=1)
    assert [item["revision"] for item in source.read("north", after=2).items] == [3]


def test_wake_consumer_positions_persist_in_the_agent_schema(postgres_store):  # noqa: F811
    postgres_store.ensure_schema()
    cursors = PostgresCursorStore(postgres_store)
    assert cursors.empty() and cursors.get("catalog", "north") is None
    cursors.save("catalog", "north", 7)
    cursors.save("catalog", "north", 9)
    cursors.save("gkb", "coast", 1)
    assert not cursors.empty()
    assert (cursors.get("catalog", "north"), cursors.get("gkb", "coast")) == (9, 1)


def test_postgres_access_store_prunes_expired_feed_credentials(postgres_store, monkeypatch):  # noqa: F811
    """Restarted controllers' expired names are pruned in PostgreSQL too."""
    from types import SimpleNamespace

    from geonemo.core.access import security
    from geonemo.core.access.security import SERVICE_PRUNE_AFTER_SECONDS, AccessService
    from geonemo.core.access.store import PostgresAccessStore
    from geonemo.core.config import Settings

    postgres_store.ensure_schema()
    now = [1_000_000.0]
    monkeypatch.setattr(security, "time", SimpleNamespace(time=lambda: now[0]))
    store = PostgresAccessStore(postgres_store.dsn)
    access = AccessService(Settings(_env_file=None), store)
    old = access.issue_service_token("wakes.old", lifetime=86_400)
    valid = access.issue_service_token("monitoring.valid", lifetime=3 * 86_400)
    now[0] += 86_400 + SERVICE_PRUNE_AFTER_SECONDS
    issued = access.issue_service_token("wakes.new", lifetime=86_400)
    assert issued["pruned"] == 1
    assert sorted(row["name"] for row in store.list("service_credential")) == [
        "monitoring.valid",
        "wakes.new",
    ]
    assert len([row for row in store.list("credential") if row["kind"] == "service"]) == 2
    assert store.get("credential", security.digest(old["token"])) is None
    assert access.authenticate(valid["token"], access.api_resource).read_only
    assert access.authenticate(issued["token"], access.api_resource).read_only


def test_postgres_access_store_prunes_other_expired_records(postgres_store, monkeypatch):  # noqa: F811
    """Expired sessions, flows and credentials are pruned in PostgreSQL too."""
    from types import SimpleNamespace

    from geonemo.core.access import security
    from geonemo.core.access.security import (
        EXPIRED_PRUNE_AFTER_SECONDS,
        PERSONAL_PRUNE_AFTER_SECONDS,
        AccessService,
    )
    from geonemo.core.access.store import PostgresAccessStore
    from geonemo.core.config import Settings

    postgres_store.ensure_schema()
    now = [1_000_000.0]
    monkeypatch.setattr(security, "time", SimpleNamespace(time=lambda: now[0]))
    store = PostgresAccessStore(postgres_store.dsn)
    access = AccessService(Settings(_env_file=None), store)

    def issue(kind, lifetime):
        return access.issue(
            "user", ["services:read"], access.api_resource, lifetime=lifetime, kind=kind
        )

    valid, _ = issue("access", 3 * 86_400)
    _, delegation = issue("delegation", 300)
    _, personal = issue("personal", 300)
    service = access.issue_service_token("wakes.a", lifetime=300)
    store.put("oidc_flow", "flow", {"state": "x", "expires_at": now[0] + 600})
    store.put("refresh", "refresh", {"family": "f", "used": True, "expires_at": now[0] + 600})
    store.put("user", "user", {"id": "user"})
    session = access.session("user")
    now[0] += 600 + EXPIRED_PRUNE_AFTER_SECONDS
    assert store.expired("session", now[0], limit=10) == []
    others = store.expired("credential", now[0], limit=10, exclude=("service", "personal"))
    assert [key for key, _ in others] == [delegation["id"]]
    listed = store.expired("credential", now[0], limit=10, only=("personal",))
    assert [key for key, _ in listed] == [personal["id"]]
    assert access.prune_expired(limit=2) == 2
    assert store.get("credential", delegation["id"]) is None
    assert access.prune_expired() == 1 and access.prune_expired() == 0
    assert store.get("oidc_flow", "flow") is None and store.get("refresh", "refresh") is None
    # Kept: the valid credential and session, the listed personal token, the service
    # credential (its own pruning), and records with no expiry.
    assert access.authenticate(valid, access.api_resource).user_id == "user"
    assert access.browser(session).user_id == "user"
    assert store.get("credential", personal["id"]) is not None
    assert store.get("credential", security.digest(service["token"])) is not None
    assert store.get("user", "user") == {"id": "user"}
    now[0] += PERSONAL_PRUNE_AFTER_SECONDS
    assert access.prune_expired() >= 1
    assert store.get("credential", personal["id"]) is None
