# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline failure, causation, generation and zero-inference acceptance tests.

Source events reach the wake consumer through the toolkit's event feed API, which
``FeedServer`` serves in memory behind the real feed client.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr
from shapely.geometry import box, mapping

from geonemo.client.events import EventsClient
from geonemo.client.operational_records import OperationalEvent
from geonemo.core.events.gkb import GkbEventSource
from geonemo.core.events.models import Origin, SourceEvent, now, publishing
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository
from geonemo.reference.orchestration.agent_service.controller import AgentController
from geonemo.reference.orchestration.agent_service.events.cursors import MemoryCursorStore
from geonemo.reference.orchestration.agent_service.events.store import MemoryEventStore
from geonemo.reference.orchestration.agent_service.events.wake_models import WakePolicy
from geonemo.reference.orchestration.agent_service.events.wakes import (
    NO_FEED_TOKEN,
    WakeService,
    catalog_eligible,
)
from geonemo.reference.orchestration.agent_service.models import DeploymentStatus
from geonemo.reference.orchestration.agent_service.store import AgentConflictError
from test_agent_instances import Platform, body, launch, launch_instance, runtime  # noqa: F401
from test_gkb_core import _artifact

FEED_TOKEN = "feed-service-token"


class TelemetryEvents:
    """The telemetry store's event reads and writes that the agent service makes.

    Monitoring keeps the real store, which a reference part's tests may not import (R1).
    """

    def __init__(self):
        self.events = []

    def append_event(self, event):
        self.events.append(event)

    def list_events(self, *, service_id=None, event_type=None, limit=100, offset=0, **_):
        rows = [
            item
            for item in reversed(self.events)
            if service_id in {None, item.service_id} and event_type in {None, item.event_type}
        ]
        return SimpleNamespace(items=rows[offset : offset + limit], total=len(rows))


_CATALOG_FIELDS = {"id", "type", "occurred_at", "collection", "record_id", "before", "after"}
_GKB_FIELDS = {"id", "type", "occurred_at", "project_id", "artifact_id", "content_hash"}


class FeedServer:
    """The toolkit's event feed API, in memory, with its paging and expiry rules.

    Assigning ``events`` publishes them, each at its feed's next position.
    """

    def __init__(self):
        self.logs = {}
        self.dropped = {}
        self.requests = []
        self.status = None

    @property
    def events(self):
        return [item for log in self.logs.values() for item in log]

    @events.setter
    def events(self, events):
        for event in events:
            self.publish(event)

    def publish(self, event):
        if event.type == "catalog.record.changed.v1":
            feed, key = "catalog", event.collection
        else:
            feed, key = "gkb", event.project_id
        log = self.logs.setdefault((feed, key), [])
        position = self.latest(feed, key) + 1
        if feed == "catalog":
            item = {**event.model_dump(mode="json", include=_CATALOG_FIELDS), "revision": position}
        else:
            item = {
                **event.model_dump(mode="json", include=_GKB_FIELDS),
                "sequence": position,
                "origin": event.origin.model_dump(mode="json"),
            }
        log.append((position, item))
        return position

    def latest(self, feed, key):
        log = self.logs.get((feed, key)) or []
        return log[-1][0] if log else self.dropped.get((feed, key), 0)

    def drop(self, feed, key, through):
        """Prune a feed's events up to ``through``, as retention does."""
        self.dropped[feed, key] = max(self.dropped.get((feed, key), 0), through)
        self.logs[feed, key] = [e for e in self.logs.get((feed, key), []) if e[0] > through]

    def handler(self, request):
        self.requests.append(request)
        if self.status:
            return httpx.Response(self.status, json={"detail": "refused"})
        assert request.method == "GET"
        assert request.headers["authorization"] == "Bearer " + FEED_TOKEN
        _, version, area, feed, key = request.url.path.split("/")
        assert (version, area) == ("v1", "events")
        after = int(request.url.params.get("after", "0"))
        limit = int(request.url.params.get("limit", "100"))
        log = self.logs.get((feed, key)) or []
        latest = self.latest(feed, key)
        earliest = log[0][0] if log else None
        if after > latest or after < self.dropped.get((feed, key), 0):
            detail = {
                "code": "CURSOR_EXPIRED",
                "message": "the feed no longer keeps every event after this position",
                "latest": latest,
                "earliest": earliest,
            }
            return httpx.Response(410, json={"detail": detail})
        items = [item for position, item in log if position > after][:limit]
        return httpx.Response(200, json={"items": items, "latest": latest, "earliest": earliest})

    def client(self):
        return EventsClient(
            "http://services-api.test",
            token=FEED_TOKEN,
            client=httpx.Client(transport=httpx.MockTransport(self.handler)),
        )


class Cursors(MemoryCursorStore):
    def __init__(self, positions=None):
        super().__init__(positions)
        self.fail_save = False

    def save(self, feed, key, position):
        if self.fail_save:
            self.fail_save = False
            raise ConnectionError("cursor write failed")
        super().save(feed, key, position)


@pytest.fixture
def system(runtime):  # noqa: F811
    runtime.settings.agent_event_wakes_enabled = True
    source = FeedServer()
    # The consumer already follows these feeds from their start.
    cursors = Cursors(
        {("catalog", "north"): 0, ("catalog", "south"): 0, ("gkb", "coast-project"): 0}
    )
    wakes = WakeService(runtime, MemoryEventStore(), feed=source.client(), cursors=cursors)
    runtime.agent_wakes = wakes
    instance = launch(runtime)
    controller = AgentController(runtime.agent_store, Platform())
    controller.process_once()
    wakes.configure(instance.id, WakePolicy(catalog_changes=True), catch_up=False)
    wakes.reconcile(runtime.agent_store.get_instance(instance.id))
    return SimpleNamespace(
        runtime=runtime,
        source=source,
        cursors=cursors,
        wakes=wakes,
        instance=instance,
        controller=controller,
    )


def allow_gkb(system):
    instance = system.runtime.agent_store.instances[system.instance.id]
    instance.effective_release.allowed_tools.append("gkb_read")
    return instance


def knowledge(identifier, project="coast-project", origin=None):
    return SourceEvent(
        id=identifier,
        type="gkb.project.changed.v1",
        project_id=project,
        artifact_id="artifact-" + identifier,
        content_hash="sha256:" + identifier,
        origin=origin or Origin(),
    )


def event(identifier="catalog:north:1", **kwargs):
    return SourceEvent(
        id=identifier, type="catalog.record.changed.v1", collection="north", revision=1, **kwargs
    )


def tick(system):
    system.wakes._next_poll = 0
    system.wakes.tick()


def due(system):
    with system.wakes.store.transaction() as tx:
        state = tx.state(system.instance.id)
        state.pending.deadline = now() - timedelta(seconds=1)
        tx.save(system.instance.id, state)


def test_no_model_runs_while_sleeping_across_controller_restart(system):
    before, count = system.runtime.agent_store.instance_runs(system.instance.id)
    assert system.wakes.state(system.instance.id).status == "sleeping"
    for _ in range(20):
        tick(system)
        AgentController(system.runtime.agent_store, Platform()).process_once()
    after, total = system.runtime.agent_store.instance_runs(system.instance.id)
    assert total == count and after == before
    assert system.wakes.state(system.instance.id).sleeping_since


def test_queue_observations_are_operational_events(system):
    # The toolkit's operational event record; monitoring serves it as its public
    # OperationalEvent (reference/application/monitoring/tests/test_telemetry_api.py).
    system.runtime.telemetry_store = TelemetryEvents()
    system.wakes.metrics()
    page = system.runtime.telemetry_store.list_events(limit=1)
    event = page.items[0]
    assert isinstance(event, OperationalEvent)
    assert event.event_type == "agent.event-queues.v1"
    assert event.attributes["pending_wakes"] == 0


def test_launch_retry_recovers_interrupted_subscription_without_resetting_owner_policy(
    system, monkeypatch
):
    request = body(system.runtime).model_copy(
        update={"wake_policy": WakePolicy(catalog_changes=True)}
    )
    configure = system.wakes.configure

    def interrupted(*args, **kwargs):
        raise ConnectionError("launch interrupted before subscription persistence")

    with monkeypatch.context() as patch:
        patch.setattr(system.wakes, "configure", interrupted)
        with pytest.raises(ConnectionError):
            launch_instance(request, system.runtime, "interrupted-launch")
    accepted = launch_instance(request, system.runtime, "interrupted-launch")
    instance_id = accepted.instance.id
    assert system.wakes.state(instance_id).policy.catalog_changes
    configure(instance_id, WakePolicy(), catch_up=False)
    launch_instance(request, system.runtime, "interrupted-launch")
    assert not system.wakes.state(instance_id).policy.enabled


def test_burst_has_fixed_deadline_and_events_during_run_form_one_follow_up(system):
    system.source.events = [event()]
    tick(system)
    first = system.wakes.state(system.instance.id).pending
    system.source.events = [event("catalog:north:2"), event("catalog:north:3")]
    tick(system)
    pending = system.wakes.state(system.instance.id).pending
    assert pending.deadline == first.deadline and len(pending.event_ids) == 3
    due(system)
    tick(system)
    active = system.wakes.state(system.instance.id).active
    assert active.execution_id
    run = system.runtime.agent_store.claim_run()
    assert run.id == active.execution_id
    system.source.events = [event("catalog:north:4"), event("catalog:north:5")]
    tick(system)
    state = system.wakes.state(system.instance.id)
    assert state.active.id == active.id and len(state.pending.event_ids) == 2
    assert state.pending.generation == active.generation + 1
    due(system)
    tick(system)
    assert system.wakes.state(system.instance.id).active.id == active.id
    system.controller._execute_run(run)
    tick(system)
    state = system.wakes.state(system.instance.id)
    assert state.completed_generation == active.generation
    assert state.active.generation == active.generation + 1
    assert state.pending is None
    assert (
        system.runtime.agent_store.get_run(state.active.execution_id).conversation_id
        == run.conversation_id
    )


def test_cross_database_cursor_failure_redelivery_does_not_duplicate_wake(system):
    system.source.events = [event()]
    system.cursors.fail_save = True
    tick(system)
    state = system.wakes.state(system.instance.id)
    assert state.pending.generation == 1
    assert system.cursors.get("catalog", "north") == 0
    tick(system)
    state = system.wakes.state(system.instance.id)
    assert state.pending.generation == 1 and len(state.pending.event_ids) == 1
    assert system.cursors.get("catalog", "north") == 1
    reads = [r for r in system.source.requests if r.url.path.endswith("/catalog/north")]
    assert [r.url.params["after"] for r in reads[-2:]] == ["0", "0"]
    tick(system)
    assert system.wakes.state(system.instance.id).pending.generation == 1


def test_wake_preserves_all_canonical_references_when_burst_exceeds_source_batch(system):
    instance = system.runtime.agent_store.instances[system.instance.id]
    instance.effective_release.allowed_tools.append("gkb_read")
    system.wakes.configure(instance.id, WakePolicy(gkb_project_changes=True), catch_up=False)
    system.source.events = [
        SourceEvent(
            id=f"gkb:{i}",
            type="gkb.project.changed.v1",
            project_id=instance.project_id,
            artifact_id=f"artifact-{i}",
            content_hash=f"sha256:{i}",
        )
        for i in range(150)
    ]
    tick(system)
    due(system)
    tick(system)
    wake = system.wakes.state(instance.id).active
    run = system.runtime.agent_store.get_run(wake.execution_id)
    prompt = system.runtime.agent_store.conversation_messages(run.conversation_id)[-1].content
    assert "discover eligible imagery" not in prompt
    payload = json.loads(prompt[prompt.index("{") :])
    assert len(payload["artifacts"]) == 150
    assert payload["artifacts"][-1]["artifact_id"] == "artifact-149"


def test_manual_wake_idempotent_immediate_and_terminal_fenced(system):
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: system.wakes.manual(system.instance.id, "owner-key"), range(4)))
    state = system.wakes.state(system.instance.id)
    assert state.generation == 1 and state.pending.deadline <= now()
    tick(system)
    run = system.runtime.agent_store.get_run(
        system.wakes.state(system.instance.id).active.execution_id
    )
    system.controller.process_once()
    tick(system)
    assert system.wakes.state(system.instance.id).status == "sleeping"
    system.wakes.manual(system.instance.id, "owner-key")
    assert system.wakes.state(system.instance.id).pending is None
    assert (
        run.conversation_id == system.instance.conversation_id
        or system.instance.conversation_id is None
    )
    system.runtime.agent_store.update_deployment(
        system.instance.deployment_id, status=DeploymentStatus.STOPPED
    )
    with pytest.raises(AgentConflictError, match="healthy"):
        system.wakes.manual(system.instance.id, "another-key")


def test_self_and_cycle_suppression_do_not_discard_external_events(system):
    instance = system.runtime.agent_store.get_instance(system.instance.id)
    # Fixture role already approved read; permission admission is tested separately.
    system.runtime.agent_store.instances[instance.id].effective_release.allowed_tools.append(
        "gkb_read"
    )
    system.wakes.configure(instance.id, WakePolicy(gkb_project_changes=True), catch_up=False)

    def knowledge(identifier, origin):
        return SourceEvent(
            id=identifier,
            type="gkb.project.changed.v1",
            project_id=instance.project_id,
            artifact_id="artifact-" + identifier,
            content_hash="sha256:abc",
            origin=origin,
        )

    system.source.events = [
        knowledge("self", Origin(instance_id=instance.id)),
        knowledge("cycle", Origin(instance_id="B", ancestry=[instance.id, "B"])),
        knowledge("human", Origin()),
    ]
    tick(system)
    state = system.wakes.state(instance.id)
    assert state.pending.event_ids == ["human"]
    with system.wakes.store.transaction() as tx:
        rows, _ = tx.decisions(instance.id)
    assert {r["decision"] for r in rows} == {"suppressed_self", "suppressed_ancestry", "admitted"}
    due(system)
    tick(system)
    origin = system.wakes.origin(instance.id, "trusted-run")
    assert origin.instance_id == instance.id and instance.id in origin.ancestry


def test_scope_positive_overlap_transitions_and_unknown_footprints():
    instance = SimpleNamespace(collections=["north"])
    selector = {"region": mapping(box(0, 0, 1, 1)), "filters": {"product": "S2MSI2A"}}
    inside = {"product": "S2MSI2A", "footprint": mapping(box(0, 0, 0.5, 0.5))}
    boundary = {"product": "S2MSI2A", "footprint": mapping(box(1, 0, 2, 1))}
    outside = {"product": "S2MSI2A", "footprint": mapping(box(2, 0, 3, 1))}
    assert catalog_eligible(instance, event(before=inside, after=outside), selector)
    assert catalog_eligible(instance, event(before=outside, after=inside), selector)
    assert not catalog_eligible(instance, event(after=boundary), selector)
    assert catalog_eligible(
        instance, event(after={"product": "S2MSI2A", "footprint": None}), selector
    )
    assert not catalog_eligible(instance, event(after={**inside, "product": "other"}), selector)
    assert not catalog_eligible(instance, event().model_copy(update={"collection": "south"}))


def test_canonical_publication_wakes_through_the_feed_with_its_origin(system, tmp_path):
    """A real GKB feed read behind the fake API: an agent's own publication is suppressed."""
    instance = allow_gkb(system)
    system.wakes.configure(instance.id, WakePolicy(gkb_project_changes=True), catch_up=False)
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    artifact = _artifact()
    with publishing(Origin(instance_id=instance.id, run_id="run-A", ancestry=[instance.id])):
        repository.commit(artifact)
    page = GkbEventSource(repository).read("coast")
    for item in page.items:
        system.source.publish(
            SourceEvent.model_validate({**item, "project_id": instance.project_id})
        )
    tick(system)
    with system.wakes.store.transaction() as tx:
        rows, _ = tx.decisions(instance.id)
    assert [r["decision"] for r in rows] == ["suppressed_self"]
    assert system.wakes.state(instance.id).pending is None


def test_gkb_projection_outage_does_not_delay_event_and_metadata_cannot_forge_origin(tmp_path):
    from geonemo.knowledge.gkb.sink import RepositoryKnowledgeSink

    class BrokenProjection:
        def preflight(self, *args, **kwargs):
            return None

        def register(self, *args, **kwargs):
            raise ConnectionError("projection unavailable")

    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    artifact = _artifact()
    sink = RepositoryKnowledgeSink(repository, catalog=BrokenProjection())
    with publishing(Origin(instance_id="trusted", run_id="trusted-run", ancestry=["trusted"])):
        receipt = sink.contribute_artifact(artifact, idempotency_key="canonical-outage")
    assert receipt.durability == "committed"
    item = GkbEventSource(repository).read("coast").items[0]
    assert item["artifact_id"] == artifact.artifact_id
    assert item["origin"]["instance_id"] == "trusted" and item["sequence"] == 1
    assert repository.get(item["artifact_id"]).content_hash == item["content_hash"]


def test_disable_cancels_automatic_pending_but_preserves_manual(system):
    system.source.events = [event()]
    tick(system)
    system.wakes.configure(system.instance.id, WakePolicy())
    assert system.wakes.state(system.instance.id).pending is None
    system.wakes.manual(system.instance.id, "manual-after-disable")
    system.wakes.configure(system.instance.id, WakePolicy())
    assert system.wakes.state(system.instance.id).pending.cause == "manual"


def test_gkb_policy_never_widens_read_capabilities(system):
    with pytest.raises(AgentConflictError, match="gkb_read"):
        system.wakes.configure(system.instance.id, WakePolicy(gkb_project_changes=True))


def test_dispatch_crash_replays_existing_run_and_sleep_entry_keeps_new_event(system, monkeypatch):
    system.wakes.manual(system.instance.id, "crash-wake")
    original = system.runtime.agent_store.create_run
    fail = [True]

    def create(*args, **kwargs):
        result = original(*args, **kwargs)
        if fail[0]:
            fail[0] = False
            raise ConnectionError("lost enqueue receipt")
        return result

    monkeypatch.setattr(system.runtime.agent_store, "create_run", create)
    tick(system)
    assert system.wakes.state(system.instance.id).active
    tick(system)
    assert (
        len(
            [
                r
                for r in system.runtime.agent_store.runs.values()
                if r.idempotency_key.startswith("event-wake:")
            ]
        )
        == 1
    )
    system.controller.process_once()
    original_quiescent = system.wakes._quiescent

    def completion(instance, tx=None):
        result = original_quiescent(instance, tx)
        source = event("completion-race")
        tx.insert(source)
        system.wakes._route(tx, source, [instance])
        return result

    monkeypatch.setattr(system.wakes, "_quiescent", completion)
    tick(system)
    state = system.wakes.state(system.instance.id)
    assert state.pending.event_ids == ["completion-race"] and state.status == "queued"


def test_retired_workflow_cannot_wake_or_reenter_scheduler(system):
    instance = system.runtime.agent_store.instances[system.instance.id]
    instance.work_mode = "collection_vessel_reports"
    with pytest.raises(AgentConflictError, match="stop this instance and relaunch"):
        system.wakes.manual(instance.id, "retired-wake")
    with pytest.raises(AgentConflictError, match="retired"):
        system.wakes.reconcile(instance)


def test_positions_advance_per_feed_and_a_restart_continues_after_them(system):
    instance = allow_gkb(system)
    system.wakes.configure(
        instance.id, WakePolicy(catalog_changes=True, gkb_project_changes=True), catch_up=False
    )
    system.source.events = [event("catalog:north:1"), event("catalog:north:2")]
    system.source.events = [event("catalog:south:1").model_copy(update={"collection": "south"})]
    system.source.events = [knowledge("first")]
    tick(system)
    assert system.cursors.positions == {
        ("catalog", "north"): 2,
        ("catalog", "south"): 1,
        ("gkb", "coast-project"): 1,
    }
    assert len(system.wakes.state(instance.id).pending.event_ids) == 4
    # Another controller process continues from the stored positions.
    restarted = WakeService(
        system.runtime, system.wakes.store, feed=system.source.client(), cursors=system.cursors
    )
    system.source.events = [event("catalog:north:3")]
    restarted._next_poll = 0
    restarted.tick()
    reads = [r for r in system.source.requests if r.url.path.endswith("/catalog/north")]
    assert reads[-1].url.params["after"] == "2"
    assert system.cursors.get("catalog", "north") == 3
    pending = system.wakes.state(instance.id).pending
    assert pending.event_ids[-1] == "catalog:north:3" and len(pending.event_ids) == 5


def test_a_new_subscription_starts_at_the_feed_end(system):
    instance = allow_gkb(system)
    del system.cursors.positions["gkb", "coast-project"]
    system.source.events = [knowledge("before-1"), knowledge("before-2")]
    system.wakes.configure(instance.id, WakePolicy(gkb_project_changes=True))
    catch_up = system.wakes.state(instance.id).pending
    assert catch_up.cause == "catch_up"
    tick(system)
    assert system.cursors.get("gkb", "coast-project") == 2
    with system.wakes.store.transaction() as tx:
        assert tx.decisions(instance.id)[1] == 0  # no backlog was routed
    system.source.events = [knowledge("after")]
    tick(system)
    with system.wakes.store.transaction() as tx:
        rows, _ = tx.decisions(instance.id)
    assert [(r["event"]["id"], r["decision"]) for r in rows] == [("after", "admitted")]


def test_an_expired_position_jumps_to_the_feed_end_and_catches_up(system):
    system.source.events = [event(f"catalog:north:{n}") for n in range(1, 5)]
    system.source.drop("catalog", "north", through=3)
    tick(system)
    assert system.cursors.get("catalog", "north") == 4
    state = system.wakes.state(system.instance.id)
    catch_up = state.active  # immediate, so already dispatched
    assert catch_up.cause == "catch_up" and catch_up.event_ids == [] and state.pending is None
    assert "catalog:north:4" not in system.wakes.store.events  # the dropped range is skipped
    system.source.events = [event("catalog:north:5")]
    tick(system)
    pending = system.wakes.state(system.instance.id).pending
    assert pending.generation == catch_up.generation + 1
    assert pending.event_ids == ["catalog:north:5"]


def test_the_first_start_catches_up_every_follower_once(system):
    system.cursors.positions.clear()
    system.source.events = [event("catalog:north:1")]
    tick(system)
    assert system.cursors.positions == {("catalog", "north"): 1, ("catalog", "south"): 0}
    state = system.wakes.state(system.instance.id)
    assert state.active.cause == "catch_up" and state.generation == 1
    assert "catalog:north:1" not in system.wakes.store.events
    tick(system)
    assert system.wakes.state(system.instance.id).generation == 1


def _stop_once(system, monkeypatch, stop_at):
    """Make the consumer stop once, at a position write or at its catch-up."""
    if stop_at == "position-write":
        system.cursors.fail_save = True
        return
    catch_up = system.wakes._catch_up
    calls = []

    def stopping(followers):
        if not calls:
            calls.append(1)
            raise ConnectionError("the controller stopped")
        catch_up(followers)

    monkeypatch.setattr(system.wakes, "_catch_up", stopping)


def _caught_up(system):
    state = system.wakes.state(system.instance.id)
    return state.active is not None and state.active.cause == "catch_up"


@pytest.mark.parametrize("stop_at", ["position-write", "catch-up"])
def test_a_stop_around_an_expired_cursor_never_loses_the_catch_up(system, monkeypatch, stop_at):
    system.source.events = [event(f"catalog:north:{n}") for n in range(1, 5)]
    system.source.drop("catalog", "north", through=3)
    _stop_once(system, monkeypatch, stop_at)
    tick(system)
    # The position moves only after the catch-up is queued.
    assert system.cursors.get("catalog", "north") == 0
    tick(system)
    assert system.cursors.get("catalog", "north") == 4 and _caught_up(system)


@pytest.mark.parametrize("stop_at", ["position-write", "catch-up"])
def test_a_stop_during_the_first_start_never_loses_the_catch_up(system, monkeypatch, stop_at):
    system.cursors.positions.clear()
    system.source.events = [event("catalog:north:1")]
    _stop_once(system, monkeypatch, stop_at)
    tick(system)
    if stop_at == "catch-up":
        assert system.cursors.positions == {}  # nothing stored before the catch-up
    tick(system)
    assert system.cursors.positions == {("catalog", "north"): 1, ("catalog", "south"): 0}
    # A failed position write repeats the catch-up rather than losing it (at least once).
    repeats = 2 if stop_at == "position-write" else 1
    assert _caught_up(system) and system.wakes.state(system.instance.id).generation == repeats


def test_without_a_feed_credential_wakes_report_themselves_unavailable(system):
    from geonemo.reference.orchestration.agent_service.events.feed_access import SelfIssuedFeed
    from geonemo.reference.orchestration.agent_service.part import _event_feed
    from geonemo.reference.orchestration.agent_service.status_probes import event_wakes_detail

    # Without a configured token the controller issues its own, from the access store.
    feed = _event_feed(system.runtime)
    assert isinstance(feed, SelfIssuedFeed) and not feed.available
    configured = SimpleNamespace(
        settings=system.runtime.settings.model_copy(
            update={"event_feed_token": SecretStr("configured")}
        )
    )
    assert isinstance(_event_feed(configured), EventsClient)

    system.runtime.telemetry_store = TelemetryEvents()
    # Neither a token nor an access store: nothing to read the feeds with.
    wakes = WakeService(system.runtime, system.wakes.store, feed=feed, cursors=system.cursors)
    system.source.events = [event()]
    wakes._next_poll = 0
    wakes.tick()
    assert system.source.requests == []  # never a direct outbox read either
    assert system.wakes.state(system.instance.id).pending is None
    assert wakes.availability() == {"available": False, "detail": NO_FEED_TOKEN}
    wakes.metrics()
    page = system.runtime.telemetry_store.list_events(limit=1)
    observation = page.items[0]
    assert observation.attributes["event_feeds"]["available"] is False
    assert observation.severity == "warning" and observation.outcome == "unavailable"
    state, detail = event_wakes_detail(system.runtime)
    assert state == "degraded" and NO_FEED_TOKEN in detail


def test_a_refused_feed_credential_is_reported_and_nothing_moves(system):
    system.source.events = [event()]
    system.source.status = 401
    tick(system)
    assert system.wakes.availability() == {
        "available": False,
        "detail": "the event feed refused its credential",
    }
    assert system.cursors.get("catalog", "north") == 0
    system.source.status = None
    tick(system)
    assert system.wakes.availability()["available"] is True
    assert system.wakes.state(system.instance.id).pending.event_ids == [event().id]


def test_failed_wake_is_visible_and_only_owner_action_restarts_it(system):
    system.wakes.manual(system.instance.id, "first-wake")
    tick(system)
    active = system.wakes.state(system.instance.id).active

    class FailingPlatform(Platform):
        def invoke(self, *args, **kwargs):
            raise RuntimeError("model turn failed")

    AgentController(system.runtime.agent_store, FailingPlatform()).process_once()
    tick(system)
    failed = system.wakes.state(system.instance.id)
    assert failed.last_outcome == "failed" and failed.operator_required
    system.source.events = [event("after-failure")]
    tick(system)
    due(system)
    tick(system)
    assert system.wakes.state(system.instance.id).active is None
    system.wakes.manual(system.instance.id, "owner-retry")
    tick(system)
    state = system.wakes.state(system.instance.id)
    assert state.active and state.active.id != active.id
    system.controller.process_once()
    tick(system)
    assert system.wakes.state(system.instance.id).status == "sleeping"


def test_enabling_new_trigger_catches_up_once_and_disabling_filters_pending_sources(system):
    instance = system.runtime.agent_store.get_instance(system.instance.id)
    system.runtime.agent_store.instances[instance.id].effective_release.allowed_tools.append(
        "gkb_read"
    )
    system.wakes.configure(instance.id, WakePolicy(catalog_changes=True, gkb_project_changes=True))
    first = system.wakes.state(instance.id).pending
    system.wakes.configure(instance.id, WakePolicy(catalog_changes=True, gkb_project_changes=True))
    assert system.wakes.state(instance.id).generation == first.generation
    system.source.events = [
        event(),
        SourceEvent(
            id="external-knowledge",
            type="gkb.project.changed.v1",
            project_id=instance.project_id,
            artifact_id="canonical-reference",
            content_hash="hash",
        ),
    ]
    tick(system)
    system.wakes.configure(instance.id, WakePolicy(gkb_project_changes=True), catch_up=False)
    state = system.wakes.state(instance.id)
    # The admitted active catch-up is serialized; only unclaimed source input is filtered.
    if state.pending:
        assert event().id not in state.pending.event_ids


def test_merged_wake_retains_independent_source_executions_and_separate_conversations(system):
    from geonemo.client.agent_runs import AgentTraceRelation

    store = system.runtime.agent_store
    instance = system.instance
    originals = []
    for index in range(2):
        conversation = store.create_conversation(
            agent_id=instance.agent_id,
            deployment_id=instance.deployment_id,
            project_id=instance.project_id,
            title=None,
        )
        run = store.create_run(
            conversation.id,
            "source",
            trace_relations=[AgentTraceRelation(workflow_execution_id=f"source-{index}")],
        )
        # Finish fixture origins before scheduling the downstream instance.
        assert store.claim_run().id == run.id
        store.complete_run(
            run.id, content="done", platform_session_id="fixture", trace_id=None, trace_url=None
        )
        originals.append(run)
    # Producer origins travel with canonical publications; catalog feed items carry none.
    allow_gkb(system)
    system.wakes.configure(instance.id, WakePolicy(gkb_project_changes=True), catch_up=False)
    system.source.events = [
        knowledge(
            f"merged:{i}",
            project=instance.project_id,
            origin=Origin(run_id=run.id, trace_relations=store.run_trace_relations(run.id)),
        )
        for i, run in enumerate(originals)
    ]
    tick(system)
    due(system)
    tick(system)
    active = system.wakes.state(instance.id).active
    downstream = store.get_run(active.execution_id)
    associations = store.run_trace_relations(downstream.id)
    assert {r.predecessor_run_id for r in associations if r.predecessor_run_id} == {
        r.id for r in originals
    }
    assert {r.workflow_execution_id for r in associations} == {
        "source-0",
        "source-1",
        active.workflow_execution_id,
    }
    assert downstream.conversation_id not in {r.conversation_id for r in originals}
    assert store.list_runs(related_to_run_id=downstream.id)[1] == 2
