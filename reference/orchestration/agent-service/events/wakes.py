# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Services-owned subscription routing and serialized, restartable wake generations.

Source events come from the toolkit's read-only event feeds, over HTTP with a service
credential (decision P93). For each collection and project that a subscribed instance
follows, the controller reads the feed after its stored position, journals and routes
each event, and then moves the position on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from datetime import timedelta

from geonemo.client.agent_runs import AgentTraceRelation
from geonemo.client.errors import ServicesClientError
from geonemo.client.events import EventCursorExpiredError
from geonemo.client.source_events import Origin, SourceEvent, now
from geonemo.reference.orchestration.agent_service.models import DeploymentStatus, RunStatus
from geonemo.reference.orchestration.agent_service.store import (
    AgentConflictError,
    AgentNotFoundError,
)

from .wake_models import Wake

TERMINAL = {
    DeploymentStatus.STOPPING,
    DeploymentStatus.STOPPED,
    DeploymentStatus.EXPIRED,
    DeploymentStatus.FAILED,
}
FEED_PAGE = 100
FEED_PAGES_PER_TICK = 10
NO_FEED_TOKEN = "event feeds need GEONEMO_EVENT_FEED_TOKEN or the shared access store"


def _source_event(item):
    """A feed item as the journal's source event; the feed position is not part of it."""
    value = item.model_dump(mode="json", exclude={"sequence"})
    if value.get("origin") is None:
        value.pop("origin", None)
    return SourceEvent.model_validate(value)


def _position(item):
    return item.revision if item.type == "catalog.record.changed.v1" else item.sequence


def catalog_eligible(instance, event, selector=None):
    if event.collection not in instance.collections:
        return False
    from .selectors import matches

    return matches(selector, event)


class WakeService:
    def __init__(self, runtime, store, feed=None, cursors=None):
        """``feed`` reads the toolkit's event feeds (``geonemo.client.events.EventsClient``);
        without one, event wakes are unavailable. ``cursors`` keeps the feed positions.
        """
        from .cursors import MemoryCursorStore

        self.runtime, self.store = runtime, store
        self.feed = feed
        self.cursors = cursors if cursors is not None else MemoryCursorStore()
        self._next_poll = 0.0
        self._next_prune = 0.0
        self._next_metrics = 0.0
        self._feeds = {"available": feed is not None, "detail": "" if feed else NO_FEED_TOKEN}
        self._behind = {}
        self._warned = False

    def state(self, instance_id):
        with self.store.transaction() as tx:
            return tx.state(instance_id)

    def subscribed(self, instance_id):
        return self.state(instance_id).policy.enabled

    def _instances(self):
        offset = 0
        while True:
            rows, total = self.runtime.agent_store.list_instances(limit=100, offset=offset)
            yield from rows
            offset += len(rows)
            if offset >= total or not rows:
                break

    def _healthy(self, instance):
        deployment = self.runtime.agent_store.get_deployment(instance.deployment_id)
        return deployment.status == DeploymentStatus.HEALTHY and (
            deployment.expires_at is None or deployment.expires_at > now()
        )

    def _admit(self, tx, instance, state, event_id, cause, *, immediate=False, ancestry=()):
        if state.pending is None:
            state.generation += 1
            state.pending = Wake(
                id=f"{instance.id}:{state.generation}",
                generation=state.generation,
                cause=cause,
                workflow_execution_id=str(uuid.uuid4()),
                deadline=now()
                + timedelta(seconds=0 if immediate else state.policy.debounce_seconds),
            )
        pending = state.pending
        if event_id and event_id not in pending.event_ids:
            pending.event_ids.append(event_id)
        pending.ancestry = sorted(set(pending.ancestry) | set(ancestry))
        if immediate:
            pending.deadline = now()
        if state.active is None and state.status == "sleeping":
            state.status, state.sleeping_since, state.sleep_reason = "queued", None, None
        tx.save(instance.id, state)
        return pending

    def configure(self, instance_id, policy, *, catch_up=True):
        instance = self.runtime.agent_store.get_instance(instance_id)
        deployment = self.runtime.agent_store.get_deployment(instance.deployment_id)
        if deployment.status in TERMINAL or (
            deployment.expires_at and deployment.expires_at <= now()
        ):
            raise AgentConflictError("terminal deployments cannot change wake policy")
        if (
            policy.gkb_project_changes
            and "gkb_read" not in instance.effective_release.allowed_tools
        ):
            raise AgentConflictError("GKB wake policy requires the existing gkb_read capability")
        with self.store.transaction() as tx:
            state = tx.state(instance_id)
            added_trigger = (policy.catalog_changes and not state.policy.catalog_changes) or (
                policy.gkb_project_changes and not state.policy.gkb_project_changes
            )
            state.initialized = True
            if state.policy.interval_seconds != policy.interval_seconds:
                state.next_interval_at = (
                    now() + timedelta(seconds=policy.interval_seconds)
                    if policy.interval_seconds
                    else None
                )
            state.policy = policy.model_copy(deep=True)
            if added_trigger and catch_up and self._healthy(instance):
                self._admit(tx, instance, state, None, "catch_up", immediate=True)
            if state.pending and state.pending.cause != "manual":
                pending = state.pending
                if pending.event_ids:
                    pending.event_ids = [
                        identifier
                        for identifier in pending.event_ids
                        if (
                            tx.event(identifier).type == "catalog.record.changed.v1"
                            and policy.catalog_changes
                        )
                        or (
                            tx.event(identifier).type == "gkb.project.changed.v1"
                            and policy.gkb_project_changes
                        )
                    ]
                    if not pending.event_ids:
                        pending.outcome, pending.completed_at = "cancelled", now()
                        tx.history_save(instance_id, pending)
                        state.pending = None
            if not policy.enabled:
                if state.pending and state.pending.cause != "manual":
                    state.pending.outcome, state.pending.completed_at = "cancelled", now()
                    tx.history_save(instance_id, state.pending)
                    state.pending = None
                if state.active is None and state.pending is None:
                    state.status, state.sleep_reason, state.sleeping_since = "idle", None, None
            tx.save(instance_id, state)
        return state

    def manual(self, instance_id, key):
        instance = self.runtime.agent_store.get_instance(instance_id)
        if instance.work_mode != "interactive":
            from geonemo.reference.orchestration.agent_service.execution import RETIRED_MESSAGE

            raise AgentConflictError(RETIRED_MESSAGE)
        if not self._healthy(instance):
            raise AgentConflictError("manual wake requires an unexpired healthy deployment")
        event_id = "manual:" + hashlib.sha256((instance_id + "\0" + key).encode()).hexdigest()
        event = SourceEvent(id=event_id, type="agent.wake.requested.v1")
        with self.store.transaction() as tx:
            tx.insert(event)
            # An already routed idempotency key can never create another generation.
            if not tx.is_routed(event_id):
                state = tx.state(instance_id)
                state.operator_required = False
                pending = self._admit(tx, instance, state, event_id, "manual", immediate=True)
                pending.cause = "manual"
                tx.save(instance_id, state)
                tx.decision(instance_id, event_id, "admitted", pending.id)
                tx.routed(event_id)
            return tx.state(instance_id)

    def _route(self, tx, event, instances):
        for instance in instances:
            state = tx.state(instance.id)
            policy = state.policy
            if event.type == "catalog.record.changed.v1":
                if not policy.catalog_changes or not catalog_eligible(
                    instance, event, tx.execution_control(instance.id).get("event_selector")
                ):
                    continue
            elif event.type == "gkb.project.changed.v1":
                if not policy.gkb_project_changes or event.project_id != instance.project_id:
                    continue
            else:
                continue
            decision = None
            if event.origin.instance_id == instance.id:
                decision = "suppressed_self"
            elif instance.id in event.origin.ancestry:
                decision = "suppressed_ancestry"
            elif not self._healthy(instance):
                decision = "inactive_deployment"
            if decision:
                tx.decision(instance.id, event.id, decision)
                continue
            wake = self._admit(
                tx,
                instance,
                state,
                event.id,
                event.type,
                ancestry=[
                    *event.origin.ancestry,
                    *([event.origin.instance_id] if event.origin.instance_id else []),
                ],
            )
            tx.decision(instance.id, event.id, "admitted", wake.id)
        tx.routed(event.id)

    def origin(self, instance_id, run_id=None):
        state = self.state(instance_id)
        active = state.active
        try:
            relations = self.runtime.agent_store.run_trace_relations(run_id) if run_id else []
        except AgentNotFoundError:
            relations = []
        with self.store.transaction() as tx:
            task = next((task for task in tx.tasks(instance_id) if task.run_id == run_id), None)
        return Origin(
            instance_id=instance_id,
            trace_relations=relations,
            run_id=run_id,
            wake_id=task.activation_id if task else (active.id if active else None),
            ancestry=sorted(
                set(task.ancestry if task else (active.ancestry if active else [])) | {instance_id}
            ),
        )

    def _quiescent(self, instance, tx=None):
        if instance.work_mode != "interactive":
            from geonemo.reference.orchestration.agent_service.execution import RETIRED_MESSAGE

            raise AgentConflictError(RETIRED_MESSAGE)
        agents = self.runtime.agent_store
        if any(
            agents.instance_active_run(instance.id, status=s)
            for s in [RunStatus.RUNNING, RunStatus.QUEUED]
        ):
            return False, False
        execution = getattr(self.runtime, "agent_execution", None)
        if execution and execution.durable(instance):
            return execution.quiescent(instance, tx)
        if not instance.initial_run_id and instance.run_immediately or instance.error:
            return False, bool(instance.error)
        latest, _ = agents.instance_runs(instance.id, limit=1)
        return True, bool(latest and latest[0].status in {RunStatus.FAILED, RunStatus.CANCELLED})

    def _dispatch(self, tx, instance, state):
        agents = self.runtime.agent_store
        wake = state.active
        if wake.workflow_execution_id is None:
            wake.workflow_execution_id = str(uuid.uuid4())
            tx.save(instance.id, state)
        relations = [
            AgentTraceRelation(workflow_execution_id=wake.workflow_execution_id, wake_id=wake.id)
        ]
        for event_id in wake.event_ids:
            event = tx.event(event_id)
            if event.origin.run_id:
                relations.append(
                    AgentTraceRelation(
                        workflow_execution_id=wake.workflow_execution_id,
                        wake_id=wake.id,
                        source_event_id=event.id,
                        predecessor_run_id=event.origin.run_id,
                    )
                )
            for relation in event.origin.trace_relations:
                relations.append(
                    relation.model_copy(
                        update={
                            "wake_id": wake.id,
                            "source_event_id": event.id,
                            "predecessor_run_id": event.origin.run_id,
                        }
                    )
                )
        events = [tx.event(i) for i in wake.event_ids]
        prompt = (
            "Continue the existing task within its immutable scope. Wake context: "
            + json.dumps(
                {
                    "wake_id": wake.id,
                    "cause": wake.cause,
                    "artifacts": [
                        {"artifact_id": e.artifact_id, "content_hash": e.content_hash}
                        for e in events
                        if e.type == "gkb.project.changed.v1"
                    ],
                    "source_event_count": len(events),
                    "events": [
                        {
                            "type": e.type,
                            "record_id": e.record_id,
                            "artifact_id": e.artifact_id,
                            "content_hash": e.content_hash,
                        }
                        for e in events
                    ],
                }
            )
        )
        execution = getattr(self.runtime, "agent_execution", None)
        if execution and execution.durable(instance):
            task = execution.wake(tx, instance, wake, prompt, trace_relations=relations)
            wake.execution_id = task.id
        else:
            if not instance.conversation_id:
                conversation = agents.prepare_instance_conversation(instance.id)
            else:
                conversation = agents.get_conversation(instance.conversation_id)
            run = agents.create_run(
                conversation.id,
                (instance.initial_prompt + "\n\n" + prompt)
                if not agents.instance_runs(instance.id, limit=1)[1]
                else prompt,
                idempotency_key="event-wake:" + wake.id,
                trace_relations=relations,
            )
            wake.execution_id = run.id
        tx.save(instance.id, state)

    def reconcile(self, instance):
        if not self._healthy(instance):
            return
        with self.store.transaction() as tx:
            quiescent, failed = self._quiescent(instance, tx)
            state = tx.state(instance.id)
            if state.active:
                if state.active.execution_id is None:
                    self._dispatch(tx, instance, state)
                    return
                if failed or quiescent:
                    active = state.active
                    active.outcome = "failed" if failed else "complete"
                    active.completed_at = now()
                    state.completed_generation = active.generation
                    state.last_outcome = active.outcome
                    state.operator_required = failed
                    tx.history_save(instance.id, active)
                    state.active = None
                else:
                    return
            if (
                failed
                and quiescent
                and state.pending
                and state.pending.cause == "manual"
                and not state.operator_required
            ):
                failed = False  # The owner explicitly acknowledged the preceding failed turn.
            if failed:
                state.operator_required = True
            if (
                quiescent
                and not state.operator_required
                and state.pending
                and state.pending.deadline <= now()
            ):
                state.active, state.pending = state.pending, None
                state.active.outcome = "working"
                state.status, state.sleep_reason, state.sleeping_since = "working", None, None
                # Commit the dispatch intent before the cross-store operation. A
                # crash replays the same execution idempotency key/target epoch.
                tx.save(instance.id, state)
            elif quiescent and not state.operator_required:
                if state.pending:
                    state.status = "queued"
                elif state.policy.enabled or (
                    getattr(self.runtime, "agent_execution", None)
                    and self.runtime.agent_execution.waiting(instance, tx)
                ):
                    if state.status != "sleeping":
                        state.sleeping_since = now()
                    state.status, state.sleep_reason = "sleeping", "no_eligible_work"
                else:
                    state.status, state.sleep_reason, state.sleeping_since = "idle", None, None
            elif state.operator_required:
                state.status, state.sleep_reason = "idle", "operator_action_required"
            tx.save(instance.id, state)
        # Dispatch under a fresh transaction after the intent is durable.
        with self.store.transaction() as tx:
            state = tx.state(instance.id)
            if state.active and state.active.execution_id is None:
                self._dispatch(tx, instance, state)

    def started(self, instance_id):
        with self.store.transaction() as tx:
            state = tx.state(instance_id)
            if state.initialized:
                state.status, state.sleep_reason, state.sleeping_since = "working", None, None
                state.operator_required = False
                tx.save(instance_id, state)

    def report(self, exc, operation):
        import logging

        logging.getLogger(__name__).exception("Event wake processing failed: %s", operation)
        reporter = getattr(self.runtime, "error_reporter", None)
        if reporter:
            reporter.capture(exc, component="agent-events", operation=operation)

    def tick(self):
        if (
            not self.runtime.settings.agent_event_wakes_enabled
            or time.monotonic() < self._next_poll
        ):
            return
        self._next_poll = time.monotonic() + 5
        instances = list(self._instances())
        for instance in instances:
            if not self._healthy(instance):
                continue
            with self.store.transaction() as tx:
                state = tx.state(instance.id)
                if (
                    state.policy.wake_at
                    and state.timer_fired_at != state.policy.wake_at
                    and state.policy.wake_at <= now()
                ):
                    self._admit(tx, instance, state, None, "timer", immediate=True)
                    state.timer_fired_at = state.policy.wake_at
                if state.policy.interval_seconds:
                    if state.next_interval_at is None:
                        state.next_interval_at = now() + timedelta(
                            seconds=state.policy.interval_seconds
                        )
                    if state.next_interval_at <= now():
                        self._admit(tx, instance, state, None, "interval", immediate=True)
                        # Persist the next future deadline and coalesce every missed tick.
                        missed = (
                            int(
                                (now() - state.next_interval_at).total_seconds()
                                // state.policy.interval_seconds
                            )
                            + 1
                        )
                        state.next_interval_at += timedelta(
                            seconds=missed * state.policy.interval_seconds
                        )
                tx.save(instance.id, state)
        self._relay(instances)
        with self.store.transaction() as tx:
            for event in tx.unrouted():
                self._route(tx, event, instances)
        for instance in instances:
            try:
                self.reconcile(instance)
            except AgentConflictError as exc:
                self.report(exc, "dispatch-conflict")
                with self.store.transaction() as tx:
                    state = tx.state(instance.id)
                    if state.active:
                        state.active.outcome, state.active.completed_at = "failed", now()
                        tx.history_save(instance.id, state.active)
                        state.last_outcome, state.active = "failed", None
                        state.operator_required = True
                        state.status, state.sleep_reason = "idle", "operator_action_required"
                        tx.save(instance.id, state)
            except Exception as exc:  # retain cross-store dispatch intent for retry
                self.report(exc, "reconcile")
        if time.monotonic() >= self._next_metrics:
            try:
                self.metrics()
            except Exception as exc:
                self.report(exc, "metrics")
            self._next_metrics = time.monotonic() + 60
        if time.monotonic() >= self._next_prune:
            # The feeds prune themselves by age in the toolkit; only the journal is ours.
            with self.store.transaction() as tx:
                tx.prune()
            self._next_prune = time.monotonic() + 3600

    def _followed(self, instances):
        """Each (feed, key) a subscribed instance follows, with the instances following it."""
        followed = {}
        with self.store.transaction() as tx:
            for instance in instances:
                policy = tx.state(instance.id).policy
                if policy.catalog_changes:
                    for collection in instance.collections or ():
                        followed.setdefault(("catalog", collection), []).append(instance)
                if policy.gkb_project_changes and instance.project_id:
                    followed.setdefault(("gkb", instance.project_id), []).append(instance)
        return dict(sorted(followed.items()))

    def _relay(self, instances):
        followed = self._followed(instances)
        if self.feed is None or not getattr(self.feed, "available", True):
            self._feeds = {"available": False, "detail": NO_FEED_TOKEN}
            if followed and not self._warned:
                logging.getLogger(__name__).warning(
                    "Event wakes are unavailable: %s", NO_FEED_TOKEN
                )
                self._warned = True
            return
        try:
            # A cursor table with no position yet means this consumer never read the feeds
            # (a first start, or the upgrade from claiming the outboxes): the followers
            # catch up once instead of missing what changed meanwhile.
            first_start = self.cursors.empty()
        except Exception as exc:  # noqa: BLE001 - reported; the next tick retries
            self._feeds = {"available": False, "detail": "event feed positions are unavailable"}
            self.report(exc, "feed-relay")
            return
        failed = None
        try:
            if first_start:
                self._start_feeds(followed)
        except Exception as exc:  # noqa: BLE001 - reported; the next tick starts again
            failed = exc
            self.report(exc, "feed-relay")
        else:
            for (feed, key), followers in followed.items():
                try:
                    self._relay_key(feed, key, followers, instances)
                except Exception as exc:  # one feed's failure cannot stall the others
                    failed = exc
                    self.report(exc, "feed-relay")
        self._behind = {k: v for k, v in self._behind.items() if k in followed}
        if failed is None:
            self._feeds = {"available": True, "detail": "event feeds are current"}
        elif isinstance(failed, ServicesClientError) and failed.status_code in {401, 403}:
            self._feeds = {"available": False, "detail": "the event feed refused its credential"}
        else:
            self._feeds = {"available": False, "detail": "an event feed could not be read"}

    def _reader(self, feed):
        return self.feed.catalog if feed == "catalog" else self.feed.gkb

    def _feed_end(self, feed, key):
        try:
            return self._reader(feed)(key, after=0, limit=1).latest
        except EventCursorExpiredError as exc:
            return exc.latest

    def _start_feeds(self, followed):
        """A first start: every follower catches up once, then each feed starts at its end.

        The catch-ups are queued before any position is stored, so a stop in between
        repeats them on the next tick instead of losing them; a key whose position was not
        stored yet then starts at the feed's end like a newly followed one.
        """
        ends = {(feed, key): self._feed_end(feed, key) for feed, key in followed}
        followers = {}
        for group in followed.values():
            for instance in group:
                followers.setdefault(instance.id, instance)
        self._catch_up(followers.values())
        for (feed, key), latest in ends.items():
            self.cursors.save(feed, key, latest)
            self._behind[feed, key] = 0

    def _relay_key(self, feed, key, followers, instances):
        read = self._reader(feed)
        position = self.cursors.get(feed, key)
        if position is None:
            # A newly followed key starts at the feed's end; configuring the
            # subscription already queued the catch-up wake (``configure``).
            self.cursors.save(feed, key, self._feed_end(feed, key))
            self._behind[feed, key] = 0
            return
        for _ in range(FEED_PAGES_PER_TICK):
            try:
                page = read(key, after=position, limit=FEED_PAGE)
            except EventCursorExpiredError as exc:
                # Events after the position were dropped: the followers catch up, as when a
                # subscription starts, and then the position moves to the feed's end. In
                # that order a stop in between repeats the catch-up instead of losing it.
                self._catch_up(followers)
                self.cursors.save(feed, key, exc.latest)
                self._behind[feed, key] = 0
                return
            routed = position
            try:
                # Journal and route each event before its position is stored, so a
                # failure re-reads it and the journal keeps that from waking twice.
                for item in page.items:
                    event = _source_event(item)
                    with self.store.transaction() as tx:
                        tx.insert(event)
                        if not tx.is_routed(event.id):
                            self._route(tx, event, instances)
                    routed = _position(item)
            finally:
                if routed != position:
                    self.cursors.save(feed, key, routed)
            position = routed
            self._behind[feed, key] = max(page.latest - position, 0)
            if len(page.items) < FEED_PAGE:
                return

    def _catch_up(self, followers):
        for instance in followers:
            if not self._healthy(instance):
                continue
            with self.store.transaction() as tx:
                state = tx.state(instance.id)
                self._admit(tx, instance, state, None, "catch_up", immediate=True)

    def availability(self):
        """Whether event wakes can read the toolkit's feeds, and why not."""
        return dict(self._feeds)

    def metrics(self):
        from geonemo.client.operational_records import OperationalEvent

        with self.store.transaction() as tx:
            stats = tx.stats()
        stats["event_feeds"] = {
            **self.availability(),
            "followed": len(self._behind),
            "behind": sum(self._behind.values()),
        }
        telemetry = getattr(self.runtime, "telemetry_store", None)
        if telemetry:
            stamp = now()
            available = stats["event_feeds"]["available"]
            telemetry.append_event(
                OperationalEvent(
                    id="agent-event-queues-" + stamp.strftime("%Y%m%dT%H%M%S%fZ"),
                    timestamp=stamp.isoformat(),
                    event_type="agent.event-queues.v1",
                    severity="info" if available else "warning",
                    service_id="agent-controller",
                    component="agent-events",
                    operation="queue-check",
                    outcome="observed" if available else "unavailable",
                    message="Durable agent event queue metrics",
                    attributes=stats,
                )
            )
