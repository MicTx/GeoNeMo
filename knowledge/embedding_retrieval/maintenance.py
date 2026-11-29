# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded outbox draining; source adapters own change cursors and reconciliation scans."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from .contracts import RetrievalError, SourceRevision, identity


@dataclass(frozen=True)
class MaintenancePolicy:
    grants: tuple[tuple[str, str], ...]
    owner_id: str
    version: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "grants", tuple(tuple(value) for value in self.grants))
        if (
            not 1 <= len(self.grants) <= 8
            or any(
                len(value) != 2 or not all(isinstance(v, str) and v for v in value)
                for value in self.grants
            )
            or len(set(self.space_ids)) != len(self.space_ids)
            or not self.owner_id
        ):
            raise ValueError(
                "maintenance requires bounded unique space grants and an execution owner"
            )

    @property
    def space_ids(self):
        return tuple(value[0] for value in self.grants)


class Maintenance:
    def __init__(self, lifecycle, spaces, *, admit, sources=None, recipes=None, index=None):
        self.lifecycle, self.spaces, self.admit = lifecycle, spaces, admit
        self.sources, self.recipes = sources or {}, recipes or {}
        self.index = index

    def run_once(self, corpus_id, policy: MaintenancePolicy, *, limit=32, tolerant=False):
        """Consume a bounded page with deterministic job keys and replayable intents.

        Source ingestion/reconciliation is independent of model admission. A
        disabled execution grant leaves intents pending; it never undoes a
        canonical publication or silently selects another user's credentials.
        """
        if not 1 <= limit <= 256:
            raise ValueError("invalid maintenance batch limit")
        corpus = self.lifecycle.corpus(corpus_id)
        if not corpus["maintained"] or not corpus["automatic"]:
            return 0
        if any(space_id not in self.spaces for space_id in policy.space_ids):
            raise RetrievalError("DISABLED_CAPABILITY", "maintenance space is not enabled")
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            cursor = tx.get(corpus_id, "maintenance", "cursor") or {"after": ""}
            rows = tx.pending_outbox(corpus_id, after=cursor["after"], limit=limit)
        completed = 0
        for event_id, event in rows:
            try:
                done = self._dispatch(corpus_id, policy, event_id, event)
            except RetrievalError as error:
                if not tolerant:
                    raise
                with self.lifecycle.registry.transaction(corpus_id) as tx:
                    scan = tx.get(corpus_id, "maintenance", "scan") or {}
                    scan["error"] = error.code
                    tx.put(corpus_id, "maintenance", "scan", scan)
                done = False
            with self.lifecycle.registry.transaction(corpus_id) as tx:
                if done:
                    current = tx.get(corpus_id, "outbox", event_id)
                    if current and current["state"] == "pending":
                        current["state"] = "completed"
                        tx.put(corpus_id, "outbox", event_id, current)
                        completed += 1
                tx.put(corpus_id, "maintenance", "cursor", {"after": event_id})
        if len(rows) < limit:
            # Hash-addressed intents can arrive before the current cursor.
            # Wrapping ensures they are eventually observed without an unbounded
            # list operation or destructive queue deletion.
            with self.lifecycle.registry.transaction(corpus_id) as tx:
                tx.put(corpus_id, "maintenance", "cursor", {"after": ""})
        return completed

    def _dispatch(self, corpus_id, policy, event_id, event):
        if event["state"] != "pending":
            return False
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            member = tx.get(corpus_id, "source", event["source_key"])
        retire = getattr(self.index, "retire", None)
        if retire is not None:
            current = member["revision_id"] if member and member["eligible"] else None
            for space in self.spaces.values():
                retire(corpus_id, space, event["source_key"], keep_revision=current)
        if not member or not member["eligible"]:
            return True
        source = SourceRevision(**member["source"])
        if policy.version is not None:
            from .policies import selection

            with self.lifecycle.registry.transaction(corpus_id) as tx:
                current_policy = tx.get(corpus_id, "maintenance", "policy")
            if not current_policy or not selection(current_policy["selection"]).matches(source):
                return True
            adapter = self.sources.get(source.authority)
            if adapter is None or source.id not in adapter.eligible([source], historical=False):
                raise RetrievalError("STALE_SOURCE", "automatic source is no longer eligible")
        for space_id, grant_id in policy.grants:
            space = self.spaces[space_id]
            recipe = self.recipes.get(space.preparation_id)
            if recipe is not None and source.media_type not in recipe.media_types:
                # Incompatible branches remain visibly incomplete without
                # blocking compatible sources or invoking a different model.
                continue
            with self.lifecycle.registry.transaction(corpus_id) as tx:
                coverage = tx.get(
                    corpus_id, "coverage", identity("coverage", [source.key, space_id])
                )
                serving = (tx.get(corpus_id, "serving_source", source.key) or {}).get(space_id)
            if (
                coverage
                and SourceRevision(**coverage["source"]).id == source.id
                and coverage["expected"] is not None
                and coverage["expected"] == coverage["searchable"]
                and (
                    policy.version is None
                    or (serving and serving.get("counted") and serving["source_id"] == source.id)
                )
            ):
                continue
            with self.admit(policy, space_id):
                self.lifecycle.submit(
                    corpus_id,
                    source=source,
                    recipe_id=space.preparation_id,
                    space_id=space_id,
                    grant_id=grant_id,
                    owner_id=policy.owner_id,
                    idempotency_key=identity(
                        "maintenance_request",
                        [
                            source.id,
                            space_id,
                            grant_id,
                            policy.version,
                            member.get("membership_revision", 0),
                        ],
                    ),
                    maintenance=True,
                    maintenance_version=policy.version,
                )
        return True

    def run_corpus(self, corpus_id, *, limit=32):
        """One scan/sweep page plus bounded replay, with durable policy discovery."""
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            policy = tx.get(corpus_id, "maintenance", "policy")
        if not policy or policy["paused"]:
            return 0
        try:
            self.scan_once(corpus_id, policy, limit=limit)
        except RetrievalError as error:
            with self.lifecycle.registry.transaction(corpus_id) as tx:
                scan = tx.get(corpus_id, "maintenance", "scan") or {}
                scan["error"] = error.code
                tx.put(corpus_id, "maintenance", "scan", scan)
                corpus = tx.get(corpus_id, "corpus", corpus_id)
                corpus["source_watermark"] = None
                tx.put(corpus_id, "corpus", corpus_id, corpus)
        admitted = MaintenancePolicy(
            tuple((row["space_id"], row["grant_id"]) for row in policy["bindings"]),
            policy["owner_id"],
            policy["version"],
        )
        return self.run_once(corpus_id, admitted, limit=limit, tolerant=True)

    def scan_once(self, corpus_id, policy, *, limit=32):
        from .policies import selection

        if not 1 <= limit <= 256:
            raise ValueError("source scan exceeds page budget")
        selected = selection(policy["selection"])
        adapter = self.sources.get(selected.authority)
        if adapter is None:
            raise RetrievalError("DISABLED_CAPABILITY", "source selection is unavailable")
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            before = tx.get(corpus_id, "maintenance", "scan") or {}
        now = self.lifecycle.clock()
        if before.get("phase", "idle") == "idle" and before.get("next_scan_at", 0) > now:
            return
        watermark = adapter.watermark(selected.scope)
        state = dict(before)
        if state.get("phase", "idle") == "idle":
            state.update(
                id=uuid4().hex,
                version=policy["version"],
                phase="scan",
                after="",
                sweep_after="",
                watermark=watermark,
                unavailable=0,
                error=None,
            )
        if state["watermark"] != watermark:
            state.update(phase="idle", next_scan_at=now, error="SOURCE_CHANGED")
            self._scan_commit(corpus_id, policy, before, state)
            return
        if state["phase"] == "scan":
            page = adapter.scan(selected, after=state["after"], limit=limit)
            if len(page["sources"]) > limit:
                raise ValueError("source adapter exceeded page budget")
            end = adapter.watermark(selected.scope)
            if end != watermark:
                state.update(phase="idle", next_scan_at=now, error="SOURCE_CHANGED")
                self._scan_commit(corpus_id, policy, before, state)
                return
            state["unavailable"] += page["unavailable"]
            state["after"] = page["next_after"] or ""
            if page["next_after"] is None:
                state["phase"] = "sweep" if not state["unavailable"] else "idle"
                if state["unavailable"]:
                    state.update(
                        error="SOURCE_UNAVAILABLE", next_scan_at=now + policy["interval_seconds"]
                    )
            self._scan_commit(corpus_id, policy, before, state, sources=page["sources"])
        else:
            # Authority I/O is outside the corpus transaction. Serialize the
            # stale sweep and its cursor with ordinary membership publication.
            with self.lifecycle.registry.transaction(corpus_id) as tx:
                if not self._unchanged(tx, corpus_id, policy, before):
                    return
                rows = tx.page(corpus_id, "source", after=state["sweep_after"], limit=limit)
                revision = tx.get(corpus_id, "corpus", corpus_id)["revision"]
            if adapter.watermark(selected.scope) != watermark:
                state.update(phase="idle", next_scan_at=now, error="SOURCE_CHANGED")
                self._scan_commit(corpus_id, policy, before, state)
                return
            with self.lifecycle.registry.transaction(corpus_id) as tx:
                if (
                    not self._unchanged(tx, corpus_id, policy, before)
                    or tx.get(corpus_id, "corpus", corpus_id)["revision"] != revision
                ):
                    return
                revoked = [
                    key
                    for key, member in rows
                    if member["eligible"]
                    and tx.get(corpus_id, "maintenance_seen", key) != {"scan": state["id"]}
                ]
                final = len(rows) < limit
                self.lifecycle._reconcile(
                    tx, corpus_id, [], revoked=revoked, watermark=watermark if final else None
                )
                state["sweep_after"] = rows[-1][0] if rows else ""
                if final:
                    state.update(
                        phase="idle",
                        completed_watermark=watermark,
                        completed_at=now,
                        next_scan_at=now + policy["interval_seconds"],
                        error=None,
                    )
                tx.put(corpus_id, "maintenance", "scan", state)

    @staticmethod
    def _unchanged(tx, corpus_id, policy, before):
        return (
            tx.get(corpus_id, "maintenance", "policy") == policy
            and (tx.get(corpus_id, "maintenance", "scan") or {}) == before
        )

    def _scan_commit(self, corpus_id, policy, before, state, *, sources=()):
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            if not self._unchanged(tx, corpus_id, policy, before):
                return
            corpus = self.lifecycle._reconcile(tx, corpus_id, sources)
            corpus["source_watermark"] = None
            tx.put(corpus_id, "corpus", corpus_id, corpus)
            for source in sources:
                tx.put(corpus_id, "maintenance_seen", source.key, {"scan": state["id"]})
                key = identity("maintenance_intent", [policy["version"], source.id])
                if tx.get(corpus_id, "outbox", key) is None:
                    tx.put(
                        corpus_id,
                        "outbox",
                        key,
                        {
                            "source_key": source.key,
                            "state": "pending",
                            "automatic": True,
                        },
                    )
            tx.put(corpus_id, "maintenance", "scan", state)
