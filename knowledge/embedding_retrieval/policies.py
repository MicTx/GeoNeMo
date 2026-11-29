# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owner-scoped public configuration backed by private durable execution grants."""

from __future__ import annotations

from .contracts import RetrievalError, SourceRevision
from .retrieval import Filter
from .selection import SourceSelection


def selection(value):
    return SourceSelection(
        value["authority"], value["scope"], tuple(Filter(**row) for row in value.get("filters", []))
    )


def policy_check(tx, corpus_id, job):
    """Fence automatic jobs at claim and every durable execution boundary."""
    request = job["request"]
    version = request.get("maintenance_version")
    if version is None:
        return
    policy = tx.get(corpus_id, "maintenance", "policy")
    if (
        not policy
        or policy["version"] != version
        or policy["owner_id"] != request["owner_id"]
        or not any(
            row["space_id"] == request["space_id"] and row["grant_id"] == request["grant_id"]
            for row in policy["bindings"]
        )
        or not selection(policy["selection"]).matches(SourceRevision(**request["source"]))
    ):
        raise RetrievalError(
            "POLICY_CHANGED", "maintenance configuration requires renewed admission"
        )
    if policy["paused"]:
        raise RetrievalError("POLICY_PAUSED", "maintenance is paused")
    source = SourceRevision(**request["source"])
    member = tx.get(corpus_id, "source", source.key)
    if (
        not member
        or not member["eligible"]
        or member["revision_id"] != source.id
        or member.get("membership_revision", 0) != request.get("membership_revision", 0)
    ):
        raise RetrievalError("STALE_SOURCE", "maintenance source membership changed")


class MaintenancePolicies:
    def __init__(self, service):
        self.service = service
        self.lifecycle = service.lifecycle

    def _owner(self, principal, corpus_id, tx):
        self.service.authorize(principal, corpus_id, "execute")
        if principal.deployment_id:
            raise RetrievalError("DISABLED_CAPABILITY", "workloads require fixed corpus membership")
        corpus = tx.get(corpus_id, "corpus", corpus_id)
        if corpus is None:
            raise RetrievalError("NOT_FOUND", "corpus does not exist")
        if not corpus["maintained"]:
            raise RetrievalError("FIXED_CORPUS", "maintenance requires a maintained corpus")
        policy = tx.get(corpus_id, "maintenance", "policy")
        if policy and policy["owner_id"] != self.service.actor(principal):
            raise RetrievalError("NOT_FOUND", "maintenance configuration does not exist")
        return corpus, policy

    @staticmethod
    def public(policy, scan):
        scan = scan or {}
        return {
            **{
                key: policy[key]
                for key in ("owner_id", "version", "selection", "interval_seconds", "paused")
            },
            "bindings": [
                {key: row[key] for key in ("space_id", "execution_setup_id")}
                for row in policy["bindings"]
            ],
            "phase": scan.get("phase", "idle"),
            "unavailable": scan.get("unavailable", 0),
            "completed_watermark": scan.get("completed_watermark"),
            "completed_at": scan.get("completed_at"),
            "error": scan.get("error"),
        }

    def get(self, principal, corpus_id):
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            _, policy = self._owner(principal, corpus_id, tx)
            if policy is None:
                raise RetrievalError("NOT_FOUND", "maintenance configuration does not exist")
            return self.public(policy, tx.get(corpus_id, "maintenance", "scan"))

    def configure(self, principal, corpus_id, body):
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            _, previous = self._owner(principal, corpus_id, tx)
            if tx.get(corpus_id, "inventory", "bounded"):
                raise RetrievalError("FIXED_CORPUS", "layer inventory uses explicit reconciliation")
        selected = selection(body.selection.model_dump())
        adapter = self.service.reader.sources.get(selected.authority)
        if adapter is None or selected.scope not in getattr(adapter, "scopes", ()):
            raise RetrievalError("DISABLED_CAPABILITY", "source selection is not enabled")
        bindings = []
        for value in body.bindings:
            space = self.service.spaces.get(value.space_id)
            if (
                space is None
                or "document" not in space.roles
                or value.space_id not in self.service.encoding_spaces
            ):
                raise RetrievalError(
                    "INCOMPATIBLE_SPACE", "maintenance space cannot encode sources"
                )
            grant = self.service.execution_grant(principal, value.execution_setup_id, space)
            bindings.append(value.model_dump() | {"grant_id": grant})
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            corpus, current = self._owner(principal, corpus_id, tx)
            if tx.get(corpus_id, "inventory", "bounded"):
                raise RetrievalError("FIXED_CORPUS", "layer inventory uses explicit reconciliation")
            if current != previous:
                raise RetrievalError("CONFLICT", "maintenance configuration changed")
            policy = {
                "owner_id": self.service.actor(principal),
                "version": (current["version"] if current else 0) + 1,
                "selection": body.selection.model_dump(),
                "bindings": bindings,
                "interval_seconds": body.interval_seconds,
                "paused": current["paused"] if current else False,
            }
            tx.put(corpus_id, "maintenance", "policy", policy)
            from .serving import policy_changed

            policy_changed(tx, corpus_id, [row["space_id"] for row in bindings])
            # A new selection must complete a new scan before claiming currentness.
            tx.put(corpus_id, "maintenance", "scan", {"phase": "idle", "next_scan_at": 0})
            corpus["automatic"] = True
            corpus["source_watermark"] = None
            tx.put(corpus_id, "corpus", corpus_id, corpus)
            return self.public(policy, {})

    def action(self, principal, corpus_id, body):
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            _, policy = self._owner(principal, corpus_id, tx)
            if policy is None:
                raise RetrievalError("NOT_FOUND", "maintenance configuration does not exist")
            if body.action == "pause" and not policy["paused"]:
                # Invalidate active calls permanently, including a pause/resume
                # that occurs entirely while an encoder is blocked externally.
                policy["version"] += 1
                tx.put(corpus_id, "maintenance", "scan", {"phase": "idle", "next_scan_at": 0})
            policy["paused"] = body.action == "pause"
            tx.put(corpus_id, "maintenance", "policy", policy)
            return self.public(policy, tx.get(corpus_id, "maintenance", "scan"))
