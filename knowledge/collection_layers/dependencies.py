# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable derived-output ancestry with authoritative checks and bounded reconciliation."""

import hashlib

from geonemo.client.layers import DerivedOutputView, content_id

from ..embedding_retrieval.contracts import canonical
from .adapters import read_pins
from .contracts import LayerError


class DerivedOutputs:
    scope = "collection-derived-outputs"

    def __init__(self, layers):
        self.layers, self.registry = layers, layers.registry

    def register(self, principal, registration):
        output = registration.output
        layer = self.layers.descriptor(principal, output.collection_id, output.layer_id)
        self.layers.authorize(principal, layer, "ingest")
        row = read_pins(self.layers, principal, [output])[0]
        read_pins(self.layers, principal, registration.manifest.inputs)
        digests = {a.content_digest for a in row.assets}
        digests.add(hashlib.sha256(canonical(row.properties).encode()).hexdigest())
        if registration.manifest.output_digest not in digests:
            raise LayerError(
                "INVALID_DEPENDENCIES", "output digest is not backed by exact source content"
            )
        identity = content_id("derived-output", registration.model_dump(mode="json"))
        view = DerivedOutputView(id=identity, registration=registration, state="current")
        # Every registration shares this one scope transaction (a process lock in
        # memory, a per-scope advisory xact lock in PostgreSQL), so cycle validation
        # and insertion are serialized: concurrent A->B and B->A cannot both pass.
        with self.registry.transaction(self.scope) as tx:
            self.reject_cycles(registration.output, registration.manifest.inputs, tx)
            previous = tx.get(self.scope, "output", identity)
            if previous is None:
                tx.put(self.scope, "output", identity, view.model_dump(mode="json"))
            index = tx.get(self.scope, "record-output", row.revision_id) or {"ids": []}
            if identity not in index["ids"]:
                if len(index["ids"]) >= 64:
                    raise LayerError(
                        "BUDGET_EXHAUSTED", "source has too many dependency declarations"
                    )
                index["ids"].append(identity)
                tx.put(self.scope, "record-output", row.revision_id, index)
        # The declaration is committed. A target that changed or vanished since
        # admission (a nonretaining source fails its historical read) is a stored
        # state to report, not a failure of the committed registration.
        try:
            return self.get(principal, identity)
        except LayerError as exc:
            if exc.code not in {"NOT_FOUND", "STALE_SOURCE"}:
                raise
            return self._target_unavailable(identity)

    def get(self, principal, output_id):
        view = self.declaration(output_id)
        target = view.registration.output
        # Read the target even when inputs became stale; authorization must never
        # be inferred from previously stored dependency state.
        read_pins(self.layers, principal, [target], historical=True)
        try:
            self.validate_graph(principal, view)
        except LayerError as exc:
            if exc.code not in {"NOT_FOUND", "STALE_SOURCE"}:
                raise
            view = view.model_copy(update={"state": "stale", "reason": exc.code})
        else:
            view = view.model_copy(update={"state": "current", "reason": None})
        with self.registry.transaction(self.scope) as tx:
            tx.put(self.scope, "output", output_id, view.model_dump(mode="json"))
        return view

    def reconcile(self, principal, *, after="", limit=100):
        if not 1 <= limit <= 100:
            raise LayerError("BUDGET_EXHAUSTED", "dependency reconciliation exceeds bounds")
        with self.registry.transaction(self.scope) as tx:
            rows = tx.page(self.scope, "output", after=after, limit=limit)
        results = []
        for key, _ in rows:
            try:
                results.append(self.get(principal, key))
            except LayerError as exc:
                if exc.code in {"NOT_FOUND", "STALE_SOURCE"}:
                    self._target_unavailable(key)
                elif exc.code != "FORBIDDEN":
                    raise
        return results, rows[-1][0] if len(rows) == limit else None

    def _target_unavailable(self, output_id):
        with self.registry.transaction(self.scope) as tx:
            view = self._declaration(tx, output_id).model_copy(
                update={"state": "unavailable", "reason": "TARGET_UNAVAILABLE"}
            )
            tx.put(self.scope, "output", output_id, view.model_dump(mode="json"))
        return view

    def ids_for_record(self, revision_id):
        with self.registry.transaction(self.scope) as tx:
            return self._ids(tx, revision_id)

    def _ids(self, tx, revision_id):
        return (tx.get(self.scope, "record-output", revision_id) or {"ids": []})["ids"]

    def declaration(self, output_id):
        with self.registry.transaction(self.scope) as tx:
            return self._declaration(tx, output_id)

    def _declaration(self, tx, output_id):
        raw = tx.get(self.scope, "output", output_id)
        if raw is None:
            raise LayerError("NOT_FOUND", "dependency declaration is unavailable")
        view = DerivedOutputView.model_validate(raw)
        if content_id("derived-output", view.registration.model_dump(mode="json")) != output_id:
            raise LayerError(
                "INVALID_DEPENDENCIES", "dependency declaration integrity check failed"
            )
        return view

    def reject_cycles(self, output, inputs, tx):
        """Run inside the registration transaction so the graph cannot change underneath."""
        pending = [(pin, 0) for pin in inputs]
        seen = set()
        while pending:
            pin, depth = pending.pop()
            if pin.record_revision == output.record_revision:
                raise LayerError("INVALID_DEPENDENCIES", "source ancestry cannot contain cycles")
            if pin.record_revision in seen:
                continue
            seen.add(pin.record_revision)
            if len(seen) > 256 or depth > 8:
                raise LayerError("BUDGET_EXHAUSTED", "source ancestry exceeds traversal bounds")
            for key in self._ids(tx, pin.record_revision):
                pending.extend(
                    (child, depth + 1)
                    for child in self._declaration(tx, key).registration.manifest.inputs
                )

    def validate_graph(self, principal, view):
        pending = [(view, 0)]
        seen = set()
        while pending:
            current, depth = pending.pop()
            if current.id in seen:
                continue
            seen.add(current.id)
            if len(seen) > 256 or depth > 8:
                raise LayerError("BUDGET_EXHAUSTED", "source ancestry exceeds traversal bounds")
            read_pins(
                self.layers,
                principal,
                [current.registration.output, *current.registration.manifest.inputs],
            )
            for pin in current.registration.manifest.inputs:
                for key in self.ids_for_record(pin.record_revision):
                    pending.append((self.declaration(key), depth + 1))

    def eligible(self, principal, row):
        for key in self.ids_for_record(row.revision_id):
            if self.get(principal, key).state != "current":
                return False
        return True
