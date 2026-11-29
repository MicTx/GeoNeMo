# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact current serving roots and transactional incremental coverage.

Snapshots are certificates of one current root. Any publication, membership,
configuration or authority-watermark change makes the certificate unavailable.
There is deliberately no historical serving contract.
"""

from __future__ import annotations

from dataclasses import asdict
from time import time

from .contracts import RetrievalError, SourceRevision, identity


def selection_key(source_key, space_id):
    return identity("selection", [source_key, space_id])


def root(tx, corpus_id):
    value = tx.get(corpus_id, "serving", "root")
    if value is None:
        value = {
            "version": 0,
            "manifest_id": None,
            "state": "ready",
            "barriers": 0,
            "spaces": {},
            "configuration": 0,
        }
    return value


def _change(tx, corpus_id, value, reason):
    value["version"] += 1
    value["updated_at"] = time()
    value["manifest_id"] = identity("serving", [corpus_id, value["version"], reason])
    tx.put(corpus_id, "serving", "root", value)


def policy_changed(tx, corpus_id, spaces):
    spaces = tuple(sorted(set(spaces)))
    if len(spaces) > 8:
        raise ValueError("serving policy permits at most eight spaces")
    value = root(tx, corpus_id)
    if value.get("required_spaces", []) == list(spaces):
        return
    value["required_spaces"] = list(spaces)
    value["configuration"] += 1
    for space_id in spaces:
        value["spaces"].setdefault(space_id, {"complete_sources": 0, "vectors": 0})
    _change(tx, corpus_id, value, ["policy", spaces])


def membership_changed(tx, corpus_id, old, new):
    """Called in the membership transaction, once for each genuine source change."""
    source = SourceRevision(**(new or old)["source"])
    value = root(tx, corpus_id)
    serving = tx.get(corpus_id, "serving_source", source.key) or {}
    for space_id, entry in serving.items():
        tx.delete(corpus_id, "coverage", identity("coverage", [source.key, space_id]))
        if entry.get("counted"):
            counters = value["spaces"][space_id]
            counters["complete_sources"] -= 1
            counters["vectors"] -= entry["vectors"]
            entry["counted"] = False
    tx.put(corpus_id, "serving_source", source.key, serving)
    _change(tx, corpus_id, value, ["membership", source.key, new])


def generation_published(tx, corpus_id, generation, artifacts, expected):
    """Called only after backend readiness, in Lifecycle.publish's transaction."""
    if not artifacts:
        raise ValueError("serving publication requires artifact receipts")
    source = artifacts[0].representation.source
    selected = tx.get(
        corpus_id, "serving_selection", selection_key(source.key, generation.space_id)
    )
    if selected is not None and selected["generation_id"] != generation.id:
        raise RetrievalError("SUPERSEDED_GENERATION", "a newer source projection was selected")
    value = root(tx, corpus_id)
    serving = tx.get(corpus_id, "serving_source", source.key) or {}
    previous = serving.get(generation.space_id)
    if previous and previous["generation_id"] == generation.id and previous.get("counted"):
        return
    counters = value["spaces"].setdefault(
        generation.space_id, {"complete_sources": 0, "vectors": 0}
    )
    if previous and previous.get("counted"):
        counters["complete_sources"] -= 1
        counters["vectors"] -= previous["vectors"]
    counters["complete_sources"] += 1
    counters["vectors"] += expected
    serving[generation.space_id] = {
        "generation_id": generation.id,
        "source_id": source.id,
        "vectors": expected,
        "counted": True,
        "artifacts": [asdict(ref) for ref in artifacts],
    }
    tx.put(corpus_id, "serving_source", source.key, serving)
    pending = tx.get(corpus_id, "serving_pending", generation.id)
    if pending:
        barrier = tx.get(corpus_id, "serving_barrier", pending["batch_id"])
        barrier["pending"] = [g for g in barrier["pending"] if g != generation.id]
        tx.delete(corpus_id, "serving_pending", generation.id)
        if not barrier["pending"]:
            value["barriers"] -= 1
            tx.delete(corpus_id, "serving_barrier", pending["batch_id"])
        else:
            tx.put(corpus_id, "serving_barrier", pending["batch_id"], barrier)
    value["state"] = "updating" if value["barriers"] else "ready"
    _change(tx, corpus_id, value, ["publication", generation.id])


def begin_barrier(tx, corpus_id, batch_id, generation_ids):
    """Persist before ANY upsert. Retrying a frozen batch never adds a barrier."""
    if tx.get(corpus_id, "serving_barrier", batch_id):
        return
    value = root(tx, corpus_id)
    value["barriers"] += 1
    value["state"] = "updating"
    tx.put(corpus_id, "serving_barrier", batch_id, {"pending": list(generation_ids)})
    for generation_id in generation_ids:
        tx.put(corpus_id, "serving_pending", generation_id, {"batch_id": batch_id})
    _change(tx, corpus_id, value, ["barrier", batch_id])


def finish_barrier(tx, corpus_id, batch_id, generation_ids):
    """Resolve only GPU-completed publications or GPU-completed cleanup intents."""
    barrier = tx.get(corpus_id, "serving_barrier", batch_id)
    if barrier is None:
        return
    value = root(tx, corpus_id)
    resolved = set(generation_ids)
    barrier["pending"] = [key for key in barrier["pending"] if key not in resolved]
    for key in resolved:
        tx.delete(corpus_id, "serving_pending", key)
    if barrier["pending"]:
        tx.put(corpus_id, "serving_barrier", batch_id, barrier)
    else:
        value["barriers"] -= 1
        tx.delete(corpus_id, "serving_barrier", batch_id)
    value["state"] = "updating" if value["barriers"] else "ready"
    _change(tx, corpus_id, value, ["finished", batch_id, sorted(resolved)])
