# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable source revisions over the Services transactional registry port.

Imported collection data has its own source authority. External catalog/GKB
adapters keep their original canonical stores. Neither API startup nor this
class performs schema DDL; the administration command owns migrations.
"""

from __future__ import annotations

from geonemo.client.layers import (
    CollectionCreate,
    CollectionView,
    LayerChange,
    LayerChanges,
    LayerRecord,
    LayerRecordBatch,
    LayerWriteReceipt,
)

from . import adapters
from .contracts import LayerError

READ_OPERATIONS = frozenset(
    {
        "read",
        "enumerate",
        "exact_read",
        "attribute_query",
        "spatial_query",
        "temporal_query",
        "asset_read",
        "raster_window",
        "lexical_query",
    }
)


def _view(raw):
    # Rows written before collections became public carried a sharing flag.
    return CollectionView.model_validate({k: v for k, v in raw.items() if k != "shared_read"})


class LayerStorage:
    collection_scope = "collection-layers:collections"

    def __init__(self, registry, *, reserved=None):
        self.registry = registry
        # Names of existing catalog collections. These are shared installation
        # names, so only an operator may claim their layer ownership.
        self.reserved = reserved or (lambda collection_id: False)

    @staticmethod
    def scope(collection_id):
        return "collection-layers:" + collection_id

    def create_collection(self, principal, body: CollectionCreate):
        principal.require("tools:execute")
        if principal.deployment_id:
            raise LayerError("FORBIDDEN", "workloads cannot create collections")
        value = CollectionView(**body.model_dump(), owner_id=principal.user_id)
        with self.registry.transaction(self.collection_scope) as tx:
            previous = tx.get(self.collection_scope, "collection", body.id)
            if previous:
                if _view(previous) != value:
                    raise LayerError("CONFLICT", "collection identity is already registered")
                return value
        # Checked outside the registry lock: the catalog is a separate store.
        if self.reserved(body.id):
            principal.require("collections:manage")
        with self.registry.transaction(self.collection_scope) as tx:
            previous = tx.get(self.collection_scope, "collection", body.id)
            if previous and _view(previous) != value:
                raise LayerError("CONFLICT", "collection identity is already registered")
            tx.put(self.collection_scope, "collection", body.id, value.model_dump(mode="json"))
        return value

    def collection(self, collection_id):
        with self.registry.transaction(self.collection_scope) as tx:
            raw = tx.get(self.collection_scope, "collection", collection_id)
        return _view(raw) if raw else None

    def collections(self, principal, *, after="", limit=100):
        principal.require("services:read")
        if not 1 <= limit <= 100:
            raise LayerError("BUDGET_EXHAUSTED", "collection page exceeds bounds")
        with self.registry.transaction(self.collection_scope) as tx:
            rows = tx.page(self.collection_scope, "collection", after=after, limit=limit)
        result = []
        for _, raw in rows:
            item = _view(raw)
            if principal.deployment_id and item.id not in (principal.grant or {}).get(
                "collections", []
            ):
                continue
            result.append(item)
        # Collections are readable by every user. A workload caller must retain
        # this continuation even when a page is empty: collections outside its
        # grant are filtered without scanning the installation.
        return result, rows[-1][0] if len(rows) == limit else None

    def authorize(self, principal, layer, operation):
        reading = operation in READ_OPERATIONS
        principal.require("services:read" if reading else "tools:execute")
        if principal.deployment_id:
            if layer.collection_id not in (principal.grant or {}).get("collections", []):
                raise LayerError("FORBIDDEN", "outside workload collection scope")
            if not reading:
                raise LayerError("FORBIDDEN", "workloads cannot administer collection sources")
        collection = self.collection(layer.collection_id)
        if collection is None:
            raise LayerError("NOT_FOUND", "collection does not exist")
        if layer.policy_ref != "collection":
            raise LayerError("FORBIDDEN", "source policy is not configured")
        # Collections are not private: every user may read. Only the owner
        # changes a collection's layers, records, assets and bindings.
        if not reading and collection.owner_id != principal.user_id:
            raise LayerError("FORBIDDEN", "only the collection owner may change its layers")

    def write(self, principal, layer, body: LayerRecordBatch):
        from .contracts import validate_record

        self.authorize(principal, layer, "ingest")
        if layer.authority != "collection-import":
            raise LayerError("FORBIDDEN", "external source authority cannot be overwritten")
        for record in body.items:
            validate_record(layer, record)
            # Every admitted member must fit one enumeration page on its own.
            if len(record.model_dump_json().encode()) > adapters.PAGE_RECORD_BYTES:
                raise LayerError("BUDGET_EXHAUSTED", "record exceeds the source page byte budget")
        scope = self.scope(layer.collection_id)
        with self.registry.transaction(scope) as tx:
            head = tx.get(scope, "layer", layer.id)
            if not head or head["descriptor"] != layer.model_dump(mode="json"):
                raise LayerError("STALE_SOURCE", "layer schema changed during admission")
            state = tx.get(scope, "source-watermark", layer.id) or {"sequence": 0}
            if body.expected_watermark is not None and body.expected_watermark != state["sequence"]:
                raise LayerError("CONFLICT", "source watermark changed")
            revisions = {}
            for record in body.items:
                raw = record.model_dump(mode="json")
                previous = tx.get(scope, "member:" + layer.id, record.id)
                revisions[record.id] = record.revision_id
                if previous and not previous["revoked"] and previous["record"] == raw:
                    continue
                tx.put(scope, "record-revision", record.revision_id, raw)
                tx.put(scope, "member:" + layer.id, record.id, {"record": raw, "revoked": False})
                state["sequence"] += 1
                tx.put(
                    scope,
                    "change:" + layer.id,
                    f"{state['sequence']:020d}",
                    {
                        "sequence": state["sequence"],
                        "record_id": record.id,
                        "revision_id": record.revision_id,
                        "revoked": False,
                    },
                )
            tx.put(scope, "source-watermark", layer.id, state)
        return LayerWriteReceipt(
            collection_id=layer.collection_id,
            layer_id=layer.id,
            watermark=state["sequence"],
            revisions=revisions,
        )

    def revoke(self, collection_id, layer_id, record_id):
        """Source-authority/admin hook only; never exposed as a deletion HTTP API."""
        scope = self.scope(collection_id)
        with self.registry.transaction(scope) as tx:
            head = tx.get(scope, "member:" + layer_id, record_id)
            if head is None:
                raise LayerError("NOT_FOUND", "source record does not exist")
            if head["revoked"]:
                return
            head["revoked"] = True
            tx.put(scope, "member:" + layer_id, record_id, head)
            state = tx.get(scope, "source-watermark", layer_id) or {"sequence": 0}
            state["sequence"] += 1
            tx.put(scope, "source-watermark", layer_id, state)
            tx.put(
                scope,
                "change:" + layer_id,
                f"{state['sequence']:020d}",
                {
                    "sequence": state["sequence"],
                    "record_id": record_id,
                    "revision_id": LayerRecord.model_validate(head["record"]).revision_id,
                    "revoked": True,
                },
            )

    def watermark(self, collection_id, layer_id):
        scope = self.scope(collection_id)
        with self.registry.transaction(scope) as tx:
            value = tx.get(scope, "source-watermark", layer_id)
        return value["sequence"] if value else 0

    def changes(self, principal, layer, *, after=0, limit=100):
        self.authorize(principal, layer, "read")
        if not 0 <= after or not 1 <= limit <= 100:
            raise LayerError("BUDGET_EXHAUSTED", "change page exceeds bounds")
        scope = self.scope(layer.collection_id)
        with self.registry.transaction(scope) as tx:
            rows = tx.page(scope, "change:" + layer.id, after=f"{after:020d}", limit=limit + 1)
            current = tx.get(scope, "source-watermark", layer.id) or {"sequence": 0}
        items = [LayerChange.model_validate(raw) for _, raw in rows[:limit]]
        return LayerChanges(
            items=items,
            watermark=current["sequence"],
            next_cursor=items[-1].sequence if len(rows) > limit else None,
        )


class RegistryLayerAdapter:
    authority = "collection-import"
    capabilities = frozenset(
        {
            "enumerate",
            "exact_read",
            "attribute_query",
            "spatial_query",
            "temporal_query",
            "lexical_query",
        }
    )

    capabilities = capabilities | {"asset_read", "raster_window"}

    def __init__(self, storage):
        self.storage = storage

    def watermark(self, layer, principal):
        self.storage.authorize(principal, layer, "read")
        return self.storage.watermark(layer.collection_id, layer.id)

    def page(self, layer, principal, *, after, limit):
        self.storage.authorize(principal, layer, "enumerate")
        scope = self.storage.scope(layer.collection_id)
        selected, scanned = [], 0
        while len(selected) < limit:
            with self.storage.registry.transaction(scope) as tx:
                rows = tx.page(scope, "member:" + layer.id, after=after, limit=min(256, limit))
            if not rows:
                break
            for key, raw in rows:
                scanned += 1
                if scanned > 1000:
                    raise LayerError(
                        "BUDGET_EXHAUSTED", "source reconciliation scan exceeds bounds"
                    )
                after = key
                if not raw["revoked"]:
                    selected.append(LayerRecord.model_validate(raw["record"]))
                if len(selected) == limit:
                    break
            if len(rows) < min(256, limit):
                break
        return selected

    def read(self, layer, principal, record_id, revision_id=None):
        self.storage.authorize(principal, layer, "exact_read")
        scope = self.storage.scope(layer.collection_id)
        with self.storage.registry.transaction(scope) as tx:
            head = tx.get(scope, "member:" + layer.id, record_id)
            if not head or head["revoked"]:
                raise LayerError("NOT_FOUND", "source record is unavailable")
            raw = tx.get(scope, "record-revision", revision_id) if revision_id else head["record"]
        if raw is None or (raw["collection_id"], raw["layer_id"], raw["id"]) != (
            layer.collection_id,
            layer.id,
            record_id,
        ):
            raise LayerError("NOT_FOUND", "source revision is unavailable")
        return LayerRecord.model_validate(raw)

    retains_revisions = True

    def read_many(self, layer, principal, requests):
        self.storage.authorize(principal, layer, "exact_read")
        scope = self.storage.scope(layer.collection_id)
        with self.storage.registry.transaction(scope) as tx:

            def fetch(kind, keys):
                if hasattr(tx, "get_many"):
                    return tx.get_many(scope, kind, keys)
                return {key: tx.get(scope, kind, key) for key in keys}

            heads = fetch("member:" + layer.id, list({key for key, _ in requests}))
            revisions = fetch("record-revision", list({rev for _, rev in requests if rev}))
        result = []
        for key, revision in requests:
            head = heads.get(key)
            if not head or head["revoked"]:
                raise LayerError("NOT_FOUND", "source record is unavailable")
            raw = revisions.get(revision) if revision else head["record"]
            if raw is None or (raw["collection_id"], raw["layer_id"], raw["id"]) != (
                layer.collection_id,
                layer.id,
                key,
            ):
                raise LayerError("NOT_FOUND", "source revision is unavailable")
            result.append(LayerRecord.model_validate(raw))
        return result
