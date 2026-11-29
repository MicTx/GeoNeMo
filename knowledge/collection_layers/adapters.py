# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded source operations; adapters are operator-composed, never uploaded code."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from geonemo.client.layers import CollectionLayer, LayerRecord, LayerRecordPage

from . import cursors
from .contracts import LayerError, validate_layer, validate_record

# Aggregate serialized record bytes in one enumeration page. Admission rejects any
# single stored record above this budget so every member remains pageable.
PAGE_RECORD_BYTES = 2 * 1024 * 1024


class LayerAdapter(Protocol):
    capabilities: frozenset[str]

    def page(self, layer, principal, *, after: str, limit: int) -> list[LayerRecord]: ...

    def read(self, layer, principal, record_id: str, revision_id: str | None) -> LayerRecord: ...


class LayerService:
    """Source policy and registry admission stay outside adapter-supplied facts.

    Registry uses #20's transactional get/put/page port. Memory implementations
    are only offline fixtures. Production composition must supply existing
    collection discovery, source authorization and enabled trusted adapters.
    """

    def __init__(self, registry, adapters, *, collection_exists: Callable, authorize: Callable):
        self.registry, self.adapters = registry, dict(adapters)
        self.collection_exists, self.authorize = collection_exists, authorize

    @staticmethod
    def namespace(collection_id):
        return "collection-layers:" + collection_id

    def register(self, principal, layer: CollectionLayer, adapter_id: str | None = None):
        if not self.collection_exists(layer.collection_id):
            raise LayerError("NOT_FOUND", "collection does not exist")
        self.authorize(principal, layer, "register")
        validate_layer(layer)
        adapter = self.adapters.get(adapter_id)
        if adapter is not None and layer.authority != getattr(
            adapter, "authority", layer.authority
        ):
            raise LayerError("INVALID_SOURCE", "layer authority does not match the enabled adapter")
        if layer.capabilities and (
            adapter is None or not set(layer.capabilities) <= adapter.capabilities
        ):
            raise LayerError("DISABLED_CAPABILITY", "adapter does not support declared operations")
        if adapter is not None and hasattr(adapter, "validate_descriptor"):
            adapter.validate_descriptor(layer, principal)
        scope = self.namespace(layer.collection_id)
        value = {"descriptor": layer.model_dump(mode="json"), "adapter_id": adapter_id}
        with self.registry.transaction(scope) as tx:
            previous = tx.get(scope, "layer-version", layer.version_id)
            # A version is bound to one adapter for its lifetime; replay is idempotent.
            if previous is not None and previous.get("adapter_id") != adapter_id:
                raise LayerError("CONFLICT", "layer revision is bound to a different adapter")
            tx.put(scope, "layer-version", layer.version_id, value)
            tx.put(scope, "layer", layer.id, value)
        return layer

    def member_layer(self, layer, row, retained=None):
        """Return the retained descriptor a member was admitted under.

        Records admitted before a later schema revision keep their recorded
        layer version. They stay readable when that version is a retained
        revision of the same layer served by the same adapter, and are validated
        against their own recorded schema rather than silently rewritten.
        """
        version = row.layer_version
        if version == layer.version_id:
            return layer
        if retained is not None and version in retained:
            return retained[version]
        scope = self.namespace(layer.collection_id)
        with self.registry.transaction(scope) as tx:
            raw = tx.get(scope, "layer-version", version)
            head = tx.get(scope, "layer-version", layer.version_id)
        recorded = CollectionLayer.model_validate(raw["descriptor"]) if raw else None
        if (
            recorded is None
            or head is None
            or (recorded.collection_id, recorded.id) != (layer.collection_id, layer.id)
            or raw.get("adapter_id") != head.get("adapter_id")
        ):
            raise LayerError("INVALID_MEMBERSHIP", "record does not identify this layer revision")
        if retained is not None:
            retained[version] = recorded
        return recorded

    def validate_member(self, layer, row, retained=None):
        validate_record(self.member_layer(layer, row, retained), row)

    def descriptor(self, principal, collection_id, layer_id, *, version=None):
        if version is not None:
            self.descriptor(principal, collection_id, layer_id)
        scope = self.namespace(collection_id)
        with self.registry.transaction(scope) as tx:
            raw = tx.get(scope, "layer-version" if version else "layer", version or layer_id)
        if raw is None:
            raise LayerError("NOT_FOUND", "layer does not exist")
        layer = CollectionLayer.model_validate(raw["descriptor"])
        if (layer.collection_id, layer.id) != (collection_id, layer_id):
            raise LayerError("NOT_FOUND", "layer revision does not belong to this layer")
        self.authorize(principal, layer, "read")
        return layer

    def layers(self, principal, collection_id, *, after="", limit=100):
        if not 1 <= limit <= 100:
            raise LayerError("BUDGET_EXHAUSTED", "layer page limit must be between 1 and 100")
        scope = self.namespace(collection_id)
        with self.registry.transaction(scope) as tx:
            rows = tx.page(scope, "layer", after=after, limit=limit)
        # Fail closed on a restricted page rather than silently claim complete
        # discovery. Production adapters may supply policy-aware enumeration.
        return [self.descriptor(principal, collection_id, key) for key, _ in rows]

    def adapter(self, layer, operation):
        if operation not in layer.capabilities:
            raise LayerError("DISABLED_CAPABILITY", "layer does not support this operation")
        scope = self.namespace(layer.collection_id)
        with self.registry.transaction(scope) as tx:
            raw = tx.get(scope, "layer-version", layer.version_id)
        adapter = self.adapters.get(raw["adapter_id"]) if raw else None
        if adapter is None or operation not in adapter.capabilities:
            raise LayerError("DISABLED_CAPABILITY", "source adapter is unavailable")
        return adapter

    def page(self, principal, collection_id, layer_id, *, after="", limit=100):
        if not 1 <= limit <= 100:
            raise LayerError("BUDGET_EXHAUSTED", "record page limit must be between 1 and 100")
        layer = self.descriptor(principal, collection_id, layer_id)
        self.authorize(principal, layer, "enumerate")
        adapter = self.adapter(layer, "enumerate")
        before = self.watermark(principal, layer, adapter=adapter)
        after = cursors.decode(layer, after, before)
        rows = adapter.page(layer, principal, after=after, limit=limit + 1)
        if len(rows) > limit + 1:
            raise LayerError("INVALID_ADAPTER_RESULT", "source exceeded the admitted page limit")
        ids = [row.id for row in rows]
        if ids != sorted(set(ids)) or any(key <= after for key in ids):
            raise LayerError("INVALID_ADAPTER_RESULT", "source page is not a unique keyset")
        retained = {}
        for row in rows:
            if not isinstance(row, LayerRecord):
                raise LayerError("INVALID_ADAPTER_RESULT", "source returned an invalid record type")
            self.validate_member(layer, row, retained)
        # Return the byte-fitting prefix; the cursor resumes after its last item.
        items, response_bytes = [], 0
        for row in rows[:limit]:
            response_bytes += len(row.model_dump_json().encode())
            if response_bytes > PAGE_RECORD_BYTES:
                break
            items.append(row)
        if rows and not items:
            raise LayerError("BUDGET_EXHAUSTED", "source record exceeds the response byte budget")
        truncated = len(items) < min(len(rows), limit)
        if self.watermark(principal, layer, adapter=adapter) != before:
            raise LayerError("CONFLICT", "source membership changed during enumeration")
        return LayerRecordPage(
            items=items,
            partial=truncated,
            layer_version=layer.version_id,
            source_watermark=before,
            next_cursor=cursors.encode(layer, items[-1].id, before)
            if truncated or len(rows) > limit
            else None,
        )

    def watermark(self, principal, layer, *, adapter=None):
        adapter = adapter or self.adapter(layer, "enumerate")
        value = adapter.watermark(layer, principal) if hasattr(adapter, "watermark") else None
        if value is not None and type(value) not in {str, int}:
            raise LayerError("INVALID_ADAPTER_RESULT", "source watermark has an invalid type")
        return value

    def read(
        self, principal, collection_id, layer_id, record_id, *, revision_id=None, layer_version=None
    ):
        current = self.descriptor(principal, collection_id, layer_id)
        self.authorize(principal, current, "exact_read")
        self.adapter(current, "exact_read")
        layer = self.descriptor(principal, collection_id, layer_id, version=layer_version)
        self.authorize(principal, layer, "exact_read")
        row = self.adapter(layer, "exact_read").read(
            layer, principal, record_id, revision_id if layer_version else None
        )
        # An explicit historical version is strict; a current read admits
        # members recorded under a retained earlier revision of this layer.
        if layer_version is None:
            self.validate_member(layer, row)
        else:
            validate_record(layer, row)
        if row.id != record_id or (revision_id is not None and row.revision_id != revision_id):
            raise LayerError("STALE_SOURCE", "source did not return the requested exact revision")
        return row


class MemoryLayerAdapter:
    """Bounded offline fixture only; not a production canonical source."""

    capabilities = frozenset({"enumerate", "exact_read", "attribute_query"})

    def __init__(self, records=()):
        self.records = {r.id: r.model_dump(mode="json") for r in records}
        self.revoked = set()

    def watermark(self, layer, principal):
        from geonemo.client.layers import content_id

        return content_id("fixture-membership", [self.records, sorted(self.revoked)])

    def page(self, layer, principal, *, after, limit):
        return [
            self.read(layer, principal, key, None)
            for key in sorted(self.records)
            if key > after and key not in self.revoked
        ][:limit]

    def read(self, layer, principal, record_id, revision_id=None):
        raw = self.records.get(record_id)
        if raw is None or record_id in self.revoked:
            raise LayerError("NOT_FOUND", "source record is unavailable")
        row = LayerRecord.model_validate(raw)
        if revision_id is not None and row.revision_id != revision_id:
            raise LayerError("STALE_SOURCE", "historical source revision is unavailable")
        return row


def read_pins(service, principal, pins, *, historical=False):
    """Admit each layer once and batch exact source lookups when supported."""
    if len(pins) > 1000:
        raise LayerError("BUDGET_EXHAUSTED", "source validation batch exceeds bounds")
    groups, resolved, response_bytes = {}, {}, 0
    for pin in pins:
        groups.setdefault((pin.collection_id, pin.layer_id, pin.layer_version), []).append(pin)
    for (collection_id, layer_id, version), selected in groups.items():
        current = service.descriptor(principal, collection_id, layer_id)
        service.authorize(principal, current, "exact_read")
        service.adapter(current, "exact_read")
        if not historical and current.version_id != version:
            raise LayerError("STALE_SOURCE", "source layer revision changed")
        layer = service.descriptor(
            principal, collection_id, layer_id, version=version if historical else None
        )
        adapter = service.adapter(layer, "exact_read")
        requests = list(
            dict.fromkeys(
                (p.record_id, p.record_revision if historical else None) for p in selected
            )
        )
        by_request = {}
        for start in range(0, len(requests), 32):
            batch = requests[start : start + 32]
            if hasattr(adapter, "read_many"):
                rows = adapter.read_many(layer, principal, batch)
            else:
                rows = [adapter.read(layer, principal, key, revision) for key, revision in batch]
            if len(rows) != len(batch):
                raise LayerError("INVALID_ADAPTER_RESULT", "source omitted required exact records")
            for row in rows:
                if not isinstance(row, LayerRecord):
                    raise LayerError(
                        "INVALID_ADAPTER_RESULT", "source returned an invalid record type"
                    )
                response_bytes += len(row.model_dump_json().encode())
                if response_bytes > 32 * 1024 * 1024:
                    raise LayerError(
                        "BUDGET_EXHAUSTED", "source validation exceeds its byte budget"
                    )
            by_request.update(zip(batch, rows, strict=True))
        for pin in selected:
            row = by_request[(pin.record_id, pin.record_revision if historical else None)]
            validate_record(layer, row)
            if row.id != pin.record_id or row.revision_id != pin.record_revision:
                raise LayerError("STALE_SOURCE", "source record revision changed")
            resolved[(collection_id, layer_id, pin.record_id, pin.record_revision)] = row
    return [resolved[(p.collection_id, p.layer_id, p.record_id, p.record_revision)] for p in pins]
