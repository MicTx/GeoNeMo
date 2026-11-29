# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from geonemo.knowledge.collection_layers.adapters import LayerService, MemoryLayerAdapter
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from test_collection_layer_contracts import layer, record


def setup_layer():
    descriptor = layer(capabilities=["enumerate", "exact_read", "attribute_query"])
    adapter = MemoryLayerAdapter([record(descriptor, properties={"value": 4})])

    def authorize(principal, layer, operation):
        if getattr(principal, "user_id", principal) != "alice":
            raise LayerError("FORBIDDEN", "source policy denies access")

    service = LayerService(
        MemoryRegistry(),
        {"fixture": adapter},
        collection_exists=lambda c: c == descriptor.collection_id,
        authorize=authorize,
    )
    service.register("alice", descriptor, "fixture")
    return service, descriptor, adapter


def test_exact_read_policy_capabilities_and_revocation():
    service, descriptor, adapter = setup_layer()
    args = (descriptor.collection_id, descriptor.id)
    row = service.page("alice", *args, limit=1).items[0]
    assert service.read("alice", *args, row.id, revision_id=row.revision_id) == row
    with pytest.raises(LayerError, match="policy"):
        service.read("bob", *args, row.id)
    with pytest.raises(LayerError, match="revision"):
        service.read("alice", *args, row.id, revision_id="old")
    with pytest.raises(LayerError, match="support"):
        service.adapter(descriptor, "render")
    adapter.revoked.add(row.id)
    with pytest.raises(LayerError, match="unavailable"):
        service.read("alice", *args, row.id)


def test_unknown_metadata_layer_and_bounded_validated_pages():
    service, descriptor, adapter = setup_layer()
    unknown = layer("unknown").model_copy(update={"id": "opaque"})
    service.register("alice", unknown)
    assert service.descriptor("alice", unknown.collection_id, unknown.id) == unknown
    with pytest.raises(LayerError, match="support"):
        service.page("alice", unknown.collection_id, unknown.id)
    with pytest.raises(LayerError, match="limit"):
        service.page("alice", descriptor.collection_id, descriptor.id, limit=101)
    adapter.page = lambda *args, **kwargs: [record(descriptor)] * 3
    with pytest.raises(LayerError, match="limit"):
        service.page("alice", descriptor.collection_id, descriptor.id, limit=1)


def test_a_layer_revision_cannot_be_rebound_to_another_adapter():
    service, descriptor, adapter = setup_layer()
    service.adapters["other"] = adapter
    with pytest.raises(LayerError, match="different adapter") as conflict:
        service.register("alice", descriptor, "other")
    assert conflict.value.code == "CONFLICT"
    assert service.register("alice", descriptor, "fixture") == descriptor
    args = (descriptor.collection_id, descriptor.id)
    assert service.page("alice", *args, limit=1).items[0].id == "r1"


def test_pages_return_the_byte_fitting_prefix_and_resume(monkeypatch):
    from geonemo.knowledge.collection_layers import adapters as module

    service, descriptor, adapter = setup_layer()
    rows = [
        record(descriptor, properties={"value": i}).model_copy(update={"id": f"r{i}"})
        for i in range(5)
    ]
    adapter.records = {r.id: r.model_dump(mode="json") for r in rows}
    size = len(rows[0].model_dump_json().encode())
    monkeypatch.setattr(module, "PAGE_RECORD_BYTES", 2 * size)
    args = (descriptor.collection_id, descriptor.id)
    seen, cursor = [], ""
    while True:
        page = service.page("alice", *args, after=cursor, limit=3)
        assert len(page.items) <= 2
        seen.extend(r.id for r in page.items)
        if page.next_cursor is None:
            assert not page.partial
            break
        cursor = page.next_cursor
    assert seen == [r.id for r in rows]
    first = service.page("alice", *args, limit=3)
    assert first.partial and [r.id for r in first.items] == ["r0", "r1"]
    exact = service.page("alice", *args, limit=2)
    assert not exact.partial and exact.next_cursor is not None
    monkeypatch.setattr(module, "PAGE_RECORD_BYTES", size - 1)
    with pytest.raises(LayerError, match="byte budget"):
        service.page("alice", *args, limit=3)
