# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from fastapi import HTTPException

from geonemo.client.layers import CollectionCreate, CollectionLayer, LayerRecord, LayerRecordBatch
from geonemo.core.access.security import Principal
from geonemo.knowledge.collection_layers.adapters import LayerService
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.storage import LayerStorage, RegistryLayerAdapter
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry

ALICE = Principal("alice", frozenset({"services:read", "tools:execute"}))
BOB = Principal("bob", ALICE.scopes)


def composed(registry=None):
    registry = registry or MemoryRegistry()
    storage = LayerStorage(registry)
    storage.create_collection(ALICE, CollectionCreate(id="mixed", name="Mixed"))
    adapter = RegistryLayerAdapter(storage)
    layers = LayerService(
        registry,
        {"collection-import": adapter},
        collection_exists=lambda c: storage.collection(c) is not None,
        authorize=storage.authorize,
    )
    layer = CollectionLayer(
        collection_id="mixed",
        id="custom",
        name="Samples",
        data_kind="custom",
        schema_version="v1",
        data_schema={"type": "object"},
        authority="collection-import",
        policy_ref="collection",
        capabilities=sorted(adapter.capabilities),
    )
    layers.register(ALICE, layer, "collection-import")
    return storage, layers, layer


def imported(layer, key="r1", value=1):
    return LayerRecord(
        collection_id=layer.collection_id,
        layer_id=layer.id,
        layer_version=layer.version_id,
        id=key,
        source_id="upstream/" + key,
        source_revision=str(value),
        properties={"value": value},
    )


def test_ingestion_is_idempotent_atomic_and_durable_across_service_composition():
    storage, layers, layer = composed()
    first = imported(layer)
    receipt = storage.write(ALICE, layer, LayerRecordBatch(items=[first], expected_watermark=0))
    assert receipt.watermark == 1
    assert storage.write(ALICE, layer, LayerRecordBatch(items=[first])).watermark == 1
    second = imported(layer, value=2)
    with pytest.raises(LayerError, match="watermark"):
        storage.write(ALICE, layer, LayerRecordBatch(items=[second], expected_watermark=0))
    storage.write(ALICE, layer, LayerRecordBatch(items=[second], expected_watermark=1))
    fresh_storage, fresh_layers, _ = composed(storage.registry)
    assert fresh_layers.read(ALICE, "mixed", "custom", "r1").properties["value"] == 2
    with pytest.raises(LayerError, match="revision"):
        layers.read(ALICE, "mixed", "custom", "r1", revision_id=first.revision_id)
    assert (
        layers.read(
            ALICE,
            "mixed",
            "custom",
            "r1",
            revision_id=first.revision_id,
            layer_version=layer.version_id,
        )
        == first
    )
    assert [c.sequence for c in fresh_storage.changes(ALICE, layer).items] == [1, 2]


def test_tombstones_do_not_end_pagination_or_resurrect_historical_data():
    storage, layers, layer = composed()
    storage.write(
        ALICE, layer, LayerRecordBatch(items=[imported(layer, key=f"r{i}") for i in range(6)])
    )
    for i in range(4):
        storage.revoke("mixed", "custom", f"r{i}")
    page = layers.page(ALICE, "mixed", "custom", limit=1)
    assert page.items[0].id == "r4" and page.next_cursor is not None
    assert (
        layers.page(ALICE, "mixed", "custom", after=page.next_cursor, limit=1).items[0].id == "r5"
    )
    with pytest.raises(LayerError):
        layers.read(
            ALICE,
            "mixed",
            "custom",
            "r0",
            revision_id=imported(layer, key="r0").revision_id,
            layer_version=layer.version_id,
        )
    assert layers.page(BOB, "mixed", "custom", limit=1).items[0].id == "r4"


def test_collections_are_readable_by_all_but_changed_only_by_their_owner():
    storage, layers, layer = composed()
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer)]))
    assert [c.id for c in storage.collections(BOB)[0]] == ["mixed"]
    assert layers.read(BOB, "mixed", "custom", "r1").properties["value"] == 1
    with pytest.raises(LayerError, match="owner"):
        storage.write(BOB, layer, LayerRecordBatch(items=[imported(layer, value=2)]))
    workload = Principal("alice", ALICE.scopes, "deployment", {"collections": ["other"]})
    assert storage.collections(workload)[0] == []
    with pytest.raises(LayerError, match="workload"):
        layers.read(workload, "mixed", "custom", "r1")


def test_existing_catalog_collection_names_require_an_operator_to_claim():
    storage = LayerStorage(MemoryRegistry(), reserved=lambda name: name == "sentinel-2")
    with pytest.raises(HTTPException) as denied:
        storage.create_collection(BOB, CollectionCreate(id="sentinel-2", name="Sentinel-2"))
    assert denied.value.status_code == 403
    assert storage.collection("sentinel-2") is None
    operator = Principal("ops", ALICE.scopes | {"collections:manage"})
    storage.create_collection(operator, CollectionCreate(id="sentinel-2", name="Sentinel-2"))
    assert storage.collection("sentinel-2").owner_id == "ops"
    # New names stay self-service, and an owner's identical replay is idempotent.
    created = storage.create_collection(BOB, CollectionCreate(id="bob-notes", name="Notes"))
    assert storage.create_collection(BOB, CollectionCreate(id="bob-notes", name="Notes")) == created
    with pytest.raises(LayerError, match="already registered"):
        storage.create_collection(ALICE, CollectionCreate(id="bob-notes", name="Notes"))
    deployment = Principal("ops", operator.scopes, "deployment", {"collections": ["new"]})
    with pytest.raises(LayerError, match="workloads"):
        storage.create_collection(deployment, CollectionCreate(id="new", name="New"))


def test_collections_stored_with_the_retired_sharing_flag_still_load():
    registry = MemoryRegistry()
    storage = LayerStorage(registry)
    with registry.transaction(storage.collection_scope) as tx:
        tx.put(
            storage.collection_scope,
            "collection",
            "legacy",
            {
                "id": "legacy",
                "name": "Legacy",
                "description": "",
                "shared_read": False,
                "owner_id": "alice",
            },
        )
    assert storage.collection("legacy").owner_id == "alice"
    assert [c.id for c in storage.collections(BOB)[0]] == ["legacy"]


def test_records_of_a_retained_earlier_schema_stay_readable_after_a_new_version():
    storage, layers, layer = composed()
    storage.write(
        ALICE, layer, LayerRecordBatch(items=[imported(layer, key=f"r{i}") for i in range(3)])
    )
    newer = layer.model_copy(
        update={
            "schema_version": "v2",
            "data_schema": {"type": "object", "properties": {"value": {"type": "integer"}}},
        }
    )
    layers.register(ALICE, newer, "collection-import")
    assert layers.descriptor(ALICE, "mixed", "custom") == newer
    page = layers.page(ALICE, "mixed", "custom", limit=100)
    assert [r.id for r in page.items] == ["r0", "r1", "r2"]
    assert page.layer_version == newer.version_id
    assert {r.layer_version for r in page.items} == {layer.version_id}
    assert layers.read(ALICE, "mixed", "custom", "r1") == imported(layer, key="r1")
    # Explicit historical reads stay strict to the requested version.
    with pytest.raises(LayerError) as strict:
        layers.read(
            ALICE,
            "mixed",
            "custom",
            "r1",
            revision_id=imported(layer, key="r1").revision_id,
            layer_version=newer.version_id,
        )
    assert strict.value.code == "INVALID_MEMBERSHIP"
    # New members are admitted only under the current version; both coexist.
    storage.write(ALICE, newer, LayerRecordBatch(items=[imported(newer, key="r3", value=3)]))
    with pytest.raises(LayerError, match="schema changed"):
        storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r4")]))
    page = layers.page(ALICE, "mixed", "custom", limit=100)
    assert [r.layer_version for r in page.items] == [layer.version_id] * 3 + [newer.version_id]


def test_members_claiming_an_unretained_or_foreign_version_are_rejected():
    storage, layers, layer = composed()
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer)]))
    scope = storage.scope("mixed")
    with storage.registry.transaction(scope) as tx:
        head = tx.get(scope, "member:custom", "r1")
        head["record"]["layer_version"] = "layer_unknown"
        tx.put(scope, "member:custom", "r1", head)
    with pytest.raises(LayerError) as denied:
        layers.page(ALICE, "mixed", "custom")
    assert denied.value.code == "INVALID_MEMBERSHIP"


def test_admission_rejects_a_record_larger_than_one_page(monkeypatch):
    from geonemo.knowledge.collection_layers import adapters as module

    storage, layers, layer = composed()
    small = imported(layer, key="r1")
    large = imported(layer, key="r2").model_copy(update={"properties": {"value": "x" * 4096}})
    monkeypatch.setattr(module, "PAGE_RECORD_BYTES", len(small.model_dump_json().encode()) + 64)
    with pytest.raises(LayerError, match="page byte budget") as denied:
        storage.write(ALICE, layer, LayerRecordBatch(items=[small, large]))
    assert denied.value.code == "BUDGET_EXHAUSTED"
    assert storage.watermark("mixed", "custom") == 0
    storage.write(ALICE, layer, LayerRecordBatch(items=[small]))
    assert [r.id for r in layers.page(ALICE, "mixed", "custom").items] == ["r1"]
