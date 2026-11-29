# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest

from geonemo.client.layers import (
    DependencyManifest,
    DerivedOutputRegistration,
    LayerRecordBatch,
    LayerSelection,
    LayerSnapshotRequest,
)
from geonemo.core.access.security import Principal
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.dependencies import DerivedOutputs
from geonemo.knowledge.collection_layers.provenance import pin_record
from geonemo.knowledge.collection_layers.snapshots import LayerSnapshots
from test_collection_layer_storage import ALICE, BOB, composed, imported


def test_snapshot_replays_retained_data_after_update_but_never_after_revocation():
    storage, layers, layer = composed()
    old = imported(layer)
    storage.write(ALICE, layer, LayerRecordBatch(items=[old]))
    snapshots = LayerSnapshots(layers)
    created = snapshots.publish(
        ALICE,
        LayerSnapshotRequest(layers=[LayerSelection(collection_id="mixed", layer_id="custom")]),
    )
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer, value=2)]))
    _, rows = LayerSnapshots(layers).get(ALICE, created.id)
    assert rows == [old]
    with pytest.raises(LayerError, match="unavailable"):
        snapshots.get(ALICE, created.id, require_current=True)
    assert snapshots.get(BOB, created.id)[1] == [old]
    outside = Principal("bob", BOB.scopes, "deployment", {"collections": ["other"]})
    with pytest.raises(LayerError, match="workload"):
        snapshots.get(outside, created.id)
    storage.revoke("mixed", "custom", "r1")
    with pytest.raises(LayerError, match="revoked"):
        snapshots.get(ALICE, created.id)


def test_snapshot_does_not_publish_partial_membership_or_assume_retained_history():
    storage, layers, layer = composed()
    storage.write(
        ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r1"), imported(layer, key="r2")])
    )
    request = LayerSnapshotRequest(
        layers=[LayerSelection(collection_id="mixed", layer_id="custom")], max_records=1
    )
    with pytest.raises(LayerError, match="bounds"):
        LayerSnapshots(layers).publish(ALICE, request)
    layers.adapters["collection-import"].retains_revisions = False
    with pytest.raises(LayerError, match="retained"):
        LayerSnapshots(layers).publish(ALICE, request.model_copy(update={"max_records": 10}))


def test_derived_output_reconciliation_is_durable_and_output_digest_is_grounded():
    from geonemo.knowledge.embedding_retrieval.contracts import canonical

    storage, layers, layer = composed()
    source, output = imported(layer, key="source"), imported(layer, key="derived", value=42)
    storage.write(ALICE, layer, LayerRecordBatch(items=[source, output]))
    registration = DerivedOutputRegistration(
        output=pin_record(output),
        manifest=DependencyManifest(
            inputs=[pin_record(source)],
            recipe_id="fixture/v1",
            output_digest=hashlib.sha256(canonical(output.properties).encode()).hexdigest(),
        ),
    )
    outputs = DerivedOutputs(layers)
    first = outputs.register(ALICE, registration)
    assert first.state == "current"
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer, key="source", value=2)]))
    results, _ = DerivedOutputs(layers).reconcile(ALICE)
    assert results[0].state == "stale"
    with layers.registry.transaction(outputs.scope) as tx:
        assert tx.get(outputs.scope, "output", first.id)["state"] == "stale"
    with pytest.raises(LayerError, match="digest"):
        outputs.register(
            ALICE,
            registration.model_copy(
                update={
                    "manifest": registration.manifest.model_copy(
                        update={
                            "inputs": [pin_record(imported(layer, key="source", value=2))],
                            "output_digest": "0" * 64,
                        }
                    )
                }
            ),
        )


def test_snapshot_verifies_and_replays_native_asset_bytes_and_detects_loss(tmp_path):
    from test_collection_layer_assets import asset_setup

    storage, layers, layer, record, assets, upload = asset_setup(tmp_path)
    layers.assets = assets
    assets.put(ALICE, "mixed", "custom", "r1", "native", upload)
    snapshots = LayerSnapshots(layers)
    view = snapshots.publish(
        ALICE,
        LayerSnapshotRequest(layers=[LayerSelection(collection_id="mixed", layer_id="custom")]),
    )
    assert view.manifest.asset_bytes == record.assets[0].byte_length
    changed = record.model_copy(update={"source_revision": "v2", "properties": {"new": True}})
    storage.write(ALICE, layer, LayerRecordBatch(items=[changed]))
    assert snapshots.get(ALICE, view.id)[1] == [record]
    (tmp_path / record.assets[0].content_digest).unlink()
    with pytest.raises(LayerError, match="assets"):
        snapshots.get(ALICE, view.id)


def test_transitive_dependencies_cycles_and_snapshot_ancestry():
    from geonemo.knowledge.embedding_retrieval.contracts import canonical

    storage, layers, layer = composed()
    rows = [imported(layer, key=k, value=v) for k, v in (("a", 1), ("b", 2), ("c", 3))]
    storage.write(ALICE, layer, LayerRecordBatch(items=rows))
    outputs = DerivedOutputs(layers)
    layers.derived_outputs = outputs

    def declare(out, inp):
        return outputs.register(
            ALICE,
            DerivedOutputRegistration(
                output=pin_record(out),
                manifest=DependencyManifest(
                    inputs=[pin_record(inp)],
                    recipe_id="fixture",
                    output_digest=hashlib.sha256(canonical(out.properties).encode()).hexdigest(),
                ),
            ),
        )

    declare(rows[1], rows[0])
    top = declare(rows[2], rows[1])
    with pytest.raises(LayerError, match="cycles"):
        declare(rows[0], rows[2])
    snapshot = LayerSnapshots(layers).publish(
        ALICE,
        LayerSnapshotRequest(layers=[LayerSelection(collection_id="mixed", layer_id="custom")]),
    )
    assert len(snapshot.manifest.derived_outputs) == 2
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer, key="a", value=99)]))
    assert outputs.get(ALICE, top.id).state == "stale"
    assert not outputs.eligible(ALICE, rows[2])
    assert len(LayerSnapshots(layers).get(ALICE, snapshot.id)[1]) == 3


def test_require_current_rejects_members_added_after_capture():
    storage, layers, layer = composed()
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r1")]))
    snapshots = LayerSnapshots(layers)
    request = LayerSnapshotRequest(
        layers=[LayerSelection(collection_id="mixed", layer_id="custom")]
    )
    created = snapshots.publish(ALICE, request)
    assert len(snapshots.get(ALICE, created.id, require_current=True)[1]) == 1
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r2")]))
    with pytest.raises(LayerError, match="membership") as caught:
        snapshots.get(ALICE, created.id, require_current=True)
    assert caught.value.code == "INCOMPLETE_SNAPSHOT"
    # Historical replay still returns exactly the captured membership.
    assert [row.id for row in snapshots.get(ALICE, created.id)[1]] == ["r1"]


def test_require_current_rejects_initially_empty_layer_after_member_added():
    storage, layers, layer = composed()
    snapshots = LayerSnapshots(layers)
    created = snapshots.publish(
        ALICE,
        LayerSnapshotRequest(layers=[LayerSelection(collection_id="mixed", layer_id="custom")]),
    )
    assert created.manifest.sources == []
    assert snapshots.get(ALICE, created.id, require_current=True)[1] == []
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r1")]))
    with pytest.raises(LayerError, match="membership"):
        snapshots.get(ALICE, created.id, require_current=True)
    assert snapshots.get(ALICE, created.id)[1] == []


def test_concurrent_opposite_dependency_registrations_cannot_both_pass_cycle_checks():
    import threading

    from geonemo.knowledge.embedding_retrieval.contracts import canonical

    storage, layers, layer = composed()
    a, b = imported(layer, key="a", value=1), imported(layer, key="b", value=2)
    storage.write(ALICE, layer, LayerRecordBatch(items=[a, b]))
    outputs = DerivedOutputs(layers)

    def registration(out, inp):
        return DerivedOutputRegistration(
            output=pin_record(out),
            manifest=DependencyManifest(
                inputs=[pin_record(inp)],
                recipe_id="fixture",
                output_digest=hashlib.sha256(canonical(out.properties).encode()).hexdigest(),
            ),
        )

    results = {}

    def run(name, out, inp):
        try:
            results[name] = outputs.register(ALICE, registration(out, inp)).state
        except LayerError as exc:
            results[name] = exc.code

    original = outputs.reject_cycles
    second = threading.Thread(target=run, args=("b->a", b, a))

    def interleave(*args, **kwargs):
        original(*args, **kwargs)
        if not second.is_alive() and "b->a" not in results:
            # Force B->A to validate after A->B validated but before A->B inserts.
            second.start()
            second.join(timeout=0.5)

    outputs.reject_cycles = interleave
    run("a->b", a, b)
    second.join(timeout=10)
    assert not second.is_alive()
    assert sorted(results.values()) == ["INVALID_DEPENDENCIES", "current"]


def test_snapshot_budget_filled_exactly_by_one_layer_admits_an_empty_next_layer():
    storage, layers, layer = composed()
    empty = layer.model_copy(update={"id": "empty"})
    layers.register(ALICE, empty, "collection-import")
    storage.write(
        ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r1"), imported(layer, key="r2")])
    )
    selections = [
        LayerSelection(collection_id="mixed", layer_id="custom"),
        LayerSelection(collection_id="mixed", layer_id="empty"),
    ]
    snapshots = LayerSnapshots(layers)
    created = snapshots.publish(ALICE, LayerSnapshotRequest(layers=selections, max_records=2))
    assert len(created.manifest.sources) == 2
    assert [x.layer_id for x in created.manifest.layers] == ["custom", "empty"]
    # The bounded probe still rejects a further member in the next layer.
    storage.write(ALICE, empty, LayerRecordBatch(items=[imported(empty, key="e1")]))
    with pytest.raises(LayerError, match="bounds"):
        snapshots.publish(ALICE, LayerSnapshotRequest(layers=selections, max_records=2))


def test_registration_reports_a_target_that_changed_after_its_declaration_committed(
    monkeypatch,
):
    from geonemo.knowledge.collection_layers import dependencies
    from geonemo.knowledge.embedding_retrieval.contracts import canonical

    storage, layers, layer = composed()
    source, output = imported(layer, key="source"), imported(layer, key="derived", value=42)
    storage.write(ALICE, layer, LayerRecordBatch(items=[source, output]))
    registration = DerivedOutputRegistration(
        output=pin_record(output),
        manifest=DependencyManifest(
            inputs=[pin_record(source)],
            recipe_id="fixture/v1",
            output_digest=hashlib.sha256(canonical(output.properties).encode()).hexdigest(),
        ),
    )
    read_pins = dependencies.read_pins

    def nonretaining(service, principal, pins, *, historical=False):
        # A catalog/GKB-like source keeps no history: once the target changes
        # after admission, its exact historical read reports STALE_SOURCE.
        if historical:
            raise LayerError("STALE_SOURCE", "historical catalog revision is unavailable")
        return read_pins(service, principal, pins, historical=historical)

    monkeypatch.setattr(dependencies, "read_pins", nonretaining)
    outputs = DerivedOutputs(layers)
    view = outputs.register(ALICE, registration)
    assert (view.state, view.reason) == ("unavailable", "TARGET_UNAVAILABLE")
    with layers.registry.transaction(outputs.scope) as tx:
        stored = tx.get(outputs.scope, "output", view.id)
    assert stored == view.model_dump(mode="json")
    assert outputs.ids_for_record(output.revision_id) == [view.id]
    # Reconciliation records the same state instead of aborting its page.
    results, _ = outputs.reconcile(ALICE)
    assert results == []
    assert outputs.declaration(view.id).state == "unavailable"
