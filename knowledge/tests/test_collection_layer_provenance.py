# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from geonemo.client.layers import DependencyManifest
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.provenance import pin_record, validate_dependencies
from test_collection_layer_adapters import setup_layer


def test_all_inputs_are_pinned_and_changes_or_revocations_invalidate():
    service, descriptor, adapter = setup_layer()
    row = service.read("alice", descriptor.collection_id, descriptor.id, "r1")
    image, mask = pin_record(row, role="image"), pin_record(row, role="mask", member={"band": 1})
    manifest = DependencyManifest(
        inputs=[image, mask], recipe_id="prepare-v1", output_digest="a" * 64
    )
    reordered = manifest.model_copy(update={"inputs": [mask, image]})
    assert manifest.id == reordered.id
    assert len(validate_dependencies(service, "alice", manifest)) == 2
    adapter.records["r1"]["source_revision"] = "v2"
    with pytest.raises(LayerError, match="revision"):
        validate_dependencies(service, "alice", manifest)
    adapter.revoked.add("r1")
    with pytest.raises(LayerError, match="unavailable"):
        validate_dependencies(service, "alice", manifest, historical=True)


def test_historical_reads_enforce_current_policy_and_do_not_invent_retained_history():
    service, descriptor, _ = setup_layer()
    row = service.read("alice", descriptor.collection_id, descriptor.id, "r1")
    manifest = DependencyManifest(inputs=[pin_record(row)], recipe_id="v1", output_digest="0" * 64)
    updated = descriptor.model_copy(update={"policy_ref": "restricted"})
    service.register("alice", updated, "fixture")
    old_authorize = service.authorize

    def authorize(principal, layer, operation):
        old_authorize(principal, layer, operation)
        if layer.policy_ref == "restricted":
            raise LayerError("FORBIDDEN", "current source policy denies historical access")

    service.authorize = authorize
    with pytest.raises(LayerError, match="current source policy"):
        validate_dependencies(service, "alice", manifest, historical=True)


def test_historical_read_cannot_restore_a_disabled_current_capability():
    service, descriptor, _ = setup_layer()
    row = service.read("alice", descriptor.collection_id, descriptor.id, "r1")
    service.register("alice", descriptor.model_copy(update={"capabilities": []}))
    with pytest.raises(LayerError, match="support"):
        service.read(
            "alice",
            descriptor.collection_id,
            descriptor.id,
            row.id,
            revision_id=row.revision_id,
            layer_version=descriptor.version_id,
        )
