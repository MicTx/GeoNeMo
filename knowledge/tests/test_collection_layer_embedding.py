# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from geonemo.client.layers import DependencyManifest
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.embedding import LayerEmbeddingSource, source_for_record
from geonemo.knowledge.collection_layers.provenance import pin_record
from test_collection_layer_adapters import setup_layer


def test_source_contract_exact_bytes_and_forged_identity_rejection():
    service, layer, adapter = setup_layer()
    row = service.read("alice", layer.collection_id, layer.id, "r1")
    source = source_for_record(row)
    bridge = LayerEmbeddingSource(service, "alice")
    assert bridge.eligible([source], historical=False) == {source.id}
    assert b'"properties":{"value":4}' in bridge.read(source, max_bytes=4096)
    with pytest.raises(LayerError, match="bounds"):
        bridge.read(source, max_bytes=2)
    adapter.records["r1"]["properties"]["value"] = 5
    assert bridge.eligible([source], historical=False) == set()
    assert LayerEmbeddingSource(service, "bob").eligible([source], historical=True) == set()


def test_dependency_contract_changes_identity_without_vector_storage():
    service, layer, _ = setup_layer()
    row = service.read("alice", layer.collection_id, layer.id, "r1")
    one = DependencyManifest(inputs=[pin_record(row)], recipe_id="v1", output_digest="a" * 64)
    two = one.model_copy(update={"recipe_id": "v2"})
    a, b = source_for_record(row, dependencies=one), source_for_record(row, dependencies=two)
    assert a.key == b.key and a.id != b.id
    assert LayerEmbeddingSource(service, "alice").eligible([a, b], historical=False) == {a.id, b.id}
