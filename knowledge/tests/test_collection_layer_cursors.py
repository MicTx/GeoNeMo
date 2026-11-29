# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from geonemo.client.layers import LayerRecordBatch
from geonemo.knowledge.collection_layers.contracts import LayerError
from test_collection_layer_storage import ALICE, composed, imported


def test_source_change_between_pages_rejects_stale_continuation():
    storage, layers, layer = composed()
    storage.write(
        ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r1"), imported(layer, key="r2")])
    )
    page = layers.page(ALICE, "mixed", "custom", limit=1)
    assert page.source_watermark == 2
    storage.write(ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r3")]))
    with pytest.raises(LayerError, match="restart pagination"):
        layers.page(ALICE, "mixed", "custom", after=page.next_cursor, limit=1)


def test_cursor_is_bound_to_layer_schema_and_unsupported_raw_offsets_fail():
    storage, layers, layer = composed()
    storage.write(
        ALICE, layer, LayerRecordBatch(items=[imported(layer, key="r1"), imported(layer, key="r2")])
    )
    page = layers.page(ALICE, "mixed", "custom", limit=1)
    layers.register(ALICE, layer.model_copy(update={"schema_version": "v2"}), "collection-import")
    with pytest.raises(LayerError, match="layer revision"):
        layers.page(ALICE, "mixed", "custom", after=page.next_cursor, limit=1)
    with pytest.raises(LayerError, match="layer revision"):
        layers.page(ALICE, "mixed", "custom", after="r1", limit=1)
