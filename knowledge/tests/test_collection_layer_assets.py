# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import hashlib

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from geonemo.client.layers import LayerAsset, LayerAssetUpload, LayerRasterWindow, LayerRecordBatch
from geonemo.core.access.security import Principal
from geonemo.knowledge.collection_layers.assets import LayerAssets
from geonemo.knowledge.collection_layers.contracts import LayerError
from test_collection_layer_storage import ALICE, BOB, composed, imported


def raster_bytes():
    with MemoryFile() as file:
        with file.open(
            driver="GTiff",
            height=4,
            width=5,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(10, 20, 0.01, 0.01),
            nodata=-9999,
        ) as source:
            data = np.arange(20, dtype="float32").reshape(4, 5)
            data[1, 1] = -9999
            source.write(data, 1)
        return file.read()


def asset_setup(tmp_path):
    storage, layers, layer = composed()
    content = raster_bytes()
    record = imported(layer).model_copy(
        update={
            "assets": [
                LayerAsset(
                    id="native",
                    media_type="image/tiff",
                    content_digest=hashlib.sha256(content).hexdigest(),
                    byte_length=len(content),
                )
            ]
        }
    )
    storage.write(ALICE, layer, LayerRecordBatch(items=[record]))
    assets = LayerAssets(layers, tmp_path)
    upload = LayerAssetUpload(content_base64=base64.b64encode(content).decode())
    return storage, layers, layer, record, assets, upload


def test_native_asset_window_preserves_grid_values_and_nodata(tmp_path):
    _, _, _, record, assets, upload = asset_setup(tmp_path)
    args = ("mixed", "custom", "r1", "native")
    receipt = assets.put(ALICE, *args, upload)
    assert receipt.record_revision == record.revision_id
    result = assets.window(ALICE, *args, LayerRasterWindow(row=1, column=1, width=2, height=2))
    assert result.values == [[[None, 7.0], [11.0, 12.0]]]
    assert result.crs == "EPSG:4326"
    assert result.transform == pytest.approx([0.01, 0, 10.01, 0, -0.01, 19.99])
    with pytest.raises(LayerError, match="outside"):
        assets.window(ALICE, *args, LayerRasterWindow(row=3, column=4, width=2, height=2))
    assert assets.read(BOB, *args)[2] == assets.read(ALICE, *args)[2]
    outside = Principal("bob", BOB.scopes, "deployment", {"collections": ["other"]})
    with pytest.raises(LayerError, match="workload"):
        assets.read(outside, *args)


def test_asset_integrity_and_source_revocation_are_rechecked(tmp_path):
    storage, _, _, record, assets, upload = asset_setup(tmp_path)
    args = ("mixed", "custom", "r1", "native")
    assets.put(ALICE, *args, upload)
    path = tmp_path / record.assets[0].content_digest
    content = path.read_bytes()
    path.write_bytes(content[:-1] + b"x")
    with pytest.raises(LayerError, match="integrity"):
        assets.read(ALICE, *args)
    path.write_bytes(content)
    storage.revoke("mixed", "custom", "r1")
    with pytest.raises(LayerError, match="unavailable"):
        assets.read(ALICE, *args)
