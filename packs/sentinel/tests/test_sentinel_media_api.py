# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sentinel-1 annotation georeferencing and SAFE product manifests through the media API.

Moved from core/tests/test_api_contract.py, whose service fixture and complete SAFE product
they use: the Sentinel pack provides the annotation reader, the product-manifest route and
the SAFE provenance headers.
"""

from __future__ import annotations

import pytest

from geonemo.knowledge.spatial_catalog.base import SpatialRecord
from test_api_contract import complete_safe_product
from test_api_contract import service_clients as service_clients


def test_s1_annotation_georeferencing_pixel_and_bounded_window(service_clients) -> None:
    numpy = pytest.importorskip("numpy")
    rasterio = pytest.importorskip("rasterio")
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    media_root = runtime.settings.media_roots[0]
    product = media_root / "sentinel" / "s1-product.SAFE"
    (product / "measurement").mkdir(parents=True)
    (product / "annotation").mkdir()
    measurement = product / "measurement" / "s1a-iw-grd-vv-example.tiff"
    with rasterio.open(
        measurement,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="uint16",
    ) as dataset:
        dataset.write(numpy.arange(100, dtype=numpy.uint16).reshape(1, 10, 10))
    annotation = product / "annotation" / "s1a-iw-grd-vv-example.xml"
    annotation.write_text(
        """<product><imageAnnotation><imageInformation>
        <numberOfSamples>10</numberOfSamples><numberOfLines>10</numberOfLines>
        </imageInformation></imageAnnotation><geolocationGrid>
        <geolocationGridPointList count="4">
        <geolocationGridPoint><line>0</line><pixel>0</pixel><latitude>40</latitude><longitude>-120</longitude></geolocationGridPoint>
        <geolocationGridPoint><line>0</line><pixel>9</pixel><latitude>40</latitude><longitude>-119</longitude></geolocationGridPoint>
        <geolocationGridPoint><line>9</line><pixel>0</pixel><latitude>39</latitude><longitude>-120</longitude></geolocationGridPoint>
        <geolocationGridPoint><line>9</line><pixel>9</pixel><latitude>39</latitude><longitude>-119</longitude></geolocationGridPoint>
        </geolocationGridPointList></geolocationGrid></product>""",
        encoding="utf-8",
    )
    unsupported_annotation = product / "annotation" / "unsupported.xml"
    unsupported_annotation.write_text("not XML", encoding="utf-8")
    manifest = {
        "contract_version": "2.0",
        "product_root": "sentinel/s1-product.SAFE",
        "assets": [
            {
                "id": "vv",
                "label": "VV polarization",
                "roles": ["inspection"],
                "relative_path": "measurement/s1a-iw-grd-vv-example.tiff",
                "media_type": "image/tiff",
                "byte_size": measurement.stat().st_size,
                "polarization": "VV",
                "georeferencing_required": True,
                "georeferencing_annotation_path": ("annotation/s1a-iw-grd-vv-example.xml"),
            }
        ],
        "default_inspection_asset_id": "vv",
    }
    runtime.settings.media_gateway_enabled = True
    unsupported_manifest = {
        **manifest,
        "assets": [
            {
                **manifest["assets"][0],
                "id": "unsupported",
                "georeferencing_annotation_path": "annotation/unsupported.xml",
            }
        ],
        "default_inspection_asset_id": "unsupported",
    }
    runtime.spatial_catalog.upsert_many(
        [
            SpatialRecord(
                source_id="s1-product",
                collection="imagery",
                payload={"source_id": "s1-product", "_media_assets": manifest},
            ),
            SpatialRecord(
                source_id="s1-unsupported",
                collection="imagery",
                payload={
                    "source_id": "s1-unsupported",
                    "_media_assets": unsupported_manifest,
                },
            ),
        ]
    )

    inspection = http_client.get(
        "/v1/media/records/imagery/s1-product/inspect", params={"asset": "vv"}
    )
    assert inspection.status_code == 200
    assert inspection.json()["georeferencing"] == {
        "status": "supported",
        "method": "safe_annotation_gcps",
        "crs": "EPSG:4326",
        "reason": None,
    }
    pixel = http_client.get(
        "/v1/media/records/imagery/s1-product/pixel",
        params={"asset": "vv", "x": 4, "y": 4},
    )
    assert pixel.status_code == 200
    assert pixel.json()["lonlat"] == pytest.approx([-119.5, 39.5], abs=0.06)
    window = http_client.get(
        "/v1/media/records/imagery/s1-product/georeferenced-window",
        params={
            "asset": "vv",
            "x": 0,
            "y": 0,
            "width": 10,
            "height": 10,
            "output_width": 10,
            "output_height": 10,
        },
    )
    assert window.status_code == 200
    assert window.headers["content-type"] == "image/tiff"
    assert window.headers["x-geonemo-media-asset"] == "vv"
    assert window.headers["x-geonemo-media-georeferencing"] == "safe_annotation_gcps"
    with rasterio.io.MemoryFile(window.content) as memory, memory.open() as output:
        assert output.crs == rasterio.crs.CRS.from_epsg(4326)
        assert output.transform != rasterio.transform.Affine.identity()
    unsupported = http_client.get(
        "/v1/media/records/imagery/s1-unsupported/pixel",
        params={"asset": "unsupported", "x": 0, "y": 0},
    )
    assert unsupported.status_code == 422
    assert "unusable" in unsupported.json()["detail"]


def test_product_manifest_pages_and_safe_headers(service_clients) -> None:
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    runtime.settings.media_gateway_enabled = True
    inventory = "ab" * 32
    complete_safe_product(runtime, inventory)
    manifest = "/v1/media/records/imagery/complete-product/product-manifest"

    first = http_client.get(manifest, params={"limit": 1})
    assert first.status_code == 200
    assert first.json()["contract_version"] == "2.1"
    assert first.json()["total_files"] == 10
    second = http_client.get(manifest, params={"limit": 20, "cursor": first.json()["next_cursor"]})
    all_paths = [
        item["safe_relative_path"] for item in first.json()["files"] + second.json()["files"]
    ]
    assert all_paths == sorted(all_paths, key=lambda path: (path.casefold(), path))
    assert second.json()["next_cursor"] is None
    assert http_client.get(manifest, params={"cursor": "invalid"}).status_code == 422

    download = http_client.get(
        "/v1/media/records/imagery/complete-product/download",
        params={"asset": "annotation-vv"},
        headers={"Range": "bytes=0-4"},
    )
    assert download.status_code == 206
    assert download.headers["x-geonemo-safe-inventory-sha256"] == inventory
    assert download.headers["x-geonemo-safe-relative-path"] == "annotation/scene-vv.xml"
