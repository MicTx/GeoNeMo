# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import hashlib
from types import SimpleNamespace

import pytest
from starlette.responses import StreamingResponse

from geonemo.client.media import _record_path_id
from geonemo.packs.maritime.gkb.ship_media import stage_media
from geonemo.packs.maritime.vessel_detection.visual_report import VesselVisualReportError
from test_ship_findings import extension


def setup_media(monkeypatch, *, mutation=None, sensor="sentinel-2", method="affine_crs"):
    source = extension(0)["source"]
    content = b"verified source bytes"
    sha = hashlib.sha256(content).hexdigest()
    files = [
        {
            "id": band,
            "spectral_band": band,
            "resolution_m": 10,
            "role": "measurement",
            "byte_size": len(content),
            "sha256": sha,
            "media_type": "image/tiff",
        }
        for band in ("B04", "B03", "B02")
    ]
    if sensor == "sentinel-1":
        source["product_type"] = "S1_GRD"
        source["canonical_product_name"] = "S1_TEST.SAFE"
        files = [
            {
                "id": "vv",
                "polarization": "VV",
                "role": "measurement",
                "byte_size": len(content),
                "sha256": sha,
                "media_type": "image/tiff",
            },
            {
                "id": "annotation",
                "polarization": "VV",
                "role": "annotation",
                "byte_size": len(content),
                "sha256": sha,
                "media_type": "application/xml",
            },
        ]
    if mutation == "duplicate":
        files.append(copy.deepcopy(files[0]))
    if mutation == "resolution":
        files[0]["resolution_m"] = 20
    if mutation == "semantic":
        files[0]["role"] = "source"
    metadata = {
        "collection": source["collection"],
        "record_id": source["record_id"],
        "canonical_safe_name": source["canonical_product_name"],
        "product_type": source["product_type"],
        "inventory_sha256": source["inventory_sha256"],
        "tree_sha256": source["tree_sha256"],
        "total_files": len(files),
        "total_byte_size": sum(item["byte_size"] for item in files),
        "contract_version": "2.1",
    }
    calls = []

    def manifest(runtime, collection, record, *, limit, cursor):
        assert record == _record_path_id(source["record_id"])
        calls.append(("manifest", cursor))
        offset = int(cursor or 0)
        page = {
            **metadata,
            "files": files[offset : offset + 1],
            "next_cursor": str(offset + 1) if offset + 1 < len(files) else None,
        }
        if mutation == "changed" and offset:
            page["inventory_sha256"] = "f" * 64
        return SimpleNamespace(model_dump=lambda **kwargs: page)

    def inspect(runtime, collection, record, *, asset):
        calls.append(("inspect", asset))
        value = {
            "collection": collection,
            "record_id": source["record_id"],
            "selected_asset_id": asset,
            "byte_size": len(content),
            "georeferencing": {"method": method},
            "width": 2,
            "height": 2,
        }
        if mutation == "inspection":
            value["selected_asset_id"] = "wrong"
        return SimpleNamespace(model_dump=lambda **kwargs: value)

    def download(runtime, collection, record, *, range_header, asset):
        calls.append(("download", asset))
        begin, end = map(int, range_header[6:].split("-"))
        chunk = content[begin : end + 1]
        if mutation == "partial":
            chunk = chunk[:-1]
        if mutation == "checksum":
            chunk = b"x" * len(chunk)
        headers = {
            "X-GeoNemo-Media-Role": "source" if mutation == "http_role" else "manifest",
            "X-GeoNemo-Media-Asset": asset,
            "X-GeoNemo-Asset-SHA256": sha,
            "X-GeoNemo-SAFE-Inventory-SHA256": source["inventory_sha256"],
            "Content-Range": f"bytes {begin}-{end}/{len(content)}",
            "Content-Length": str(end - begin + 1),
        }
        return StreamingResponse(iter([chunk]), status_code=206, headers=headers)

    monkeypatch.setattr(
        "geonemo.packs.maritime.gkb.ship_media.media_capability",
        lambda runtime: {"name": "media", "available": True, "contract_version": "2.0"},
    )
    monkeypatch.setattr("geonemo.packs.maritime.gkb.ship_media.product_manifest_page", manifest)
    monkeypatch.setattr("geonemo.packs.maritime.gkb.ship_media.inspect_media", inspect)
    monkeypatch.setattr("geonemo.packs.maritime.gkb.ship_media.download_media", download)
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            vessel_report_timeout_seconds=10,
            vessel_report_max_source_bytes=1000,
            vessel_report_max_source_pixels=1000,
            max_manifest_media_download_bytes=8,
        )
    )
    return runtime, source, calls, content


def test_exact_media_encoding_pagination_ranges_and_role_receipts(tmp_path, monkeypatch):
    runtime, source, calls, content = setup_media(monkeypatch)
    bands, receipts = stage_media(runtime, source, tmp_path)
    assert len([call for call in calls if call[0] == "manifest"]) == 3
    assert len(receipts["manifest"]["page_sha256"]) == 3
    for band in bands:
        assert (tmp_path / band["file"]).read_bytes() == content
        assert band["media_role"] == "source"
    assert all(
        row["http_role"] == "manifest" and row["semantic_role"] == "measurement"
        for row in receipts["downloads"]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "resolution",
        "semantic",
        "changed",
        "inspection",
        "http_role",
        "partial",
        "checksum",
    ],
)
def test_media_failures_leave_visualization_incomplete(tmp_path, monkeypatch, mutation):
    runtime, source, calls, content = setup_media(monkeypatch, mutation=mutation)
    with pytest.raises(VesselVisualReportError):
        stage_media(runtime, source, tmp_path)


@pytest.mark.parametrize("method", ["affine_crs", "embedded_gcps", "safe_annotation_gcps"])
def test_saved_s1_stages_exact_vv_annotation_and_verifies_receipts(tmp_path, monkeypatch, method):
    runtime, source, calls, content = setup_media(monkeypatch, sensor="sentinel-1", method=method)
    bands, receipts = stage_media(runtime, source, tmp_path, sensor="sentinel-1")
    assert len(bands) == 1 and bands[0]["band"] == "VV"
    assert bands[0]["georeferencing_method"] == method
    assert (tmp_path / bands[0]["file"]).read_bytes() == content
    assert (tmp_path / bands[0]["annotation"]["file"]).read_bytes() == content
    assert [row["semantic_role"] for row in receipts["downloads"]] == ["measurement", "annotation"]
    assert all(row["polarization"] == "VV" for row in receipts["downloads"])
    assert len(receipts["inspection"]) == 2
    assert receipts["inspection"][1]["receipt_source"] == "manifest"
    assert len(receipts["manifest"]["page_sha256"]) == 2
