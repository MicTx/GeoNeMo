# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify media-contract 2.1 against an isolated development service."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import httpx

from geonemo.client import GeoNeMoClient

PROJECT = "product-api-canary"
COLLECTION = "product-api-canary"
RECORD_ID = "s1-complete-safe-001"


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set explicitly")
    return value


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> None:
    api = _required_env("GEONEMO_PRODUCT_API_URL").rstrip("/")
    response_limit = int(_required_env("GEONEMO_CANARY_RESPONSE_LIMIT_BYTES"))
    console = httpx.get(f"{api}/v1/console/discovery", timeout=30)
    console.raise_for_status()
    assert console.json()["environment"] == "isolated-development"

    with GeoNeMoClient(api, project_id=PROJECT, timeout=30) as client:
        discovery = client.discover()
        media = next(item for item in discovery.capabilities if item.name == "media")
        assert "/v1/media/records/{collection}/{record_id}/product-manifest" in media.routes

        first = client.media.product_manifest_page(COLLECTION, RECORD_ID, limit=2)
        assert len(first.files) == 2
        assert first.next_cursor is not None
        manifest = client.media.product_manifest(COLLECTION, RECORD_ID, page_size=2)
        assert manifest.contract_version == "2.1"
        assert manifest.completeness == "complete-safe"
        assert manifest.total_files == 9
        assert tuple(file.safe_relative_path for file in manifest.files) == tuple(
            sorted(
                (file.safe_relative_path for file in manifest.files),
                key=lambda path: (path.casefold(), path),
            )
        )
        receipt_files = [
            {"path": file.safe_relative_path, "bytes": file.byte_size, "sha256": file.sha256}
            for file in manifest.files
        ]
        canonical_inventory = _canonical_sha256(receipt_files)
        assert manifest.tree_sha256 == canonical_inventory
        assert manifest.inventory_sha256 == canonical_inventory

        manifest_file = next(
            file for file in manifest.files if file.safe_relative_path == "manifest.safe"
        )
        measurement = next(file for file in manifest.files if file.role == "measurement")
        inspection = client.media.inspect(COLLECTION, RECORD_ID, asset=measurement.id)
        assert inspection.selected_asset_id == measurement.id
        assert inspection.format == "GTiff"
        assert inspection.width == 512 and inspection.height == 512
        assert measurement.byte_size > response_limit

        full = httpx.get(
            f"{api}/v1/media/records/{COLLECTION}/{RECORD_ID}/download",
            params={"asset": measurement.id},
            headers={"X-GeoNemo-Project-ID": PROJECT},
            timeout=30,
        )
        assert full.status_code == 413
        bounded = httpx.get(
            f"{api}/v1/media/records/{COLLECTION}/{RECORD_ID}/download",
            params={"asset": measurement.id},
            headers={
                "X-GeoNemo-Project-ID": PROJECT,
                "Range": f"bytes=0-{response_limit - 1}",
            },
            timeout=30,
        )
        bounded.raise_for_status()
        assert bounded.status_code == 206
        assert len(bounded.content) == response_limit
        assert bounded.headers["content-range"] == (
            f"bytes 0-{response_limit - 1}/{measurement.byte_size}"
        )

        support_range = httpx.get(
            f"{api}/v1/media/records/{COLLECTION}/{RECORD_ID}/download",
            params={"asset": manifest_file.id},
            headers={"X-GeoNemo-Project-ID": PROJECT, "Range": "bytes=0-7"},
            timeout=30,
        )
        support_range.raise_for_status()
        assert support_range.status_code == 206
        assert support_range.content == b"<xfdu:XF"
        assert support_range.headers["etag"] == f'"{manifest_file.sha256}"'
        assert support_range.headers["content-type"].startswith("application/xml")
        assert support_range.headers["x-geonemo-asset-sha256"] == manifest_file.sha256
        assert (
            support_range.headers["x-geonemo-safe-inventory-sha256"]
            == manifest.inventory_sha256
        )
        assert support_range.headers["x-geonemo-safe-relative-path"] == "manifest.safe"

        support_inspection = httpx.get(
            f"{api}/v1/media/records/{COLLECTION}/{RECORD_ID}/inspect",
            params={"asset": manifest_file.id},
            headers={"X-GeoNemo-Project-ID": PROJECT},
            timeout=30,
        )
        assert support_inspection.status_code == 404

        with tempfile.TemporaryDirectory(prefix="geonemo-product-api-") as temp_dir:
            destination = Path(temp_dir) / "manifest.safe"
            partial = destination.with_name("manifest.safe.part")
            partial.write_bytes(b"<xfdu")
            result = client.media.download_to(
                COLLECTION,
                RECORD_ID,
                destination,
                asset=manifest_file.id,
                expected_byte_size=manifest_file.byte_size,
                expected_sha256=manifest_file.sha256,
                expected_inventory_sha256=manifest.inventory_sha256,
                expected_safe_relative_path=manifest_file.safe_relative_path,
                range_size=9,
            )
            assert result.resumed_from == 5
            assert destination.read_bytes().startswith(b"<xfdu:XFDU")
            assert not partial.exists()

    print(
        json.dumps(
            {
                "api": api,
                "contract_version": manifest.contract_version,
                "inventory_sha256": manifest.inventory_sha256,
                "record_id": RECORD_ID,
                "total_files": manifest.total_files,
                "verified": True,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
