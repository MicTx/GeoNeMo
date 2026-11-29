# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seed a checksum-bound complete SAFE fixture for isolated-development canaries."""

from __future__ import annotations

import hashlib
import json
import os
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

PROJECT = "product-api-canary"
COLLECTION = "product-api-canary"
RECORD_ID = "s1-complete-safe-001"
SAFE_NAME = "S1A_IW_GRDH_1SDV_20260813T142351_20260813T142420_012345_ABCDEF_0001.SAFE"


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set explicitly")
    return value


def _tiff(value: int) -> bytes:
    output = BytesIO()
    Image.new("I;16", (512, 512), value).save(output, format="TIFF", compression="raw")
    return output.getvalue()


FILES: dict[str, bytes] = {
    "manifest.safe": b"<xfdu:XFDU xmlns:xfdu='urn:ccsds:schema:xfdu:1'/>\n",
    "measurement/s1a-iw-grd-vv-canary.tiff": _tiff(1),
    "measurement/s1a-iw-grd-vh-canary.tiff": _tiff(2),
    "annotation/s1a-iw-grd-vv-canary.xml": b"<product polarization='VV'/>\n",
    "annotation/s1a-iw-grd-vh-canary.xml": b"<product polarization='VH'/>\n",
    "annotation/calibration/calibration-s1a-iw-grd-vv-canary.xml": (
        b"<calibration polarization='VV'/>\n"
    ),
    "annotation/calibration/calibration-s1a-iw-grd-vh-canary.xml": (
        b"<calibration polarization='VH'/>\n"
    ),
    "annotation/calibration/noise-s1a-iw-grd-vv-canary.xml": b"<noise polarization='VV'/>\n",
    "annotation/calibration/noise-s1a-iw-grd-vh-canary.xml": b"<noise polarization='VH'/>\n",
}


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _asset(path: str, *, role: str, polarization: str | None = None) -> dict:
    asset_id = path.replace("/", "-").replace(".", "-")
    roles = ["download"]
    media_type = "application/xml"
    if role == "measurement":
        roles.insert(0, "inspection")
        media_type = "image/tiff"
    result = {
        "id": asset_id,
        "label": path.rsplit("/", 1)[-1],
        "roles": roles,
        "relative_path": path,
        "semantic_role": role,
        "media_type": media_type,
        "byte_size": len(FILES[path]),
        "sha256": _sha256(FILES[path]),
    }
    if polarization is not None:
        result["polarization"] = polarization
    return result


def _assets() -> list[dict]:
    return [
        _asset("manifest.safe", role="manifest"),
        _asset("measurement/s1a-iw-grd-vv-canary.tiff", role="measurement", polarization="VV"),
        _asset("measurement/s1a-iw-grd-vh-canary.tiff", role="measurement", polarization="VH"),
        _asset("annotation/s1a-iw-grd-vv-canary.xml", role="annotation", polarization="VV"),
        _asset("annotation/s1a-iw-grd-vh-canary.xml", role="annotation", polarization="VH"),
        _asset(
            "annotation/calibration/calibration-s1a-iw-grd-vv-canary.xml",
            role="calibration",
            polarization="VV",
        ),
        _asset(
            "annotation/calibration/calibration-s1a-iw-grd-vh-canary.xml",
            role="calibration",
            polarization="VH",
        ),
        _asset(
            "annotation/calibration/noise-s1a-iw-grd-vv-canary.xml",
            role="noise",
            polarization="VV",
        ),
        _asset(
            "annotation/calibration/noise-s1a-iw-grd-vh-canary.xml",
            role="noise",
            polarization="VH",
        ),
    ]


def main() -> None:
    api = _required_env("GEONEMO_PRODUCT_API_URL").rstrip("/")
    root = Path(_required_env("GEONEMO_PRODUCT_MEDIA_ROOT"))
    discovery = httpx.get(f"{api}/v1/console/discovery", timeout=30)
    discovery.raise_for_status()
    identity = discovery.json()
    if identity.get("environment") != "isolated-development":
        raise RuntimeError("refusing to seed a service that is not isolated-development")

    product = root / "sentinel-canary" / SAFE_NAME
    if product.exists() and any(product.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty fixture tree: {product}")
    for relative_path, content in FILES.items():
        target = product / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    assets = _assets()
    receipt_files = [
        {"path": path, "bytes": len(FILES[path]), "sha256": _sha256(FILES[path])}
        for path in sorted(FILES)
    ]
    # The synthetic canary has no provider inventory, so both receipt identities use
    # the collector's canonical JSON digest over its complete checksummed file list.
    inventory = _canonical_sha256(receipt_files)
    tree = _canonical_sha256(receipt_files)
    response = httpx.post(
        f"{api}/v1/catalog/ingest",
        headers={
            "X-GeoNemo-Project-ID": PROJECT,
            "Idempotency-Key": "product-api-canary-v2",
        },
        json={
            "collection": COLLECTION,
            "records": [
                {
                    "id": RECORD_ID,
                    "text": "Deterministic complete Sentinel-1 SAFE API canary.",
                    "acquired_at": "2026-08-13T14:23:51Z",
                    "media": {
                        "contract_version": "2.1",
                        "product_root": f"sentinel-canary/{SAFE_NAME}",
                        "assets": assets,
                        "default_inspection_asset_id": (
                            "measurement-s1a-iw-grd-vv-canary-tiff"
                        ),
                        "canonical_safe_name": SAFE_NAME,
                        "product_type": "Sentinel-1 GRD",
                        "completeness": "complete-safe",
                        "inventory_sha256": inventory,
                        "tree_sha256": tree,
                        "total_byte_size": sum(len(content) for content in FILES.values()),
                    },
                }
            ],
        },
        timeout=30,
    )
    response.raise_for_status()
    print(json.dumps(response.json(), sort_keys=True))


if __name__ == "__main__":
    main()
