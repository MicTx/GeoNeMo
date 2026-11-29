# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage exact production L2A products through the published media API for isolated tests.

Reads production only. Downloads every inventory member with size/hash verification;
exports an ingest request for a separate development collection. Credentials use the
ordinary client credential store or process environment, never this fixture file.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from geonemo.client import GeoNeMoClient
from geonemo.client.catalog import (
    CatalogIngestRequest,
    CatalogMediaAssetDraft,
    CatalogMediaManifestDraft,
    CatalogRecordDraft,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--record-id", action="append", required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-collection", default="clay-demo")
    args = parser.parse_args()
    if not 1 <= len(args.record_id) <= 3:
        parser.error("stage one through three exact records")
    root = args.media_root.resolve()
    records = []
    with GeoNeMoClient(
        args.source_url, timeout=300, token=os.environ.get("GEONEMO_SERVICES_TOKEN")
    ) as client:
        for record_id in args.record_id:
            record = client.catalog.get_record(args.collection, record_id)
            if record is None:
                raise RuntimeError("exact source record was not found")
            manifest = client.media.product_manifest(args.collection, record_id)
            if "_MSIL2A_" not in manifest.canonical_safe_name:
                raise ValueError("demo requires an L2A SAFE product")
            product_root = args.target_collection + "/" + manifest.canonical_safe_name
            assets = []
            for entry in manifest.files:
                destination = root / product_root / entry.safe_relative_path
                client.media.download_to(
                    args.collection,
                    record_id,
                    destination,
                    asset=entry.id,
                    expected_byte_size=entry.byte_size,
                    expected_sha256=entry.sha256,
                    expected_inventory_sha256=manifest.inventory_sha256,
                    expected_safe_relative_path=entry.safe_relative_path,
                )
                roles = (
                    ("download", "inspection")
                    if entry.role in {"measurement", "classification"}
                    else ("download",)
                )
                assets.append(
                    CatalogMediaAssetDraft(
                        id=entry.id,
                        label=Path(entry.safe_relative_path).name,
                        roles=roles,
                        relative_path=entry.safe_relative_path,
                        media_type=entry.media_type,
                        byte_size=entry.byte_size,
                        sha256=entry.sha256,
                        semantic_role=entry.role,
                        polarization=entry.polarization,
                        spectral_band=entry.spectral_band,
                        resolution_m=entry.resolution_m,
                    )
                )
            default = next(
                a.id for a in assets if a.spectral_band == "B02" and a.resolution_m == 10
            )
            media = CatalogMediaManifestDraft(
                contract_version=manifest.contract_version,
                product_root=product_root,
                assets=tuple(assets),
                default_inspection_asset_id=default,
                canonical_safe_name=manifest.canonical_safe_name,
                product_type=manifest.product_type,
                completeness=manifest.completeness,
                inventory_sha256=manifest.inventory_sha256,
                tree_sha256=manifest.tree_sha256,
                total_byte_size=manifest.total_byte_size,
            )
            metadata = {
                k: v
                for k, v in record.metadata.items()
                if not k.startswith("_") and k != "vector_status"
            }
            metadata["fixture_source_collection"] = args.collection
            records.append(
                CatalogRecordDraft(
                    id=record.id,
                    metadata=metadata,
                    geometry=record.geometry,
                    acquired_at=record.acquired_at,
                    media=media,
                )
            )
            print(
                json.dumps(
                    {
                        "record_id": record.id,
                        "files": len(assets),
                        "inventory_sha256": manifest.inventory_sha256,
                    }
                ),
                flush=True,
            )
    request = CatalogIngestRequest(
        collection=args.target_collection, records=tuple(records)
    )
    args.output.write_text(request.model_dump_json())


if __name__ == "__main__":
    main()
