# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register prepared Sentinel-2 L1B granules as catalog records, through the public API.

Reads the ``granules.json`` that ``prepare_l1b_ortho.py`` writes beside its index: the
public facts of each prepared granule (footprint, sensing time, detector), never a
private path. Each record carries ``l1b_granule``, which the on-demand ``l1b-ortho``
media routes pass to the ortho service. Ingestion is idempotent by record ID.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from geonemo.client import GeoNeMoClient
from geonemo.client.catalog import CatalogIngestRequest, CatalogRecordDraft

BATCH = 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("granules", type=Path, help="granules.json from prepare_l1b_ortho.py")
    parser.add_argument("--api", required=True, help="GeoNeMo server API origin")
    parser.add_argument("--collection", default="sentinel-2-l1b")
    parser.add_argument("--project", default="default")
    args = parser.parse_args()
    granules = json.loads(args.granules.read_text())
    records = [
        CatalogRecordDraft(
            id=name,
            text=f"Sentinel-2 L1B granule {name}, detector {facts['detector']}",
            metadata={
                "l1b_granule": name,
                "platform": "sentinel-2" + name[2].lower(),
                "sensor": "msi",
                "product": "S2MSI1B",
                "processing_level": "L1B",
                "detector": facts["detector"],
                "derived_products": ["l1b-ortho-surface-reflectance"],
            },
            geometry=facts["footprint"],
            acquired_at=datetime.fromisoformat(facts["sensing_time"].replace("Z", "+00:00")),
        )
        for name, facts in sorted(granules.items())
    ]
    with GeoNeMoClient(
        args.api, project_id=args.project, token=os.environ.get("GEONEMO_SERVICES_TOKEN")
    ) as gn:
        for start in range(0, len(records), BATCH):
            receipt = gn.catalog.ingest(
                CatalogIngestRequest(
                    collection=args.collection, records=tuple(records[start : start + BATCH])
                )
            )
            print(f"{receipt.persisted} of {receipt.accepted} records in {args.collection}")


if __name__ == "__main__":
    main()
