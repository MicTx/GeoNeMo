#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only preflight for explicitly selected S1 and S2 catalog records."""

from __future__ import annotations

import argparse
import json

from geonemo.core.runtime import ServiceRuntime
from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef
from geonemo.packs.maritime.vessel_detection.preflight import preflight_representative_products


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate representative S1/S2 complete-safe manifests and asset checksums; "
            "does not create runs or submit jobs."
        )
    )
    parser.add_argument("--s1-collection")
    parser.add_argument("--s1-record-id")
    parser.add_argument("--s2-collection")
    parser.add_argument("--s2-record-id")
    args = parser.parse_args()
    if bool(args.s1_collection) != bool(args.s1_record_id):
        parser.error("S1 collection and record ID must be provided together")
    if bool(args.s2_collection) != bool(args.s2_record_id):
        parser.error("S2 collection and record ID must be provided together")
    if not args.s1_record_id and not args.s2_record_id:
        parser.error("at least one sensor-specific representative record is required")
    runtime = ServiceRuntime.from_environment()
    try:
        result = preflight_representative_products(
            runtime,
            sentinel1=(
                CollectionRecordRef(collection=args.s1_collection, record_id=args.s1_record_id)
                if args.s1_record_id
                else None
            ),
            sentinel2=(
                CollectionRecordRef(collection=args.s2_collection, record_id=args.s2_record_id)
                if args.s2_record_id
                else None
            ),
        )
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
