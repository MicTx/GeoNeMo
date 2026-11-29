#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate one complete ten-band Clay source before production activation."""

from __future__ import annotations

import argparse
import json

from geonemo.core.runtime import ServiceRuntime
from geonemo.packs.clay.preparation import center_grid, prepare_chip
from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef, VesselSensor
from geonemo.packs.sentinel.resolver import ManifestCollectionResolver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--record-id", required=True)
    args = parser.parse_args()
    runtime = ServiceRuntime.from_environment()
    try:
        manifest = ManifestCollectionResolver(runtime).resolve(
            VesselSensor.SENTINEL_2,
            CollectionRecordRef(collection=args.collection, record_id=args.record_id),
        )
        chip = prepare_chip(manifest, center_grid(manifest))
        assert chip.pixels.shape == (10, 256, 256)
        print(json.dumps({"status": "ready", "mutations": 0, "jobs_submitted": 0}))
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
