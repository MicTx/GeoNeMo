# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local read-only production snapshot and explicitly isolated canary import."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

SOURCE_QUERY = """
import json, sys
import psycopg
from psycopg.rows import dict_row
try:
    from geonemo.core.config import Settings
except ModuleNotFoundError:  # a live image from before the server split (#88)
    from geonemo_services.config import Settings
with psycopg.connect(Settings().resolve_catalog_database_url(), row_factory=dict_row) as conn:
    conn.execute("SET TRANSACTION READ ONLY")
    rows = conn.execute(
        "SELECT source_id AS id, metadata, ST_AsGeoJSON(footprint)::jsonb AS geometry, "
        "acquired_start AS acquired_at FROM catalog.image_records WHERE collection=%s "
        "AND (metadata->'_media_assets'->>'product_type' ILIKE '%%s2%%' "
        "OR metadata->'_media_assets'->>'product_type' ILIKE '%%sentinel-2%%') "
        "ORDER BY (metadata->'_media_assets'->>'total_byte_size')::numeric,source_id LIMIT %s",
        (sys.argv[1], int(sys.argv[2]))).fetchall()
    print(json.dumps({"collection": sys.argv[1], "records": rows}, default=str))
"""


def export(args):
    result = subprocess.run(
        [
            "docker",
            "exec",
            "-i",
            args.source_container,
            "python",
            "-c",
            SOURCE_QUERY,
            args.collection,
            str(args.limit),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    payload = json.loads(result.stdout)
    if len(payload["records"]) < 3:
        raise RuntimeError("production snapshot must contain at least three S2 records")
    encoded = json.dumps(payload, sort_keys=True).encode()
    with os.fdopen(
        os.open(args.snapshot, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as file:
        file.write(encoded)
    print(
        json.dumps(
            {
                "records": len(payload["records"]),
                "snapshot_sha256": hashlib.sha256(encoded).hexdigest(),
            }
        )
    )


def import_snapshot(args):
    import httpx

    from geonemo.client import CatalogRecordDraft, GeoNeMoClient
    from geonemo.client.catalog import CatalogIngestRequest

    target = urlsplit(args.target_api)
    if target.scheme != "http" or target.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("canary target must be loopback HTTP")
    if target.port != 18700:
        raise ValueError("canary target must use its isolated API port 18700")
    discovery = httpx.get(args.target_api + "/v1/console/discovery", timeout=30)
    discovery.raise_for_status()
    identity = discovery.json()
    if (
        identity.get("environment") != "isolated-development"
        or identity.get("server_identity") != "geonemo-87-canary"
    ):
        raise RuntimeError("target is not an isolated development service")
    # The dedicated port plus isolated identity is independent of any production target.
    raw = args.snapshot.read_bytes()
    payload = json.loads(raw)
    records = []
    for row in payload["records"]:
        metadata = {
            key: value
            for key, value in row["metadata"].items()
            if not key.startswith(("_collection_", "_embedding_"))
        }
        media = metadata.pop("_media_assets", None)
        if media is None:
            raise ValueError("snapshot record is missing authoritative private media manifest")
        records.append(
            CatalogRecordDraft(
                id=row["id"],
                metadata=metadata,
                media=media,
                geometry=row["geometry"],
                acquired_at=row["acquired_at"],
            )
        )
    request = CatalogIngestRequest(
        collection=payload["collection"], records=tuple(records)
    )
    with GeoNeMoClient(args.target_api, project_id=args.project_id, timeout=120) as client:
        receipt = client.catalog.ingest(
            request, idempotency_key="canary-snapshot:" + hashlib.sha256(raw).hexdigest()
        )
    print(json.dumps({"accepted": receipt.accepted, "collection": request.collection}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    source = subparsers.add_parser("export", help="read-only source snapshot to a new private file")
    source.add_argument("--source-container", default="geonemo-services-production-services-api-1")
    source.add_argument("--collection", required=True)
    source.add_argument("--limit", type=int, choices=range(3, 501), default=3)
    source.add_argument("--snapshot", type=Path, required=True)
    target = subparsers.add_parser("import", help="ingest the snapshot into isolated canary only")
    target.add_argument("--snapshot", type=Path, required=True)
    target.add_argument("--target-api", default="http://127.0.0.1:18700")
    target.add_argument("--project-id", default="collection-vessel-canary")
    args = parser.parse_args()
    export(args) if args.action == "export" else import_snapshot(args)


if __name__ == "__main__":
    main()
