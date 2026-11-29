#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic qualification of an explicitly provisioned disposable Milvus instance.

Requires qualification-only PyMilvus and NumPy. This script never provisions a
server, changes a deployment, downloads a model or selects a GPU. Build mode
writes only a newly created collection whose name starts with geonemo_qualification_.
Recovery mode reads that collection after a separately controlled CPU-only restart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse


def qualify(args):
    import numpy as np
    from pymilvus import DataType, MilvusClient

    endpoint = urlparse(args.uri)
    if endpoint.hostname not in {"127.0.0.1", "localhost", "::1"} or endpoint.scheme != "http":
        raise ValueError("qualification requires an explicit loopback disposable endpoint")
    if not re.fullmatch(r"geonemo_qualification_[a-z0-9_]{1,48}", args.collection):
        raise ValueError("qualification collection prefix and bounded identifier required")
    values = np.random.default_rng(20).normal(size=(8192, args.dimension)).astype("float32")
    client = MilvusClient(uri=args.uri, timeout=30)
    started = time.monotonic()
    try:
        if args.mode == "build":
            if not args.allow_disposable_writes:
                raise ValueError("build requires --allow-disposable-writes")
            if client.has_collection(args.collection):
                raise ValueError("refusing to modify an existing qualification collection")
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("generation", DataType.VARCHAR, max_length=64)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=args.dimension)
            client.create_collection(
                args.collection, schema=schema, consistency_level="Strong"
            )
            for start in range(0, len(values), 512):
                client.insert(args.collection, [
                    {"id": i, "generation": "old" if i < 4096 else "new",
                     "vector": values[i].tolist()}
                    for i in range(start, start + 512)
                ])
            client.flush(args.collection)
            params = client.prepare_index_params()
            params.add_index(
                field_name="vector", index_type="AISAQ", metric_type="L2",
                params={"max_degree": 32, "search_list_size": 64, "inline_pq": 0,
                        "rearrange": args.rearrange, "num_entry_points": 16,
                        "disk_pq_code_budget_gb_ratio": 0.0},
            )
            client.create_index(args.collection, params, timeout=300)
        description = client.describe_index(args.collection, "vector")
        if description.get("index_type") != "AISAQ" or description.get("state") != "Finished":
            raise RuntimeError("AISAQ index is not finished")
        if int(description.get("indexed_rows", 0)) != len(values):
            raise RuntimeError("qualification vectors are not fully indexed")
        client.load_collection(args.collection, timeout=120)
        sample_ids = {1, 2, 100, 4096, 8191}
        stored = client.get(args.collection, ids=sorted(sample_ids), output_fields=["vector"])
        if {row["id"] for row in stored} != sample_ids or any(
            not np.array_equal(np.asarray(row["vector"], dtype="float32"), values[row["id"]])
            for row in stored
        ):
            raise RuntimeError("original vector values were not preserved")
        if args.mode == "build":
            client.delete(args.collection, ids=[0])
        queries, recalls = values[1:21], []
        results = client.search(
            args.collection, data=queries.tolist(), anns_field="vector", limit=10,
            filter='generation == "old"', output_fields=["generation"],
            search_params={"metric_type": "L2", "params": {
                "search_list_size": args.search_list_size, "beamwidth": 2}},
        )
        for query, hits in zip(queries, results, strict=True):
            exact = set((np.argsort(((values[1:4096] - query) ** 2).sum(axis=1))[:10] + 1).tolist())
            if any(hit["entity"]["generation"] != "old" or hit["id"] == 0 for hit in hits):
                raise RuntimeError("generation eligibility or persisted deletion was violated")
            recalls.append(len(exact & {hit["id"] for hit in hits}) / 10)
        if client.get(args.collection, ids=[0]):
            raise RuntimeError("deletion was not visible")
        recall = float(np.mean(recalls))
        report = {
            "mode": args.mode, "fixture": "synthetic; not scientific or scale acceptance",
            "server_version": client.get_server_version(), "index": description,
            "vectors": len(values), "dimension": args.dimension, "metric": "L2", "seed": 20,
            "input_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
            "queries": len(queries), "filtered_recall_at_10": recall,
            "search_list_size": args.search_list_size,
            "required_smoke_recall": 0.95, "delete_visible": True,
            "original_vector_preserved": True, "elapsed_seconds": time.monotonic() - started,
            # Index metadata alone cannot establish where construction ran.
            "gpu_build_evidence": "requires correlated external builder logs/device receipt",
            "status": "passed" if recall >= 0.95 else "failed",
        }
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        if report["status"] != "passed":
            raise RuntimeError("filtered recall is below the declared smoke threshold")
        print(json.dumps(report))
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "recover"])
    parser.add_argument("--uri", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dimension", type=int, choices=[32, 1024, 2048], default=32)
    parser.add_argument(
        "--search-list-size", type=int, choices=[128, 256, 512, 1024, 2048], default=128
    )
    parser.add_argument("--allow-disposable-writes", action="store_true")
    parser.add_argument("--rearrange", action=argparse.BooleanOptionalAction, default=False)
    qualify(parser.parse_args())


if __name__ == "__main__":
    main()
