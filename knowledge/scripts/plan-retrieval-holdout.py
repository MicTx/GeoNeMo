#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze disjoint engineering-query partitions from explicit source/geographic provenance.

This offline planner reads metadata only. It neither generates queries/labels nor
certifies model-training exclusion, exposure history or scientific relevance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

MAX_BYTES = 4 * 1024 * 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _identifiers(values):
    if (
        not isinstance(values, list)
        or not values
        or len(values) > 256
        or any(not isinstance(value, str) or not 0 < len(value) <= 1024 for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("invalid provenance identifiers")
    return sorted(values)


def plan(document):
    """Connected query groups cannot cross partitions, including mixture contributors."""
    for key in ("source_manifest_sha256", "exposure_log_sha256"):
        if not isinstance(document.get(key), str) or not re.fullmatch(
            r"[0-9a-f]{64}", document[key]
        ):
            raise ValueError("immutable source and exposure-log SHA256 pins are required")
    seed = document.get("seed")
    if not isinstance(seed, str) or not 0 < len(seed) <= 256:
        raise ValueError("a frozen nonempty seed is required")
    queries = document.get("queries")
    if not isinstance(queries, list) or not 3 <= len(queries) <= 10000:
        raise ValueError("provide between three and 10000 query provenance records")
    identifiers, owners, parents, records = set(), {}, {}, {}

    def find(value):
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    for row in queries:
        identifier = row.get("id")
        if (
            not isinstance(identifier, str)
            or not 0 < len(identifier) <= 256
            or identifier in identifiers
        ):
            raise ValueError("query IDs must be bounded and unique")
        if type(row.get("previously_exposed")) is not bool:
            raise ValueError("every query must explicitly declare prior exposure")
        identifiers.add(identifier)
        parents[identifier] = identifier
        tokens = [
            (kind, value)
            for kind in ("source_fragments", "geographic_groups")
            for value in _identifiers(row.get(kind))
        ]
        records[identifier] = tokens
        for token in tokens:
            if token in owners:
                left, right = find(identifier), find(owners[token])
                parents[max(left, right)] = min(left, right)
            else:
                owners[token] = identifier
    groups = {}
    for row in queries:
        groups.setdefault(find(row["id"]), []).append(row)
    partitions = {"train": [], "dev": [], "eval": []}
    exposed_groups = 0
    for members in groups.values():
        group_tokens = sorted({token for row in members for token in records[row["id"]]})
        # Stable under input ordering and the addition of unrelated groups. Membership
        # changes remain visible through the frozen plan digest.
        digest = hashlib.sha256(canonical([seed, group_tokens]).encode()).hexdigest()
        bucket = int(digest[:16], 16) % 100
        partition = "train" if bucket < 60 else "dev" if bucket < 80 else "eval"
        if any(row["previously_exposed"] for row in members):
            partition = "dev"
            exposed_groups += 1
        partitions[partition].extend(row["id"] for row in members)
    for values in partitions.values():
        values.sort()
    result = {
        "kind": "engineering_query_partition_plan",
        "source_manifest_sha256": document["source_manifest_sha256"],
        "exposure_log_sha256": document["exposure_log_sha256"],
        "input_metadata_sha256": hashlib.sha256(canonical(document).encode()).hexdigest(),
        "seed": seed,
        "partitions": partitions,
        "connected_groups": len(groups),
        "previously_exposed_groups_forced_to_dev": exposed_groups,
        "ready_for_new_evaluation": bool(partitions["eval"]),
        "model_training_exclusion": "unknown",
        "scientific_relevance_labels": "not_created",
        "partition_meaning": "query-development roles; train does not mean model training",
        "scope": "disjointness follows supplied fragment/geographic provenance only",
    }
    result["plan_sha256"] = hashlib.sha256(canonical(result).encode()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.metadata.open("rb") as source:
        raw = source.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("provenance metadata exceeds byte budget")
    result = plan(json.loads(raw))
    # Refuse to replace an existing frozen plan accidentally.
    with args.output.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "plan_sha256": result["plan_sha256"],
                "ready_for_new_evaluation": result["ready_for_new_evaluation"],
            }
        )
    )


if __name__ == "__main__":
    main()
