# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline experiments rejected unless their repeated measurements show a speedup."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from geonemo.client.artifacts import KnowledgeArtifact

spec = importlib.util.spec_from_file_location(
    "gkb_benchmark", Path(__file__).with_name("benchmark-gkb.py")
)
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


def measure(operation, repeats=9):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": round(statistics.median(samples), 3),
        "samples_ms": [round(x, 3) for x in samples],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    artifact = fixtures.fixture(478)
    metadata = artifact.metadata
    encoded = json.dumps(metadata)
    assert json.loads(encoded) == copy.deepcopy(metadata)
    # Test replacing defensive metadata deep copies with cached JSON decoding.
    copies = {
        "deepcopy": measure(lambda: [copy.deepcopy(metadata) for _ in range(20)]),
        "cached_json_decode": measure(lambda: [json.loads(encoded) for _ in range(20)]),
    }
    # Test parallel parsing without adding processes or a runtime dependency.
    corpus = [artifact.markdown] * 20
    with ThreadPoolExecutor(max_workers=4) as pool:
        parsers = {
            "serial": measure(lambda: [KnowledgeArtifact.parse(value) for value in corpus], 7),
            "four_threads": measure(lambda: list(pool.map(KnowledgeArtifact.parse, corpus)), 7),
        }
    # Test caching a serialized compact response instead of immutable row models.
    from geonemo.client.gkb import GkbBrowseFreshness, GkbBrowsePage
    from geonemo.knowledge.gkb.browse import compact_row

    rows = tuple(compact_row(artifact) for _ in range(50))
    freshness = GkbBrowseFreshness(snapshot="test", complete=True, committed=50, indexed=50)
    page = GkbBrowsePage(rows=rows, freshness=freshness, access_path="postgres_projection")
    encoded_page = page.model_dump_json()
    assert GkbBrowsePage.model_validate_json(encoded_page) == page
    compact = {
        "immutable_rows": measure(
            lambda: [
                GkbBrowsePage(rows=rows, freshness=freshness, access_path="postgres_projection")
                for _ in range(1000)
            ]
        ),
        "cached_json_decode": measure(
            lambda: [GkbBrowsePage.model_validate_json(encoded_page) for _ in range(1000)]
        ),
    }
    result = {"metadata_copy": copies, "canonical_parse": parsers, "compact_response": compact}
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output)


if __name__ == "__main__":
    main()
