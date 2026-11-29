# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline GKB latency, payload, and parse-count measurements in a temporary corpus."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from geonemo.client.artifacts import ArtifactDraft, KnowledgeArtifact, Source
from geonemo.client.gkb import GkbBrowseRequest
from geonemo.knowledge.gkb.browse import GkbBrowser, compact_row
from geonemo.knowledge.gkb.query import ArtifactQuery, FilesystemArtifactQuery
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository, LooseFile
from geonemo.packs.maritime.client.ship import DETECTION, digest


def fixture(candidates: int) -> KnowledgeArtifact:
    extensions = {}
    if candidates:
        detection = {
            "service_result_schema": "vessel-detection-result/v1",
            "run_id": "synthetic",
            "sensor": "sentinel-2",
            "source": {
                "collection": "synthetic",
                "record_id": "synthetic:scene",
                "product_type": "S2MSI2A",
                "canonical_product_name": "S2_TEST.SAFE",
                "inventory_sha256": "1" * 64,
                "tree_sha256": "2" * 64,
            },
            "detections": [
                {
                    "id": f"candidate-{index}",
                    "classification": "vessel_candidate",
                    "geometry": {"type": "Point", "coordinates": [4.1, 51.1]},
                    "confidence": 0.8,
                    "calibrated": False,
                    "score_type": "detector_score",
                }
                for index in range(candidates)
            ],
            "total": candidates,
            "limitations": [],
            "provenance": {
                "service_version": "1",
                "tool_version": "1",
                "preprocessing_profile": "synthetic",
                "model": "synthetic",
                "model_revision": "1",
                "checkpoint_sha256": "3" * 64,
                "worker_image": "synthetic",
            },
            "completed_at": "2026-10-01T20:00:00Z",
            "page_digests": ["4" * 64],
        }
        aggregate = {
            key: value
            for key, value in detection.items()
            if key not in {"service_result_schema", "page_digests"}
        }
        detection["analysis_digest"] = digest(
            {**aggregate, "schema_version": detection["service_result_schema"]}
        )
        extensions[DETECTION] = detection
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id="gkb_benchmark",
            project_id="benchmark",
            kind="observation",
            title="Synthetic performance finding",
            summary="Uncalibrated synthetic candidates" if candidates else "Synthetic finding",
            source=Source("benchmark", "1"),
            created_at=datetime(2026, 10, 1, tzinfo=UTC),
            confidence=0.8,
            finding="Synthetic offline evidence.",
            extensions=extensions,
        )
    )


def measure(operation, repeats: int, *, prepare=None) -> dict:
    durations, counts = [], []
    parser = KnowledgeArtifact.parse.__func__
    result = None
    for _ in range(repeats):
        if prepare:
            prepare()
        calls = 0

        def counted(cls, markdown):
            nonlocal calls
            calls += 1
            return parser(cls, markdown)

        with patch.object(KnowledgeArtifact, "parse", classmethod(counted)):
            start = time.perf_counter()
            result = operation()
            durations.append(time.perf_counter() - start)
        counts.append(calls)
    serialized = json.dumps(result, default=str).encode()
    return {
        "median_ms": round(statistics.median(durations) * 1000, 3),
        "samples_ms": [round(duration * 1000, 3) for duration in durations],
        "parse_counts": counts,
        "response_bytes": len(serialized),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=50)
    parser.add_argument("--candidates", type=int, default=478)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--mixed", action="store_true", help="One large Ship finding per twenty records"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.records < 1 or args.repeats < 1 or args.candidates < 0:
        parser.error("records/repeats must be positive and candidates nonnegative")
    artifact = fixture(args.candidates)
    ordinary = fixture(0)
    with tempfile.TemporaryDirectory(prefix="gkb-benchmark-") as temporary:
        root = Path(temporary)
        journal = root / "projects/benchmark/journal/2026/10/01/00/00"
        journal.mkdir(parents=True)
        for index in range(args.records):
            identifier = f"gkb_perf_{index:06d}"
            (journal / f"{identifier}.md").write_text(
                (ordinary if args.mixed and index % 20 else artifact).markdown.replace(
                    "gkb_benchmark", identifier
                ),
                encoding="utf-8",
            )
        repository = FilesystemKnowledgeRepository(root, initialize=False)
        browser = GkbBrowser(repository)
        request = GkbBrowseRequest(limit=50)
        browser.page(request)  # Warm discovery setup stays outside measured requests.
        compact_payload = [
            compact_row(
                repository._read_locator(LooseFile(journal / f"gkb_perf_{index:06d}.md"))
            ).model_dump(mode="json")
            for index in range(min(50, args.records))
        ]
        first = browser.page(GkbBrowseRequest(limit=5))
        second_request = GkbBrowseRequest(limit=5, cursor=first.next_cursor)
        result = {
            "records": args.records,
            "candidates_per_record": args.candidates,
            "mixed": args.mixed,
            "parse": measure(lambda: KnowledgeArtifact.parse(artifact.markdown).metadata, 5),
            "projects": measure(
                lambda: sorted(
                    {
                        a.metadata["project_id"]
                        for a in FilesystemKnowledgeRepository(
                            root, initialize=False
                        ).iter_artifacts()
                    }
                ),
                args.repeats,
            ),
            "compact_50_row_payload": measure(lambda: compact_payload, args.repeats),
            "compact_later_page": measure(
                lambda: browser.page(second_request).model_dump(mode="json"),
                args.repeats,
            ),
            "compact_projects": measure(
                lambda: browser.projects().model_dump(mode="json"), args.repeats
            ),
            "compact_cold_page": measure(
                lambda: (
                    GkbBrowser(FilesystemKnowledgeRepository(root, initialize=False))
                    .page(request)
                    .model_dump(mode="json")
                ),
                args.repeats,
            ),
            "compact_warm_page": measure(
                lambda: browser.page(request).model_dump(mode="json"),
                args.repeats,
                prepare=lambda: browser.page(request),
            ),
            "warm_record": measure(
                lambda: repository.get("gkb_perf_000000").metadata,
                args.repeats,
                prepare=lambda: repository.get("gkb_perf_000000"),
            ),
            "legacy_first_page": measure(
                lambda: [
                    hit.to_dict()
                    for hit in FilesystemArtifactQuery(
                        FilesystemKnowledgeRepository(root, initialize=False)
                    ).search(ArtifactQuery(limit=51))
                ][:50],
                args.repeats,
            ),
        }
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
