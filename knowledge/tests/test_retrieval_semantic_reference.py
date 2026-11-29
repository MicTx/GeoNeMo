# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen authored-reference integrity; these tests do not evaluate a model."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent / "fixtures/retrieval_holdout/geospatial-notes-v1"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def rows(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def test_published_reference_files_and_acceptance_policy_match_frozen_receipts():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    paths = [*sorted((ROOT / "documents").glob("*.md")), *sorted(ROOT.glob("*.jsonl"))]
    actual = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    assert actual == manifest["file_sha256"]
    assert hashlib.sha256(canonical(actual)).hexdigest() == manifest["dataset_sha256"]
    receipt = manifest.pop("release_sha256")
    assert hashlib.sha256(canonical(manifest)).hexdigest() == receipt
    assert manifest["schema"] == "geonemo-semantic-holdout/v1"
    assert manifest["synthetic"] is True
    assert "authored" in manifest["label_origin"]


def test_query_splits_labels_and_evidence_resolve_only_to_distinct_canonical_sources():
    documents = rows("documents.jsonl")
    assert len(documents) == 32
    assert len({row["id"] for row in documents}) == 32
    assert len({row["markdown_file"] for row in documents}) == 32
    markdown = {}
    for document in documents:
        assert set(document) == {"id", "title", "markdown_file"}
        path = (ROOT / document["markdown_file"]).resolve(strict=True)
        assert path.is_relative_to((ROOT / "documents").resolve())
        markdown[document["id"]] = path.read_text()
    assert len(set(markdown.values())) == 32
    development, heldout = rows("development.jsonl"), rows("heldout.jsonl")
    assert len(development) == 8 and len(heldout) == 16
    all_queries = development + heldout
    assert len({row["id"] for row in all_queries}) == 24
    assert len({row["query"].casefold() for row in all_queries}) == 24
    development_targets, heldout_targets = set(), set()
    for split, targets in ((development, development_targets), (heldout, heldout_targets)):
        for query in split:
            assert set(query) == {
                "id",
                "query",
                "relevant_document_ids",
                "hard_negative_document_ids",
                "evidence",
            }
            positives = query["relevant_document_ids"]
            negatives = query["hard_negative_document_ids"]
            assert len(positives) == 1 and len(negatives) == len(set(negatives)) == 2
            assert set(positives).isdisjoint(negatives)
            assert set(positives + negatives) <= markdown.keys()
            assert {item["document_id"] for item in query["evidence"]} == set(positives)
            for evidence in query["evidence"]:
                assert set(evidence) == {"document_id", "quote", "reason"}
                assert evidence["reason"]
                assert markdown[evidence["document_id"]].count(evidence["quote"]) == 1
            assert all(query["query"] not in text for text in markdown.values())
            targets.update(positives)
    assert len(development_targets) == 8 and len(heldout_targets) == 16
    assert development_targets.isdisjoint(heldout_targets)
