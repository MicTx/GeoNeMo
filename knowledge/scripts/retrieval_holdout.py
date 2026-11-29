# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen synthetic reference data and explicit public-SDK binding; no implicit IO."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from geonemo.client import validate_project_id
from geonemo.client.artifacts import ArtifactDraft, KnowledgeArtifact, Source
from geonemo.client.retrieval import RetrievalSearch

RELEASE_SHA256 = "0029a6f24ca3d82542e6d0520d2428bf345015cb81297b219cee09efc861aeb4"
DEFAULT_DATASET = (
    Path(__file__).resolve().parents[2]
    / "knowledge/tests/fixtures/retrieval_holdout/geospatial-notes-v1"
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load_dataset(directory=DEFAULT_DATASET):
    """Verify the published release, every content file, IDs and quoted evidence."""
    root = Path(directory).resolve(strict=True)
    raw = (root / "manifest.json").read_bytes()
    if len(raw) > 65536:
        raise ValueError("holdout manifest exceeds budget")
    manifest = json.loads(raw)
    release = {key: value for key, value in manifest.items() if key != "release_sha256"}
    if manifest.get("release_sha256") != RELEASE_SHA256 or digest(release) != RELEASE_SHA256:
        raise ValueError("holdout release differs from its published identity")
    if digest(manifest["file_sha256"]) != manifest["dataset_sha256"]:
        raise ValueError("holdout content manifest differs")
    contents, total = {}, 0
    for name, expected in manifest["file_sha256"].items():
        path = root / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or path.resolve(strict=True) != path
            or path.is_symlink()
        ):
            raise ValueError("holdout content must remain inside its release")
        with path.open("rb") as stream:
            content = stream.read(262145)
        total += len(content)
        if len(content) > 262144 or total > 2 * 1024**2:
            raise ValueError("holdout content exceeds budget")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("holdout content checksum differs")
        contents[name] = content.decode("utf-8")
    documents = [json.loads(line) for line in contents["documents.jsonl"].splitlines()]
    by_id = {row["id"]: row for row in documents}
    if len(by_id) != len(documents) or not 1 <= len(documents) <= 64:
        raise ValueError("holdout document identity or budget differs")
    for row in documents:
        if not re.fullmatch(r"[a-z0-9-]{1,64}", row["id"]):
            raise ValueError("holdout document identity differs")
        row["markdown"] = contents[row["markdown_file"]]
    splits = {
        name: [json.loads(line) for line in contents[name + ".jsonl"].splitlines()]
        for name in ("development", "heldout")
    }
    for rows in splits.values():
        for row in rows:
            if (
                not row["query"]
                or not row["relevant_document_ids"]
                or set(row["relevant_document_ids"]) & set(row["hard_negative_document_ids"])
                or not set(row["relevant_document_ids"] + row["hard_negative_document_ids"])
                <= by_id.keys()
            ):
                raise ValueError("holdout labels differ from its source universe")
            for evidence in row["evidence"]:
                if evidence["quote"] not in by_id[evidence["document_id"]]["markdown"]:
                    raise ValueError("holdout evidence differs from its source")
    return {"manifest": manifest, "documents": documents, "splits": splits}


def canonical_artifacts(dataset, project):
    """Prepare deterministic synthetic canonical documents locally; never publish."""
    validate_project_id(project)
    namespace = digest([RELEASE_SHA256, project])[:16]
    return {
        row["id"]: KnowledgeArtifact.from_draft(
            ArtifactDraft(
                artifact_id=f"reference-{namespace}-{row['id']}",
                project_id=project,
                title=row["title"],
                summary="Synthetic retrieval reference: " + row["title"],
                finding=row["markdown"],
                source=Source("GeoNeMo synthetic geospatial notes", RELEASE_SHA256),
                kind="assertion",
                confidence=1.0,
                created_at=datetime(2026, 10, 30, tzinfo=UTC),
                limitations=[
                    "AI-authored synthetic casebook; no real-world scientific assertion.",
                    "Only source text is indexed; queries and labels remain outside the corpus.",
                ],
                tags=["synthetic-retrieval-reference", "geospatial-notes-v1"],
            )
        )
        for row in dataset["documents"]
    }


def bind_queryset(
    client,
    dataset,
    *,
    project,
    corpus_id,
    profile_id,
    space_id,
    execution_setup_id,
    split="development",
):
    """Explicit read-only SDK operation; verify originals and bind public identities.

    The single artifact probe checks serving readiness without model inference.
    This does not execute semantic holdout queries or publish source documents.
    """
    if split not in {"development", "heldout"}:
        raise ValueError("unknown holdout split")
    artifacts = canonical_artifacts(dataset, project)
    corpus = client.retrieval.corpus(corpus_id)
    contracts = client.retrieval.contracts()
    profile = next((p for p in contracts.profiles if p["id"] == profile_id), None)
    if not profile or profile["spaces"] != [space_id] or profile["group_by"] != "source":
        raise ValueError("holdout requires one source-grouped space")
    page = client.retrieval.sources(corpus_id, limit=100)
    sources = {row.source.source_id: row.source for row in page.items}
    if page.next_after or set(sources) != {item.artifact_id for item in artifacts.values()}:
        raise ValueError("holdout corpus differs from the frozen source universe")
    for artifact in artifacts.values():
        source = sources[artifact.artifact_id]
        original = client.gkb.get(artifact.artifact_id)
        if (
            original is None
            or original.markdown != artifact.markdown
            or source.authority != "gkb"
            or source.revision != artifact.content_hash
        ):
            raise ValueError("holdout canonical source differs from the frozen text")
    candidates = client.retrieval.artifacts(corpus_id, limit=100)
    candidate = next((row for row in candidates.items if row.space_id == space_id), None)
    if candidate is None:
        raise ValueError("holdout originals are not yet available")
    probe = client.retrieval.search(
        RetrievalSearch(
            corpus_id=corpus_id,
            profile_id=profile_id,
            limit=1,
            require_current=True,
            queries={space_id: {"kind": "artifact", "artifact_id": candidate.artifact_id}},
        )
    )
    final = client.retrieval.corpus(corpus_id)
    if (
        final.model_dump() != corpus.model_dump()
        or probe.partial
        or probe.historical
        or probe.manifest_id != corpus.manifest_id
        or probe.membership_revision != corpus.revision
        or probe.source_watermark != corpus.source_watermark
        or probe.profile_id != profile_id
        or not probe.items
        or probe.coverage["source_count"] != len(artifacts)
        or probe.coverage["eligible_sources"] != len(artifacts)
        or probe.coverage["missing_source_spaces"] != 0
    ):
        raise ValueError("holdout requires stable complete current serving")
    return {
        "kind": "synthetic",
        "corpus_id": corpus_id,
        "profile_id": profile_id,
        "expected_manifest_id": corpus.manifest_id,
        "expected_membership_revision": corpus.revision,
        "expected_source_watermark": corpus.source_watermark,
        "expected_coverage": probe.coverage,
        "queries": [
            {
                "request": {
                    "queries": {space_id: {"kind": "text", "text": row["query"]}},
                    "execution_setup_id": execution_setup_id,
                },
                "expected_artifacts": [],
                "expected_sources": [
                    {"authority": "gkb", "source_id": artifacts[name].artifact_id}
                    for name in row["relevant_document_ids"]
                ],
            }
            for row in dataset["splits"][split]
        ],
    }


if __name__ == "__main__":
    data = load_dataset()
    print(
        json.dumps(
            {
                "status": "offline_preflight",
                "release_sha256": data["manifest"]["release_sha256"],
                "documents": len(data["documents"]),
                "queries": {name: len(rows) for name, rows in data["splits"].items()},
                "api_calls": 0,
                "model_calls": 0,
            },
            indent=2,
        )
    )
