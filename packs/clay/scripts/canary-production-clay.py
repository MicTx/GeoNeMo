#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check hosted Clay originals and a published index through shared retrieval only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time

from geonemo.client import GeoNeMoClient
from geonemo.client.errors import ServicesClientError, ServicesNotFoundError
from geonemo.client.retrieval import (
    CorpusCreate,
    RetrievalJobAction,
    RetrievalJobCreate,
    RetrievalSearch,
    SourceResolve,
)

CHECKPOINT = "21432069250b9b3f9a65ffd0071c5ad56b793247285ab0604edf7f531d4798d0"


def validate_original(original, *, dimension, source=None):
    if (
        len(original.values) != dimension
        or original.dtype != "float32"
        or not all(math.isfinite(value) for value in original.values)
    ):
        raise RuntimeError("invalid_original")
    digest = hashlib.sha256(struct.pack(f"<{dimension}f", *original.values)).hexdigest()
    if digest != original.vector_digest:
        raise RuntimeError("original_checksum")
    if source is not None and original.source != source:
        raise RuntimeError("source_identity")
    return digest


def wait_originals(client, corpus, job, deadline):
    while True:
        if job.error or job.state in {"failed", "cancelled", "paused"}:
            raise RuntimeError("model_job_failed")
        if job.state == "completed" and job.artifact_ids:
            return job
        if time.monotonic() >= deadline:
            client.retrieval.action(corpus, job.id, RetrievalJobAction(action="pause"))
            raise RuntimeError("model_timeout_paused")
        time.sleep(2)
        job = client.retrieval.job(corpus, job.id)


def model_space(contracts):
    recipes = {row["id"]: row for row in contracts.recipes}
    spaces = [
        row
        for row in contracts.spaces
        if row.get("model") == "clay-v1.5"
        and row.get("weights_digest") == CHECKPOINT
        and row.get("dimension") == 1024
        and row.get("encoding_enabled") is True
        and json.loads(recipes[row["preparation_id"]]["parameters_json"]) == {"grids": []}
    ]
    if len(spaces) != 1:
        raise RuntimeError("configured_clay_contract")
    return spaces[0]


def verify_model(client, collection, record_id, contracts, *, timeout):
    space = model_space(contracts)
    source = client.retrieval.resolve_source(
        SourceResolve(
            authority="catalog",
            collection=collection,
            source_id=record_id,
        )
    )
    setup = next(
        (
            row
            for row in client.embeddings.setups().items
            if row.name == "Production Clay canary"
            and row.embedding.profile_id == space["execution_profile_id"]
        ),
        None,
    )
    setup = setup or client.embeddings.save_setup(
        {
            "name": "Production Clay canary",
            "embedding": {"profile_id": space["execution_profile_id"]},
        }
    )
    if not setup.available or setup.dimension != 1024:
        raise RuntimeError("setup_availability")
    identity = json.dumps([source.source.model_dump(), space["id"], setup.id], sort_keys=True)
    corpus = "clay-canary-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
    try:
        client.retrieval.corpus(corpus)
    except ServicesNotFoundError:
        client.retrieval.create_corpus(CorpusCreate(id=corpus, sources=[source.source]))
    body = RetrievalJobCreate(
        source_key=source.source_key,
        space_id=space["id"],
        execution_setup_id=setup.id,
        idempotency_key="clay-canary-original-v2",
        target="originals",
    )
    job = wait_originals(
        client, corpus, client.retrieval.submit(corpus, body), time.monotonic() + timeout
    )
    if len(job.artifact_ids) != 1:
        raise RuntimeError("model_representation_count")
    original = client.retrieval.artifact(corpus, job.artifact_ids[0], require_current=True)
    digest = validate_original(original, dimension=1024, source=source.source)
    if (
        original.space_id != space["id"]
        or original.locator.get("collection") != collection
        or original.locator.get("record_id") != record_id
        or len(original.locator.get("source_assets", [])) != 10
    ):
        raise RuntimeError("model_provenance")
    replay = client.retrieval.submit(corpus, body)
    if replay.id != job.id or replay.artifact_ids != job.artifact_ids:
        raise RuntimeError("model_replay")
    return {
        "corpus_id": corpus,
        "job_id": job.id,
        "artifact_id": original.artifact_id,
        "space_id": space["id"],
        "vector_digest": digest,
        "dimension": 1024,
        "original_checksum_verified": True,
        "replay_verified": True,
        "job_state": replay.state,
        "job_stage": replay.stage,
    }


def verify_search(client, corpus_id, contracts):
    corpus = client.retrieval.corpus(corpus_id)
    expected = corpus.counts.get("expected_vectors", 0)
    if expected <= 0:
        raise RuntimeError("index_expected_coverage")
    page = client.retrieval.artifacts(corpus_id, limit=1)
    if not page.items:
        raise RuntimeError("index_artifact_missing")
    artifact = page.items[0]
    space = next(row for row in contracts.spaces if row["id"] == artifact.space_id)
    profile = next(
        row
        for row in contracts.profiles
        if row["spaces"] == [artifact.space_id] and row["group_by"] == "representation"
    )
    original = client.retrieval.artifact(corpus_id, artifact.artifact_id, require_current=True)
    digest = validate_original(original, dimension=space["dimension"])
    for query in (
        {"kind": "artifact", "artifact_id": artifact.artifact_id},
        {"kind": "vector", "values": original.values},
    ):
        result = client.retrieval.search(
            RetrievalSearch(
                corpus_id=corpus_id,
                profile_id=profile["id"],
                limit=10,
                require_current=True,
                queries={artifact.space_id: query},
            )
        )
        matches = [match for item in result.items for match in item.matches]
        if (
            result.partial
            or result.coverage.get("searchable_vectors") != expected
            or len(matches) != 10
            or not all(math.isfinite(row.score) for row in matches)
        ):
            raise RuntimeError("index_coverage")
        if artifact.artifact_id not in {row.artifact_id for row in matches}:
            nearest = client.retrieval.artifact(corpus_id, matches[0].artifact_id)
            if nearest.vector_digest != digest:
                raise RuntimeError("index_known_neighbour")
    return {
        "corpus_id": corpus_id,
        "searchable_vectors": expected,
        "original_checksum_verified": True,
        "artifact_and_vector_search_verified": True,
    }


def verify(client, collection, record_id, *, search_corpus, timeout=3600):
    contracts = client.retrieval.contracts()
    return {
        "status": "passed",
        "model_original": verify_model(client, collection, record_id, contracts, timeout=timeout),
        "published_index": verify_search(client, search_corpus, contracts),
        "scope": "model originals and independent published-index acceptance",
    }


def failure_report(exc):
    codes = {
        "invalid_original",
        "original_checksum",
        "source_identity",
        "model_job_failed",
        "model_timeout_paused",
        "configured_clay_contract",
        "setup_availability",
        "model_representation_count",
        "model_provenance",
        "model_replay",
        "index_expected_coverage",
        "index_artifact_missing",
        "index_coverage",
        "index_known_neighbour",
    }
    result = {"status": "failed", "check": str(exc) if str(exc) in codes else "unexpected_failure"}
    if isinstance(exc, ServicesClientError) and type(exc.status_code) is int:
        result["http_status"] = exc.status_code
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--services-url", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--search-corpus", required=True)
    parser.add_argument("--timeout", type=int, default=3600, choices=range(1, 3601))
    args = parser.parse_args()
    try:
        with GeoNeMoClient(
            args.services_url, token=os.environ["GEONEMO_SERVICES_TOKEN"], timeout=120
        ) as client:
            result = verify(
                client,
                args.collection,
                args.record_id,
                search_corpus=args.search_corpus,
                timeout=args.timeout,
            )
        print(json.dumps(result))
    except Exception as exc:
        print(json.dumps(failure_report(exc)))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
