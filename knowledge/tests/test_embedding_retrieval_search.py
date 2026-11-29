# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieval consistency and shared multi-space semantics, entirely offline."""

from dataclasses import replace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.pipeline import artifact_ref
from geonemo.knowledge.embedding_retrieval.retrieval import Filter, RetrievalProfile, Retriever
from test_embedding_retrieval_core import setup as core_setup

setup = core_setup


def configured(setup, *, run=True):
    sources, _, recipe, space, _, lifecycle, job, artifacts, index, pipeline = setup
    profile = RetrievalProfile((space.id,))
    reader = Retriever(lifecycle, {"gkb": sources}, {space.id: space}, index)
    if run:
        result = pipeline.run("test", job["id"], recipe, space)
        ref = artifact_ref(result["receipts"]["artifacts"][0])
        query = artifacts.read(ref, space)
    else:
        query = (1.0,) * space.dimension
    return reader, profile, {space.id: query}


def test_pending_coverage_is_partial_and_cannot_publish_snapshot(setup):
    reader, profile, query = configured(setup, run=False)
    result = reader.search("test", profile, query)
    assert result["items"] == []
    assert result["partial"]
    assert result["coverage"]["searchable_vectors"] == 0
    assert result["coverage"]["missing_source_spaces"] == 1
    with pytest.raises(RetrievalError, match="work is missing"):
        reader.snapshot("test", profile)


def test_ready_generation_and_complete_snapshot(setup):
    reader, profile, query = configured(setup)
    snapshot_id = reader.snapshot("test", profile)
    result = reader.search("test", profile, query, snapshot_id=snapshot_id)
    assert len(result["items"]) == 1
    assert result["items"][0]["matches"][0]["score"] == pytest.approx(1)
    assert result["snapshot_id"] == snapshot_id
    assert not result["historical"]
    assert not result["partial"]
    assert reader.snapshot("test", profile) == snapshot_id


def test_snapshot_certificate_invalidates_on_membership_or_authority_change(setup):
    reader, profile, query = configured(setup)
    sources, source, _, _, _, lifecycle, *_ = setup
    snapshot_id = reader.snapshot("test", profile)
    changed = sources.add("gkb", source.source_id, b"new source revision")
    lifecycle.reconcile("test", [changed], watermark="2")
    assert reader.search("test", profile, query)["items"] == []
    with pytest.raises(RetrievalError, match="certificate is unavailable"):
        reader.search("test", profile, query, snapshot_id=snapshot_id)
    sources.revoked.add(source.key)
    with pytest.raises(RetrievalError, match="certificate is unavailable"):
        reader.search("test", profile, query, snapshot_id=snapshot_id)


def test_authority_recheck_rejects_revocation_during_backend_query(setup):
    reader, profile, query = configured(setup)
    sources, source, _, _, _, _, _, _, index, _ = setup
    original = index.search

    def revoking(*args, **kwargs):
        result = original(*args, **kwargs)
        sources.revoked.add(source.key)
        return result

    index.search = revoking
    result = reader.search("test", profile, query)
    assert result["items"] == []
    assert result["partial"]


def test_spaces_cannot_be_substituted_even_at_same_dimension(setup):
    reader, profile, query = configured(setup)
    with pytest.raises(RetrievalError, match="every profile space"):
        reader.search("test", profile, {"another-space": next(iter(query.values()))})
    snapshot_id = reader.snapshot("test", profile)
    with pytest.raises(RetrievalError, match="snapshot/profile"):
        reader.search(
            "test", replace(profile, group_by="representation"), query, snapshot_id=snapshot_id
        )


def test_filters_define_null_and_missing_and_do_not_coerce_booleans(setup):
    source = replace(setup[1], metadata_json='{"null":null,"count":3,"flag":true}')
    assert Filter("metadata.null", "eq", None).matches(source)
    assert not Filter("metadata.missing", "eq", None).matches(source)
    assert Filter("metadata.missing", "exists", False).matches(source)
    assert Filter("metadata.count", "gte", 2.5).matches(source)
    assert not Filter("metadata.flag", "eq", 1).matches(source)
    reader, profile, query = configured(setup)
    result = reader.search("test", profile, query, filters=[Filter("source_id", "eq", "other")])
    assert result["items"] == []
    assert not result["partial"]


def test_candidate_and_fanout_limits_fail_explicitly(setup):
    reader, profile, query = configured(setup)
    sources, _, recipe, space, _, lifecycle, _, _, _, pipeline = setup
    second = sources.add("gkb", "second-document", b"another observation")
    lifecycle.reconcile("test", [second])
    job = lifecycle.submit(
        "test",
        source=second,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="offline-only",
        idempotency_key="second",
    )
    pipeline.run("test", job["id"], recipe, space)
    result = reader.search("test", replace(profile, candidate_budget=1), query)
    assert len(result["items"]) == 1
    assert result["truncated"]


def test_unavailable_generation_is_not_an_empty_search(setup):
    reader, profile, query = configured(setup)
    setup[8].generations.clear()
    with pytest.raises(RetrievalError, match="not loaded"):
        reader.search("test", profile, query)


@pytest.mark.parametrize("corruption", ["provenance", "score", "budget"])
def test_backend_candidates_must_obey_captured_manifest(setup, corruption):
    reader, profile, query = configured(setup)
    original = setup[8].search

    def invalid(*args, **kwargs):
        hits = original(*args, **kwargs)
        if corruption == "provenance":
            return [replace(hits[0], artifact=replace(hits[0].artifact, attempt_id="forged"))]
        if corruption == "score":
            return [replace(hits[0], score=float("nan"))]
        return hits * (kwargs["limit"] + 1)

    setup[8].search = invalid
    with pytest.raises(RetrievalError, match="serving contract|provenance"):
        reader.search("test", profile, query)
