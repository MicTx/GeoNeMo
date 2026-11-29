# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded collection planning, compact snapshots, and publication fencing."""

from dataclasses import replace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError, identity
from geonemo.knowledge.embedding_retrieval.filtering import Filter, predicate
from geonemo.knowledge.embedding_retrieval.serving import begin_barrier, root
from test_embedding_retrieval_core import setup as setup
from test_embedding_retrieval_search import configured


def test_large_membership_capture_never_pages_sources_or_generations(setup):
    reader, profile, query = configured(setup)
    sources, _, _, _, _, lifecycle, *_ = setup
    for offset in range(0, 1500, 250):
        lifecycle.reconcile(
            "test",
            [sources.add("gkb", f"extra-{i}", b"fixture") for i in range(offset, offset + 250)],
        )
    registry = lifecycle.registry
    original = registry.page

    def forbidden(*args, **kwargs):
        raise AssertionError("query must not page a corpus")

    registry.page = forbidden
    try:
        result = reader.search("test", profile, query)
        captured = reader._capture("test", profile)
    finally:
        registry.page = original
    assert result["coverage"]["source_count"] == 1501
    assert result["coverage"]["missing_source_spaces"] == 1500
    assert len(result["items"]) == 1
    assert not {"sources", "artifacts", "generations"} & captured.keys()


def test_non_hit_authority_revocation_invalidates_complete_snapshot(setup):
    reader, profile, query = configured(setup)
    source = setup[0].add("gkb", "unselected-authority-member", b"never returned")
    snapshot = reader.snapshot("test", profile)
    setup[0].revoked.add(source.key)
    with pytest.raises(RetrievalError, match="certificate"):
        reader.search("test", profile, query, snapshot_id=snapshot)


@pytest.mark.parametrize("reopen", [False, True])
def test_inflight_query_fails_even_if_barrier_reopens_before_final_check(setup, reopen):
    reader, profile, query = configured(setup)
    index, registry = setup[8], setup[5].registry
    original = index.search_corpus

    def mutate(*args, **kwargs):
        hits = original(*args, **kwargs)
        with registry.transaction("test") as tx:
            begin_barrier(tx, "test", "fixture-batch", ["pending"])
            if reopen:
                serving = root(tx, "test")
                serving["barriers"] = 0
                serving["state"] = "ready"
                tx.put("test", "serving", "root", serving)
        return hits

    index.search_corpus = mutate
    with pytest.raises(RetrievalError, match="updating|changed"):
        reader.search("test", profile, query)


def test_revision_change_and_replayed_publication_count_coverage_once(setup):
    reader, profile, query = configured(setup)
    sources, source, recipe, space, _, lifecycle, _, _, index, pipeline = setup
    changed = sources.add("gkb", source.source_id, b"replacement")
    lifecycle.reconcile("test", [changed])
    assert reader.search("test", profile, query)["coverage"]["searchable_vectors"] == 0
    job = lifecycle.submit(
        "test",
        source=changed,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="offline-only",
        idempotency_key="replacement",
    )
    result = pipeline.run("test", job["id"], recipe, space)
    assert result["state"] == "completed"
    assert reader.search("test", profile, query)["coverage"]["searchable_vectors"] == 1
    from geonemo.knowledge.embedding_retrieval.pipeline import artifact_ref
    from geonemo.knowledge.embedding_retrieval.serving import generation_published

    generation = index.generations[result["receipts"]["generation_id"]]
    refs = [artifact_ref(raw) for raw in result["receipts"]["artifacts"]]
    with lifecycle.registry.transaction("test") as tx:
        generation_published(tx, "test", generation, refs, len(refs))
    assert reader.search("test", profile, query)["coverage"]["searchable_vectors"] == 1
    lifecycle.reconcile("test", [], revoked=[source.key])
    coverage = reader.search("test", profile, query)["coverage"]
    assert coverage["source_count"] == coverage["searchable_vectors"] == 0


def test_fusion_uses_one_total_budget_across_spaces(setup):
    reader, profile, query = configured(setup)
    _, _, recipe, space, _, lifecycle, job, _, index, pipeline = setup
    second = replace(space, weights_digest="different-scientific-space")
    reader.spaces[second.id] = second
    pipeline.encoders[second.id] = pipeline.encoders[space.id]
    second_job = lifecycle.submit(
        "test",
        source=setup[1],
        recipe_id=recipe.id,
        space_id=second.id,
        grant_id="offline-only",
        idempotency_key="second-space",
    )
    pipeline.run("test", second_job["id"], recipe, second)
    from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile

    profile = RetrievalProfile((space.id, second.id), candidate_budget=2)
    calls = []
    original = index.search_corpus

    def capture(*args, **kwargs):
        calls.append(kwargs["limit"])
        return original(*args, **kwargs)

    index.search_corpus = capture
    result = reader.search("test", profile, {**query, second.id: query[space.id]})
    assert calls == [1, 1]
    assert len(result["items"]) == 1
    assert len(result["items"][0]["matches"]) == 2
    assert result["items"][0]["score"] == pytest.approx(2 / 61)


def test_filter_compilation_quotes_values_and_preserves_null_types():
    hostile = 'x" or active == false or source_id == "x'
    expression = predicate([Filter("source_id", "eq", hostile)])
    assert '\\"' in expression
    assert 'metadata_types["cloud_cover"] in ["int", "float"]' in predicate(
        [Filter("metadata.cloud_cover", "gte", 0.2)]
    )
    assert 'metadata_types["sensor"] == "null"' in predicate(
        [Filter("metadata.sensor", "eq", None)]
    )
    with pytest.raises(RetrievalError, match="not indexed"):
        predicate([Filter("metadata.unindexed", "eq", "x")])
    with pytest.raises(ValueError, match="finite scalar"):
        predicate([Filter("metadata.cloud_cover", "gte", float("nan"))])
    with pytest.raises(ValueError, match="exactly representable"):
        predicate([Filter("metadata.cloud_cover", "eq", 2**60)])


def test_compact_snapshot_record_does_not_contain_artifact_receipts(setup):
    reader, profile, _ = configured(setup)
    snapshot_id = reader.snapshot("test", profile)
    with setup[5].registry.transaction("test") as tx:
        captured = tx.get("test", "snapshot", snapshot_id)
    assert snapshot_id == identity("snapshot", captured)
    assert not {"sources", "generations", "artifacts"} & captured.keys()


def test_filter_compiler_emits_no_bare_boolean_expression_operands():
    for item in [
        Filter("source_id", "eq", "x"),
        Filter("metadata.sensor", "eq", None),
        Filter("metadata.sensor", "ne", None),
    ]:
        expression = predicate([item])
        assert "and true" not in expression and "true and" not in expression
    assert predicate([Filter("source_id", "in", [])]) == "(active == false)"


def test_trusted_staged_artifact_is_not_serving_membership(setup):
    from dataclasses import asdict

    from geonemo.knowledge.embedding_retrieval.contracts import Candidate
    from geonemo.knowledge.embedding_retrieval.pipeline import artifact_ref

    reader, profile, query = configured(setup)
    job = setup[5].job("test", setup[6]["id"])
    ref = artifact_ref(job["receipts"]["artifacts"][0])
    staged = replace(ref, id="artifact_" + "a" * 64, attempt_id="unpublished-attempt")
    with setup[5].registry.transaction("test") as tx:
        tx.put("test", "artifact", staged.id, asdict(staged))
    setup[8].search_corpus = lambda *args, **kwargs: [Candidate(staged, 1.0)]
    result = reader.search("test", profile, query)
    assert result["items"] == [] and result["partial"]
