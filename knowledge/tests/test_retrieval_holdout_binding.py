# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen source/label binding uses public identities and never executes test queries."""

import json
import shutil
from copy import deepcopy
from types import SimpleNamespace as N

import pytest

from geonemo.client.retrieval import CorpusView, RetrievalSource
from retrieval_holdout import (
    DEFAULT_DATASET,
    RELEASE_SHA256,
    bind_queryset,
    canonical_artifacts,
    load_dataset,
)


def fixture():
    dataset = load_dataset()
    artifacts = canonical_artifacts(dataset, "reference-test")
    sources = [
        RetrievalSource(
            authority="gkb",
            source_id=a.artifact_id,
            revision=a.content_hash,
            media_type="text/markdown",
        )
        for a in artifacts.values()
    ]
    corpus = CorpusView(
        id="reference",
        maintained=True,
        automatic=True,
        revision=1,
        source_watermark="watermark",
        manifest_id="manifest",
        counts={"sources": 32},
    )
    calls = []
    profile = {"id": "profile", "spaces": ["space"], "group_by": "source"}
    page = N(items=[N(source=s) for s in sources], next_after=None)
    candidate = N(artifact_id="artifact-reference", space_id="space")
    probe = N(
        profile_id="profile",
        manifest_id="manifest",
        partial=False,
        historical=False,
        membership_revision=1,
        source_watermark="watermark",
        items=[N(id="result")],
        coverage={
            "source_count": 32,
            "eligible_sources": 32,
            "missing_source_spaces": 0,
            "searchable_vectors": 32,
        },
    )

    def search(body):
        calls.append(body)
        assert body.execution_setup_id is None
        assert body.queries["space"].kind == "artifact"
        return probe

    sdk = N(
        gkb=N(get=lambda key: next(a for a in artifacts.values() if a.artifact_id == key)),
        retrieval=N(
            corpus=lambda _: corpus,
            contracts=lambda: N(profiles=[profile]),
            sources=lambda *a, **kw: page,
            artifacts=lambda *a, **kw: N(items=[candidate], next_after=None),
            search=search,
        ),
    )
    options = dict(
        project="reference-test",
        corpus_id="reference",
        profile_id="profile",
        space_id="space",
        execution_setup_id="owned-setup",
    )
    return dataset, artifacts, sources, profile, page, probe, sdk, options, calls


def test_frozen_release_is_pinned_and_canonical_sources_exclude_query_labels():
    dataset = load_dataset()
    assert dataset["manifest"]["release_sha256"] == RELEASE_SHA256
    first = canonical_artifacts(dataset, "reference-test")
    assert first == canonical_artifacts(dataset, "reference-test")
    assert set(a.artifact_id for a in first.values()).isdisjoint(
        a.artifact_id for a in canonical_artifacts(dataset, "other-project").values()
    )
    for row in dataset["splits"]["heldout"]:
        assert all(row["query"] not in item.markdown for item in first.values())
    assert len(first) == 32


def test_bind_heldout_to_verified_public_sources_without_model_calls(tmp_path):
    dataset, artifacts, _, _, _, _, sdk, options, calls = fixture()
    value = bind_queryset(sdk, dataset, split="heldout", **options)
    assert value["kind"] == "synthetic" and len(value["queries"]) == 16
    assert len(calls) == 1  # One inference-free stored-artifact readiness probe.
    assert value["queries"][0]["expected_sources"] == [
        {"authority": "gkb", "source_id": artifacts["note-09"].artifact_id}
    ]
    # The output is directly accepted by the existing public-SDK evaluator.
    from test_retrieval_api_qualification import runner

    path = tmp_path / "bound.json"
    path.write_text(json.dumps(value))
    bound = runner.load_queryset(path, k=5, min_recall=0.9)
    assert len(bound.queries) == 16 and bound.queries[0].request.require_current
    assert bound.queries[0].request.queries["space"].kind == "text"
    assert bound.queries[0].request.execution_setup_id == "owned-setup"


@pytest.mark.parametrize("change", ["source", "extra", "page", "canonical"])
def test_binding_rejects_changed_or_incomplete_source_universe(change):
    dataset, artifacts, sources, _, page, _, sdk, options, calls = fixture()
    if change == "source":
        page.items[0].source = sources[0].model_copy(update={"revision": "0" * 64})
    elif change == "extra":
        page.items.pop()
    elif change == "page":
        page.next_after = "more"
    else:
        original = next(iter(artifacts.values()))
        sdk.gkb.get = lambda _: N(markdown=original.markdown + "changed")
    with pytest.raises(ValueError, match="source|canonical"):
        bind_queryset(sdk, dataset, **options)
    assert not calls


@pytest.mark.parametrize("change", ["partial", "coverage", "profile", "empty"])
def test_binding_requires_complete_source_grouped_current_serving(change):
    dataset, _, _, profile, _, probe, sdk, options, _ = fixture()
    if change == "partial":
        probe.partial = True
    elif change == "coverage":
        probe.coverage["missing_source_spaces"] = 1
    elif change == "profile":
        profile["group_by"] = "representation"
    else:
        probe.items = []
    with pytest.raises(ValueError, match="complete|source-grouped"):
        bind_queryset(sdk, dataset, **options)


def test_changed_published_gate_or_source_bytes_cannot_keep_release_identity(tmp_path):
    root = tmp_path / "release"
    shutil.copytree(DEFAULT_DATASET, root)
    path = root / "manifest.json"
    original = json.loads(path.read_text())
    changed = deepcopy(original)
    changed["acceptance"]["heldout_recall_at_5_minimum"] = 0.1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="published identity"):
        load_dataset(root)
    path.write_text(json.dumps(original))
    document = root / "documents/note-01.md"
    document.write_text(document.read_text() + "changed")
    with pytest.raises(ValueError, match="checksum"):
        load_dataset(root)
