# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataset inventory and exploration use authorized compact metadata, not vector scans."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from geonemo.client.retrieval import CorpusMetadata, CorpusSummary, RetrievalSample
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile
from test_embedding_retrieval_api import api as api_fixture
from test_embedding_retrieval_api import setup as setup_fixture

api = api_fixture
setup = setup_fixture


def headers(token):
    return {"Authorization": "Bearer " + token}


def publish(setup):
    return setup[-1].run("test", setup[6]["id"], setup[2], setup[3])


def test_summary_distinguishes_retained_and_serving_and_does_not_read_vectors(
    api, setup, monkeypatch
):
    client, runtime, _, alice, _ = api
    publish(setup)
    monkeypatch.setattr(setup[7], "read", lambda *a: pytest.fail("summary read a vector"))
    monkeypatch.setattr(
        runtime.retrieval_service.reader, "search", lambda *a: pytest.fail("dummy ANN")
    )
    response = client.get("/v1/retrieval/corpora/test/summary", headers=headers(alice))
    assert response.status_code == 200, response.text
    summary = CorpusSummary.model_validate(response.json())
    assert summary.source_count == 1 and summary.source_unit == "documents"
    assert summary.searchable_vectors == summary.retained_vectors == 1
    assert summary.spaces[0].id == setup[3].id
    assert summary.spaces[0].query_types == ["artifact", "vector"]
    assert summary.active_jobs == 0  # The fixture owner's work is not Alice's work.
    with setup[5].registry.transaction("test") as tx:
        root = tx.get("test", "serving", "root")
        root["state"] = "updating"
        tx.put("test", "serving", "root", root)
    updated = client.get("/v1/retrieval/corpora/test/summary", headers=headers(alice)).json()
    assert updated["searchable_vectors"] == 0
    assert updated["retained_vectors"] == 1
    assert updated["readiness"] == "updating"


@pytest.mark.parametrize(
    "state,searchable", [("importing", 0), ("building", 0), ("ready", 52403033)]
)
def test_l2a_fragment_count_is_never_vector_count(api, setup, state, searchable):
    client, runtime, _, alice, _ = api
    service = runtime.retrieval_service
    service.reader.sources["dataset"] = SimpleNamespace(
        configs={"l2a": SimpleNamespace(manifest_sha256="release")},
        permitted=lambda *_: True,
    )
    profile = RetrievalProfile((setup[3].id,), group_by="representation")
    service.profiles[profile.id] = profile
    with setup[5].registry.transaction("test") as tx:
        corpus = tx.get("test", "corpus", "test")
        corpus["counts"]["sources"] = 282341
        tx.put("test", "corpus", "test", corpus)
        tx.put(
            "test",
            "dataset",
            "binding",
            {
                "dataset_id": "l2a",
                "dataset_revision": "release",
                "space_id": setup[3].id,
                "state": state,
                "fragments": 282341,
                "vectors": 52403033,
                "expected_vectors": 52403033,
                "next_fragment": 282341,
                "collection": "private-physical-name",
                "manifest_id": "manifest",
            },
        )
    response = client.get("/v1/retrieval/corpora/test/summary", headers=headers(alice))
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["source_count"] == 282341 and data["source_unit"] == "Parquet fragments"
    assert data["expected_vectors"] == data["retained_vectors"] == 52403033
    assert data["searchable_vectors"] == searchable
    assert data["membership"] == "fixed_release"
    assert data["spaces"][0]["max_results"] == 240
    assert data["spaces"][0]["query_types"] == ["artifact", "vector"]
    assert not data["spaces"][0]["filters_supported"]
    assert "private-physical-name" not in response.text


def test_directory_filters_paginates_and_counts_entire_authorized_inventory(api, setup):
    client, runtime, _, alice, _ = api
    lifecycle = setup[5]
    for identifier in ["a", "b", "restricted", "z"]:
        lifecycle.create_corpus(identifier)
    h = headers(alice)
    first = client.get("/v1/retrieval/directory?limit=2", headers=h).json()
    assert first["total_datasets"] == first["matched_datasets"] == 4
    assert len(first["items"]) == 2 and first["next_after"]
    second = client.get(
        "/v1/retrieval/directory", params={"limit": 2, "after": first["next_after"]}, headers=h
    ).json()
    assert {s["id"] for s in first["items"] + second["items"]} == {"a", "b", "test", "z"}
    assert "restricted" not in str(first) + str(second)
    filtered = client.get("/v1/retrieval/directory?search=test", headers=h).json()
    assert filtered["matched_datasets"] == 1 and filtered["total_datasets"] == 4
    assert filtered["items"][0]["id"] == "test"
    # Changing filters cannot reinterpret a cursor from the old view.
    assert (
        client.get(
            "/v1/retrieval/directory",
            params={"after": first["next_after"], "search": "z"},
            headers=h,
        ).status_code
        == 409
    )
    assert client.get("/v1/retrieval/directory?after=bad", headers=h).status_code == 422


def test_metadata_authorization_and_identity_and_legacy_unknown_counts(api, setup):
    client, runtime, _, alice, _ = api
    readonly, _ = runtime.access.issue(
        "reader", ["services:read"], runtime.settings.public_services_endpoint
    )
    body = {
        "display_name": "Coastal observations",
        "description": "Reviewed source set",
        "tags": ["research"],
    }
    assert (
        client.put(
            "/v1/retrieval/corpora/test/metadata", json=body, headers=headers(readonly)
        ).status_code
        == 403
    )
    response = client.put("/v1/retrieval/corpora/test/metadata", json=body, headers=headers(alice))
    assert response.status_code == 200, response.text
    assert response.json()["id"] == "test" and response.json()["metadata"] == body
    assert (
        client.get("/v1/retrieval/directory?search=research", headers=headers(alice)).json()[
            "matched_datasets"
        ]
        == 1
    )
    with setup[5].registry.transaction("test") as tx:
        corpus = tx.get("test", "corpus", "test")
        corpus.pop("inventory")
        tx.put("test", "corpus", "test", corpus)
    legacy = client.get("/v1/retrieval/corpora/test/summary", headers=headers(alice)).json()
    assert legacy["retained_vectors"] is None and legacy["searchable_vectors"] is None
    reader = client.get("/v1/retrieval/corpora/test/summary", headers=headers(readonly))
    assert reader.status_code == 200 and not reader.json()["can_edit"]


def test_artifact_space_filter_precedes_pagination_and_sample_is_reproducible(api, setup):
    client, runtime, _, alice, _ = api
    job = publish(setup)
    receipt = job["receipts"]["artifacts"][0]
    service = runtime.retrieval_service
    other = replace(setup[3], weights_digest="other")
    service.spaces[other.id] = other
    with setup[5].registry.transaction("test") as tx:
        for i in range(10):
            tx.put("test", "artifact", f"000-{i}", dict(receipt, id=f"000-{i}", space_id=other.id))
    response = client.get(
        "/v1/retrieval/corpora/test/artifacts",
        params={"space_id": setup[3].id, "limit": 1},
        headers=headers(alice),
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["items"]) == 1
    assert response.json()["items"][0]["space_id"] == setup[3].id
    params = {"space_id": setup[3].id, "seed": "review", "limit": 4}
    first = client.get("/v1/retrieval/corpora/test/sample", params=params, headers=headers(alice))
    assert first.status_code == 200, first.text
    assert (
        first.json()
        == client.get(
            "/v1/retrieval/corpora/test/sample", params=params, headers=headers(alice)
        ).json()
    )
    sample = RetrievalSample.model_validate(first.json())
    assert sample.method == "deterministic_id_window" and len(sample.items) == 1
    assert sample.manifest_id


def test_metadata_model_bounds():
    with pytest.raises(ValueError):
        CorpusMetadata(display_name="x" * 161)
    with pytest.raises(ValueError):
        CorpusMetadata(tags=["tag"] * 17)


def test_directory_batches_compact_reads_without_writer_transactions(api, setup, monkeypatch):
    client, runtime, _, alice, _ = api
    registry = setup[5].registry
    for index in range(30):
        setup[5].create_corpus(f"corpus-{index:02}")

    # Directory size and page size must not multiply connections or acquire
    # corpus writer locks. This also catches per-corpus authorization reads.
    def unexpected(*args, **kwargs):
        pytest.fail("directory opened a per-corpus registry read or writer transaction")

    monkeypatch.setattr(registry, "read_many", unexpected)
    monkeypatch.setattr(registry, "transaction", unexpected)
    monkeypatch.setattr(runtime.retrieval_service.workspace, "summary", unexpected)
    response = client.get("/v1/retrieval/directory?limit=1", headers=headers(alice))
    assert response.status_code == 200, response.text
    assert response.json()["total_datasets"] == 31
    assert len(response.json()["items"]) == 1


def test_directory_batch_preserves_dataset_visibility(api, setup):
    client, runtime, _, alice, _ = api
    registry = setup[5].registry
    with registry.transaction("test") as tx:
        tx.put("test", "dataset", "visibility", {"datasets": ["private-release"]})
    runtime.retrieval_service.reader.sources["dataset"] = SimpleNamespace(
        permitted=lambda *_: False
    )
    response = client.get("/v1/retrieval/directory", headers=headers(alice))
    assert response.status_code == 200, response.text
    assert response.json()["total_datasets"] == 0
    assert response.json()["items"] == []
