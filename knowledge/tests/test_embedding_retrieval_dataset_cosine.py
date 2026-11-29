# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derived cosine geometry preserves the source release's exact FP32 originals."""

import hashlib
import json
from contextlib import contextmanager

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from geonemo.knowledge.embedding_retrieval.dataset_corpus import DatasetCorpus, _project
from geonemo.knowledge.embedding_retrieval.deployment import ExternalSpaceConfig
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile
from test_embedding_retrieval_dataset_corpus import Milvus, search
from test_embedding_retrieval_dataset_flat import FlatMilvus
from test_embedding_retrieval_parquet import dataset_host  # noqa: F401


@pytest.fixture(params=["FLAT", "AISAQ"])
def cosine_collection(dataset_host, request):  # noqa: F811
    host, principal, authority, _, old_space, _, _ = dataset_host
    config = authority.configs["dataset"]
    contract = {"encoder": "historical-producer", "index_projection": "unit-l2"}
    # Raw L2 would rank [1, 1] ahead of [10, 0] for the query [1, 0].
    originals = [[10, 0], [1, 1], [0, 2], [-3, 0]]
    originals = [values + [0.0] * 30 for values in originals]
    paths = sorted((config.root / "parts").glob("*.parquet"))
    for ordinal, path in enumerate(paths):
        table = pq.read_table(path)
        table = table.set_column(
            table.schema.get_field_index("vector"),
            "vector",
            pa.array(originals[ordinal * 2 : ordinal * 2 + 2], type=pa.list_(pa.float32(), 32)),
        )
        table = table.set_column(
            table.schema.get_field_index("embedding_contract"),
            "embedding_contract",
            pa.array([json.dumps(contract)] * 2),
        )
        pq.write_table(table, path)
    manifest = config.root / "manifest.json"
    content = json.loads(manifest.read_text()) | {"embedding_contract": contract}
    manifest.write_text(json.dumps(content))
    revision = hashlib.sha256(manifest.read_bytes()).hexdigest()
    authority.configs["dataset"] = config.model_copy(
        update={"manifest_sha256": revision, "index_type": request.param}
    )
    recipe, space = ExternalSpaceConfig(
        model="historical-producer",
        **(
            {"weights_sha256": "b" * 64}
            if old_space.weights_digest
            else {"dataset_revision": revision}
        ),
        preparation_revision="a" * 40,
        preparation_json=json.dumps({"embedding_contract": contract}),
        dimension=32,
        output="stored-fp32",
        metric="cosine",
    ).contracts()
    profile = RetrievalProfile((space.id,), group_by="representation")
    host.service.recipes.clear()
    host.service.recipes[recipe.id] = recipe
    host.service.spaces.clear()
    host.service.spaces[space.id] = space
    host.service.profiles.clear()
    host.service.profiles[profile.id] = profile
    client = FlatMilvus() if request.param == "FLAT" else Milvus()

    @contextmanager
    def admit(*_args):
        assert request.param == "AISAQ", "CPU FLAT must never request GPU admission"
        client.admitted = True
        try:
            yield
        finally:
            client.admitted = False

    def verify(collection, batch_id, _description):
        assert request.param == "AISAQ", "CPU FLAT must never request GPU proof"
        return {
            "collection": collection,
            "batch_id": batch_id,
            "gpu_constructed": True,
            "segment_ids": [1],
            "bundle_digest": "offline-fixture",
        }

    operator = DatasetCorpus(host.service, client, admit=admit, verify_build=verify)
    host.service.dataset_corpora = operator
    operator.provision("whole", "dataset", space.id, producer="historical-producer")
    return host, principal, space, profile, originals, paths, operator, client


def test_cosine_ranking_scores_queries_and_raw_artifact_readback(cosine_collection):
    host, principal, space, profile, originals, paths, operator, client = cosine_collection
    source_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    list(operator.ingest("whole"))
    operator.build("whole")
    indexed = np.asarray([client.rows[key]["vector"] for key in sorted(client.rows)])
    np.testing.assert_allclose(np.linalg.norm(indexed, axis=1), 1, atol=1e-7)
    query = [1.0] + [0.0] * 31
    result = search(host, principal, space, profile, vector=query, limit=4)
    # Independent oracle uses raw dot products/norms, never the projection helper.
    reference = []
    for raw in originals:
        dot = sum(a * b for a, b in zip(raw, query, strict=True))
        reference.append(1 - dot / (sum(a * a for a in raw) ** 0.5))
    assert sorted(range(4), key=lambda i: reference[i]) == [0, 1, 2, 3]
    assert (
        min(
            range(4),
            key=lambda i: sum((a - b) ** 2 for a, b in zip(originals[i], query, strict=True)),
        )
        == 1
    )  # This fixture detects accidental raw L2 retrieval.
    matches = [item["matches"][0] for item in result["items"]]
    assert [match["score"] for match in matches] == pytest.approx(
        [-value for value in reference], abs=1e-7
    )
    for raw, match in zip(originals, matches, strict=True):
        artifact = host.service.artifact(principal, "whole", match["artifact_id"])
        assert artifact["values"] == raw
        assert (
            np.asarray(artifact["values"], dtype="<f4").tobytes()
            == np.asarray(raw, dtype="<f4").tobytes()
        )
    # Original-vector queries are projected too, so magnitude cannot change rank.
    from_original = search(
        host, principal, space, profile, artifact=matches[0]["artifact_id"], limit=4
    )
    assert [item["id"] for item in from_original["items"]] == [
        item["id"] for item in result["items"]
    ]
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths] == source_hashes
    assert query == [1.0] + [0.0] * 31
    calls = len(client.searches)
    with pytest.raises(ValueError, match="zero-norm"):
        search(host, principal, space, profile, vector=[0.0] * 32)
    assert len(client.searches) == calls


@pytest.mark.parametrize("invalid", [0.0, float("nan"), float("inf")])
def test_invalid_cosine_original_rejected_before_backend_import(cosine_collection, invalid):
    _, _, _, _, _, paths, operator, client = cosine_collection
    table = pq.read_table(paths[0])
    vectors = table["vector"].to_pylist()
    vectors[0] = [invalid] * 32
    table = table.set_column(
        table.schema.get_field_index("vector"),
        "vector",
        pa.array(vectors, type=pa.list_(pa.float32(), 32)),
    )
    pq.write_table(table, paths[0])
    with pytest.raises(ValueError, match="finite"):
        list(operator.ingest("whole"))
    assert not client.rows


def test_projection_is_robust_for_all_nonzero_finite_fp32_magnitudes(cosine_collection):
    _, _, space, _, _, _, _, _ = cosine_collection
    for magnitude in (
        float(np.finfo(np.float32).max),
        float(np.nextafter(np.float32(0), np.float32(1))),
    ):
        original = np.asarray([[magnitude, magnitude] + [0.0] * 30], dtype=np.float32)
        before = original.tobytes()
        projected = _project(space, original)
        assert projected.dtype == np.float32 and original.tobytes() == before
        np.testing.assert_allclose(projected[0, :2], [2**-0.5] * 2, atol=1e-7)
        assert np.isfinite(projected).all()
