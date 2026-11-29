# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit tiny Milvus FLAT serving has CPU evidence, never fabricated AiSAQ proof."""

from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError, identity
from geonemo.knowledge.embedding_retrieval.dataset_corpus import DatasetCorpus
from test_embedding_retrieval_dataset_corpus import Milvus, search
from test_embedding_retrieval_parquet import dataset_host  # noqa: F401


class FlatMilvus(Milvus):
    """Offline API oracle; real Milvus qualification remains a separate check."""

    def __init__(self):
        super().__init__()
        self.policy = None
        self.flushes = self.builds = self.loads = 0
        self.visible = True
        self.self_matches = True

    def flush(self, *_args, **_kwargs):
        self.flushes += 1

    def compact(self, _name):
        pytest.fail("tiny FLAT must not start AiSAQ compaction")

    def prepare_index_params(self):
        def add(**kwargs):
            self.policy = kwargs

        return SimpleNamespace(add_index=add)

    def create_index(self, _name, _params, **kwargs):
        assert kwargs == {"sync": True}
        self.builds += 1

    def describe_index(self, *_args):
        return {
            "state": "Finished",
            "index_type": "FLAT",
            "metric_type": "L2",
            "indexed_rows": 0,
            "pending_index_rows": len(self.rows),
        }

    def load_collection(self, *_args, **_kwargs):
        self.loads += 1

    def _get_connection(self):
        return self

    def get_query_segment_info(self, _name, **kwargs):
        assert kwargs == {"timeout": 30}
        return [
            SimpleNamespace(
                segmentID=7, num_rows=len(self.rows) if self.visible else 0, state=2, indexID=0
            )
        ]

    def query(self, _name, **kwargs):
        if kwargs["output_fields"] == ["count(*)"]:
            return [{"count(*)": len(self.rows) + int(self.corrupt_count)}]
        assert kwargs["output_fields"] == ["id"]
        return [{"id": key} for key in sorted(self.rows)[: kwargs["limit"]]]

    def search(self, _name, **kwargs):
        assert kwargs["search_params"] == {"metric_type": "L2", "params": {}}
        self.searches.append(kwargs)
        return [
            sorted(
                [
                    {
                        "id": key,
                        "distance": sum(
                            (float(a) - float(b)) ** 2
                            for a, b in zip(row["vector"], query, strict=True)
                        )
                        + (0 if self.self_matches else 1),
                    }
                    for key, row in self.rows.items()
                ],
                key=lambda hit: (hit["distance"], hit["id"]),
            )[: kwargs["limit"]]
            for query in kwargs["data"]
        ]


@pytest.fixture
def flat_collection(dataset_host):  # noqa: F811
    host, _, authority, _, space, _, _ = dataset_host
    authority.configs["dataset"] = authority.configs["dataset"].model_copy(
        update={"index_type": "FLAT"}
    )
    client = FlatMilvus()

    def forbidden(*_args):
        pytest.fail("CPU FLAT reached GPU admission or AiSAQ construction proof")

    operator = DatasetCorpus(host.service, client, admit=forbidden, verify_build=forbidden)
    host.service.dataset_corpora = operator
    operator.provision("whole", "dataset", space.id, producer="cugeo")
    return dataset_host, operator, client


def test_explicit_flat_preserves_originals_and_reports_growing_rows_without_gpu(flat_collection):
    (host, principal, _, _, space, profile, vectors), operator, client = flat_collection
    list(operator.ingest("whole"))
    assert operator.build("whole")["index_type"] == "FLAT"
    assert client.policy == {
        "field_name": "vector",
        "index_type": "FLAT",
        "metric_type": "L2",
        "params": {},
    }
    binding = operator.binding("whole")
    evidence = binding["receipt"]
    assert evidence["gpu_constructed"] is False and evidence["logical_rows"] == 4
    assert evidence["physical_rows"] == evidence["growing_rows"] == 4
    assert evidence["indexed_rows"] == 0 and evidence["pending_index_rows"] == 4
    assert evidence["self_check_count"] == 3
    result = search(host, principal, space, profile, vector=vectors[0], limit=3)
    assert result["coverage"]["searchable_vectors"] == 4 and not result["partial"]
    artifact = result["items"][0]["matches"][0]["artifact_id"]
    assert host.service.artifact(principal, "whole", artifact)["values"] == vectors[0]
    assert search(host, principal, space, profile, artifact=artifact)["items"]
    operator.build("whole")  # Reload and recheck instead of constructing another index.
    assert client.flushes == client.builds == 1 and client.loads == 2


@pytest.mark.parametrize("failure", ["missing", "metric", "visibility", "count", "self"])
def test_flat_publication_requires_its_own_backend_evidence(flat_collection, monkeypatch, failure):
    _, operator, client = flat_collection
    list(operator.ingest("whole"))
    if failure in {"missing", "metric"}:
        original = client.describe_index

        def describe(*args):
            value = original(*args)
            value["index_type" if failure == "missing" else "metric_type"] = "AISAQ"
            return value

        monkeypatch.setattr(client, "describe_index", describe)
    elif failure == "visibility":
        client.visible = False
    elif failure == "count":
        client.corrupt_count = True
    else:
        client.self_matches = False
    with pytest.raises(RetrievalError):
        operator.build("whole")
    assert operator.status("whole")["state"] == "building"


def test_flat_configuration_is_bound_and_does_not_reuse_aisaq_release(flat_collection):
    (host, _, authority, _, space, _, _), operator, client = flat_collection
    flat_release = operator.binding("whole")["release"]
    assert flat_release != identity(
        "dataset",
        ["whole", "dataset", authority.configs["dataset"].manifest_sha256, space.id, "cugeo"],
    )
    authority.configs["dataset"] = authority.configs["dataset"].model_copy(
        update={"index_type": "AISAQ"}
    )
    with pytest.raises(RetrievalError, match="index policy changed"):
        operator.status("whole")
    with pytest.raises(RetrievalError, match="different dataset release"):
        operator.provision("whole", "dataset", space.id, producer="cugeo")
    operator.provision("separate", "dataset", space.id, producer="cugeo")
    assert operator.binding("separate")["release"] != flat_release
    assert len(client.collections) == 2


def test_preexisting_aisaq_binding_retains_original_artifact_identity(dataset_host):  # noqa: F811
    host, _, authority, _, space, _, _ = dataset_host

    def forbidden(*_args):
        pytest.fail("provisioning must not construct an index")

    operator = DatasetCorpus(host.service, Milvus(), admit=forbidden, verify_build=forbidden)
    operator.provision("whole", "dataset", space.id, producer="cugeo")
    expected = identity(
        "dataset",
        ["whole", "dataset", authority.configs["dataset"].manifest_sha256, space.id, "cugeo"],
    )
    with host.lifecycle.registry.transaction("whole") as tx:
        binding = tx.get("whole", "dataset", "binding")
        del binding["index_type"]
        tx.put("whole", "dataset", "binding", binding)
    assert (
        operator.provision("whole", "dataset", space.id, producer="cugeo")["index_type"] == "AISAQ"
    )
    assert operator.binding("whole")["release"] == expected


def test_flat_fails_closed_at_large_inventory_and_on_corrupted_receipt(
    flat_collection, monkeypatch
):
    (host, principal, authority, _, space, profile, vectors), operator, _ = flat_collection
    manifest = authority.manifest
    monkeypatch.setattr(authority, "manifest", lambda dataset: manifest(dataset) | {"rows": 1024})
    with pytest.raises(RetrievalError, match="fewer than 1024"):
        operator.provision("large", "dataset", space.id, producer="cugeo")
    monkeypatch.setattr(authority, "manifest", manifest)
    list(operator.ingest("whole"))
    operator.build("whole")
    with host.lifecycle.registry.transaction("whole") as tx:
        binding = tx.get("whole", "dataset", "binding")
        binding["receipt"]["gpu_constructed"] = True
        tx.put("whole", "dataset", "binding", binding)
    with pytest.raises(RetrievalError, match="CPU FLAT receipt"):
        search(host, principal, space, profile, vector=vectors[0])
