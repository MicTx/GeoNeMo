# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collection-wide queries retain bounded metadata work and authoritative originals."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from geonemo.client.retrieval import RetrievalResult, RetrievalSearch, SnapshotCreate
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.dataset_corpus import DatasetCorpus
from geonemo.knowledge.embedding_retrieval.workload import authorize_sources
from test_embedding_retrieval_parquet import dataset_host  # noqa: F401


class Milvus:
    """Offline collection oracle; it cannot establish AiSAQ/GPU acceptance."""

    def __init__(self):
        self.rows, self.collections, self.searches = {}, set(), []
        self.indexed = True
        self.admitted = False
        self.corrupt_count = False

    def has_collection(self, name):
        return name in self.collections

    def create_schema(self, **kwargs):
        return SimpleNamespace(add_field=lambda *args, **kwargs: None)

    def create_collection(self, name, **kwargs):
        self.collections.add(name)

    def alter_collection_properties(self, name, properties):
        assert properties == {"collection.autocompaction.enabled": "false"}

    def compact(self, name):
        assert self.admitted
        return 1

    def get_compaction_state(self, job_id):
        return "Completed"

    def prepare_index_params(self):
        return SimpleNamespace(add_index=lambda **kwargs: None)

    def create_index(self, name, params, **kwargs):
        assert self.admitted
        assert kwargs.get("sync") is True

    def flush(self, *args, **kwargs):
        assert self.admitted

    def upsert(self, name, rows, **kwargs):
        self.rows.update({row["id"]: row for row in rows})

    def query(self, *args, **kwargs):
        return [{"count(*)": len(self.rows) + int(self.corrupt_count)}]

    def describe_index(self, *args):
        return {
            "state": "Finished" if self.indexed else "InProgress",
            "pending_index_rows": 0 if self.indexed else len(self.rows),
            "indexed_rows": len(self.rows) if self.indexed else 0,
        }

    def load_collection(self, *args, **kwargs):
        pass

    def search(self, name, **kwargs):
        # Model the pinned engine's finite scratch pool, not its ANN quality.
        params = kwargs["search_params"]["params"]
        if params["search_list_size"] + params["beamwidth"] > 256:
            raise RuntimeError("AiSAQ: No free nodes")
        self.searches.append(kwargs)
        query = kwargs["data"][0]
        hits = [
            {
                "id": key,
                "distance": float(
                    sum((a - b) ** 2 for a, b in zip(row["vector"], query, strict=True))
                ),
            }
            for key, row in self.rows.items()
        ]
        return [sorted(hits, key=lambda hit: (hit["distance"], hit["id"]))[: kwargs["limit"]]]


@pytest.fixture
def dataset_collection(dataset_host):  # noqa: F811
    from contextlib import contextmanager

    host, principal, authority, recipe, space, profile, vectors = dataset_host
    client = Milvus()

    @contextmanager
    def admit(*args):
        client.admitted = True
        try:
            yield
        finally:
            client.admitted = False

    def verify(collection, batch_id, description):
        return {
            "collection": collection,
            "batch_id": batch_id,
            "gpu_constructed": True,
            "segment_ids": [1],
            "bundle_digest": "offline-fixture",
        }

    operator = DatasetCorpus(host.service, client, admit=admit, verify_build=verify)
    host.service.dataset_corpora = operator
    operator.provision("whole", "dataset", space.id, producer="cugeo")
    return dataset_host, operator, client


def search(host, principal, space, profile, vector=None, artifact=None, **kwargs):
    return host.service.search(
        principal,
        RetrievalSearch(
            corpus_id="whole",
            profile_id=profile.id,
            queries={
                space.id: {"kind": "artifact", "artifact_id": artifact}
                if artifact
                else {"kind": "vector", "values": vector}
            },
            **kwargs,
        ),
    )


def test_whole_release_search_reads_only_candidates_and_keeps_originals(
    dataset_collection, monkeypatch
):
    (host, principal, authority, recipe, space, profile, vectors), operator, client = (
        dataset_collection
    )
    list(operator.ingest("whole", limit=1))
    with pytest.raises(RetrievalError, match="complete dataset import"):
        operator.build("whole")
    list(operator.ingest("whole"))
    operator.build("whole")
    # Collection-wide retrieval must never capture the bounded source/artifact manifest.
    monkeypatch.setattr(host.service.reader, "_capture", lambda *args: pytest.fail("full scan"))
    result = search(host, principal, space, profile, vector=vectors[0], limit=3)
    RetrievalResult.model_validate(result)
    assert len(client.searches) == 1 and "filter" not in client.searches[0]
    assert len(result["items"]) == 3
    assert len({item["matches"][0]["source"]["source_id"] for item in result["items"]}) == 2
    assert result["coverage"]["searchable_vectors"] == 4 and not result["partial"]
    first = result["items"][0]["matches"][0]
    original = host.service.artifact(principal, "whole", first["artifact_id"])
    assert original["values"] == vectors[0]
    assert original["locator"]["product_name"] == "S2_TEST.SAFE"
    assert "/private" not in str(original)
    assert search(host, principal, space, profile, artifact=first["artifact_id"], limit=1)["items"]
    assert not any(kind == "artifact" for _, kind, _ in host.lifecycle.registry.records)
    snapshot = host.service.snapshot(principal, "whole", SnapshotCreate(profile_id=profile.id))
    assert search(host, principal, space, profile, vector=vectors[0], **snapshot)["snapshot_id"]


@pytest.mark.parametrize("limit", [240, 241, 500])
def test_dataset_result_budget_respects_engine_scratch_capacity(dataset_collection, limit):
    (host, principal, _, _, space, profile, vectors), operator, client = dataset_collection
    list(operator.ingest("whole"))
    operator.build("whole")
    if limit <= 240:
        result = search(host, principal, space, profile, vector=vectors[0], limit=limit)
        assert len(result["items"]) == 4 and not result["partial"]
        assert len(client.searches) == 1
    else:
        with pytest.raises(RetrievalError, match="at most 240 results") as exc:
            search(host, principal, space, profile, vector=vectors[0], limit=limit)
        assert exc.value.code == "BUDGET_EXHAUSTED"
        assert not client.searches


def test_restart_after_upsert_replays_without_duplicate_rows(dataset_collection, monkeypatch):
    _, operator, client = dataset_collection
    save = operator._save
    monkeypatch.setattr(operator, "_save", lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))
    with pytest.raises(OSError):
        list(operator.ingest("whole", limit=1))
    assert operator.status("whole")["next_fragment"] == 0 and len(client.rows) == 2
    monkeypatch.setattr(operator, "_save", save)
    list(operator.ingest("whole"))
    assert len(client.rows) == 4 and operator.status("whole")["vectors"] == 4
    assert list(operator.ingest("whole")) == []


def test_dataset_publication_requires_count_and_gpu_receipt(dataset_collection, monkeypatch):
    _, operator, client = dataset_collection
    list(operator.ingest("whole"))
    verify = operator.verify_build
    monkeypatch.setattr(operator, "verify_build", lambda *args: {})
    with pytest.raises(RetrievalError, match="GPU construction"):
        operator.build("whole")
    assert operator.status("whole")["state"] == "building"
    monkeypatch.setattr(operator, "verify_build", verify)
    client.corrupt_count = True
    with pytest.raises(RetrievalError, match="logical row count"):
        operator.build("whole")
    client.corrupt_count = False
    operator.build("whole")
    monkeypatch.setattr(operator, "admit", lambda *args: pytest.fail("recovery acquired GPU"))
    operator.build("whole")


def test_compaction_resumes_before_index_construction(dataset_collection, monkeypatch):
    _, operator, client = dataset_collection
    list(operator.ingest("whole"))
    monkeypatch.setattr(
        client, "get_compaction_state", lambda job: (_ for _ in ()).throw(ConnectionError())
    )
    monkeypatch.setattr(client, "create_index", lambda *a, **k: pytest.fail("premature build"))
    with pytest.raises(ConnectionError):
        operator.build("whole")
    assert operator.status("whole")["state"] == "compacting"
    monkeypatch.setattr(client, "compact", lambda *a: pytest.fail("duplicate compaction"))
    monkeypatch.setattr(client, "get_compaction_state", lambda job: "Completed")
    monkeypatch.setattr(client, "create_index", lambda *a, **k: None)
    assert operator.build("whole")["state"] == "ready"


def test_dataset_access_revocation_corruption_and_readonly_boundary(dataset_collection):
    (host, principal, authority, recipe, space, profile, vectors), operator, client = (
        dataset_collection
    )
    list(operator.ingest("whole"))
    operator.build("whole")
    denied = SimpleNamespace(grant={"datasets": []})
    with pytest.raises(HTTPException) as error:
        authorize_sources(host.service, denied, "whole")
    assert error.value.status_code == 403
    granted = SimpleNamespace(grant={"datasets": ["dataset"]})
    authorize_sources(host.service, granted, "whole")
    with pytest.raises(RetrievalError, match="host-local"):
        host.service.import_vectors(principal, "whole", None)
    first = host.service.artifact_page(principal, "whole", limit=1)
    second = host.service.artifact_page(principal, "whole", after=first["next_after"], limit=1)
    assert first["items"][0]["artifact_id"] != second["items"][0]["artifact_id"]
    path = authority.configs["dataset"].root / "parts" / "part-1.parquet"
    path.write_bytes(b"corrupt")
    with pytest.raises((RetrievalError, ValueError)):
        search(host, principal, space, profile, vector=vectors[0])
    assert len(client.searches) == 1


def test_no_search_before_publication_and_no_silent_filter_omission(dataset_collection):
    (host, principal, _, _, space, profile, vectors), operator, client = dataset_collection
    list(operator.ingest("whole"))
    with pytest.raises(RetrievalError, match="not published"):
        search(host, principal, space, profile, vector=vectors[0])
    assert not client.searches
    operator.build("whole")
    with pytest.raises(RetrievalError, match="does not support filters"):
        search(
            host,
            principal,
            space,
            profile,
            vector=vectors[0],
            filters=[{"field": "source_id", "op": "eq", "value": "anything"}],
        )
    assert not client.searches


def test_bound_candidate_resolution_and_forged_backend_ids(dataset_collection, monkeypatch):
    (host, principal, _, _, space, profile, vectors), operator, client = dataset_collection
    list(operator.ingest("whole"))
    operator.build("whole")
    original = operator._metadata
    calls = []

    def resolve(*args, **kwargs):
        calls.append(args[1])
        assert len(kwargs["rows"]) == 1
        return original(*args, **kwargs)

    monkeypatch.setattr(operator, "_metadata", resolve)
    search(host, principal, space, profile, vector=vectors[0], limit=1)
    assert calls == [0]
    for hits in (
        [{"id": -1, "distance": 0.0}],
        [{"id": 0, "distance": float("nan")}],
        [{"id": 0, "distance": 0.0}, {"id": 0, "distance": 0.0}],
    ):
        monkeypatch.setattr(client, "search", lambda *args, hits=hits, **kwargs: [hits])
        with pytest.raises(RetrievalError, match="invalid dataset candidate"):
            search(host, principal, space, profile, vector=vectors[0])


def test_search_batches_receipts_and_skips_result_vectors(dataset_collection, monkeypatch):
    (host, principal, _, _, space, profile, vectors), operator, _ = dataset_collection
    list(operator.ingest("whole"))
    operator.build("whole")
    registry = host.lifecycle.registry
    read_many = registry.read_many
    reads = []

    def read(corpus, kind, keys):
        reads.append((kind, list(keys)))
        return read_many(corpus, kind, keys)

    monkeypatch.setattr(registry, "read_many", read)
    monkeypatch.setattr(
        registry, "transaction", lambda *args: pytest.fail("search took a writer transaction")
    )
    monkeypatch.setattr(
        operator, "_fragment", lambda *args, **kwargs: pytest.fail("read result vectors")
    )
    single = search(host, principal, space, profile, vector=vectors[0], limit=1)
    assert reads == [
        ("dataset", ["binding", "visibility"]),
        ("dataset", ["binding"]),
        ("dataset_fragment", ["00000000"]),
    ]
    reads.clear()
    multiple = search(host, principal, space, profile, vector=vectors[0], limit=4)
    assert reads == [
        ("dataset", ["binding", "visibility"]),
        ("dataset", ["binding"]),
        ("dataset_fragment", ["00000000", "00000001"]),
    ]
    assert single["items"] == multiple["items"][:1]


def test_artifact_query_reuses_binding_and_preserves_result_metadata(
    dataset_collection, monkeypatch
):
    (host, principal, _, _, space, profile, vectors), operator, _ = dataset_collection
    list(operator.ingest("whole"))
    operator.build("whole")
    result = search(host, principal, space, profile, vector=vectors[0], limit=4)
    for item in result["items"]:
        match = item["matches"][0]
        original = host.service.artifact(principal, "whole", match["artifact_id"])
        assert {key: original[key] for key in match if key not in {"rank", "score"}} == {
            key: value for key, value in match.items() if key not in {"rank", "score"}
        }
    reads = []
    read_many = host.lifecycle.registry.read_many

    def read(corpus, kind, keys):
        reads.append((kind, list(keys)))
        return read_many(corpus, kind, keys)

    monkeypatch.setattr(host.lifecycle.registry, "read_many", read)
    again = search(
        host, principal, space, profile, artifact=result["items"][0]["matches"][0]["artifact_id"]
    )
    assert again["items"] == result["items"]
    assert reads == [
        ("dataset", ["binding", "visibility"]),
        ("dataset", ["binding"]),
        ("dataset_fragment", ["00000000"]),
        ("dataset_fragment", ["00000000", "00000001"]),
    ]


@pytest.mark.parametrize("change", ["receipt", "source", "permission"])
def test_metadata_search_rechecks_receipts_and_authority(dataset_collection, monkeypatch, change):
    (host, principal, authority, _, space, profile, vectors), operator, _ = dataset_collection
    list(operator.ingest("whole"))
    operator.build("whole")
    if change == "receipt":
        with host.lifecycle.registry.transaction("whole") as tx:
            tx.delete("whole", "dataset_fragment", "00000000")
    else:
        metadata = operator._metadata

        def revoke(*args, **kwargs):
            value = metadata(*args, **kwargs)
            if change == "source":
                path = authority.configs["dataset"].root / "parts" / "part-1.parquet"
                path.write_bytes(b"changed after metadata hydration")
            else:
                # Deterministic access revocation even when tests run as root.
                monkeypatch.setattr(
                    authority,
                    "source",
                    lambda *args: (_ for _ in ()).throw(
                        RetrievalError("SOURCE_UNAVAILABLE", "access revoked")
                    ),
                )
            return value

        monkeypatch.setattr(operator, "_metadata", revoke)
    with pytest.raises(RetrievalError, match="import receipt|changed during search"):
        search(host, principal, space, profile, vector=vectors[0], limit=1)


def test_api_reports_real_dataset_stages_and_full_current_coverage(dataset_collection):
    from fastapi.testclient import TestClient

    from geonemo.core.api.app import create_app
    from geonemo.core.config import Settings

    (host, principal, _, _, space, profile, _), operator, _ = dataset_collection
    list(operator.ingest("whole"))
    operator.build("whole")
    original = host.service.artifact_page(principal, "whole", limit=1)["items"][0]
    runtime = SimpleNamespace(
        settings=Settings(_env_file=None, auth_enabled=False), retrieval_service=host.service
    )
    app = create_app(runtime=runtime)
    app.state.runtime = runtime
    with TestClient(app) as client:
        response = client.post(
            "/v1/retrieval/search",
            json={
                "corpus_id": "whole",
                "profile_id": profile.id,
                "queries": {
                    space.id: {"kind": "artifact", "artifact_id": original["artifact_id"]}
                },
                "require_current": True,
                "limit": 3,
            },
        )
    assert response.status_code == 200
    assert response.json()["coverage"]["searchable_vectors"] == 4
    timings = {
        stage: float(duration)
        for stage, duration in (
            entry.split(";dur=") for entry in response.headers["server-timing"].split(", ")
        )
    }
    assert set(timings) == {"api", "auth", "registry", "query_vector", "ann", "metadata"}
    assert all(0 <= value <= timings["api"] for value in timings.values())
    assert all("/" not in key for key in timings)
