# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Parquet fixtures exercise restartable imports through the common lifecycle."""

import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from geonemo.client.retrieval import RetrievalSearch
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.datasets import DatasetConfig, DatasetSources
from geonemo.knowledge.embedding_retrieval.deployment import ExternalSpaceConfig
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.host import RetrievalHost
from geonemo.knowledge.embedding_retrieval.parquet import (
    fragment_import,
    fragment_metadata,
    import_dataset,
)
from geonemo.knowledge.embedding_retrieval.pipeline import artifact_ref
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile


@pytest.fixture(params=["verified-weights", "producer-snapshot"])
def dataset_host(tmp_path, request):
    root = tmp_path / "dataset"
    (root / "parts").mkdir(parents=True)
    contract = {"encoder": "clay-v1.5", "chip_size": 128, "normalized": True}
    names = ["part-1.parquet", "part-2.parquet"]
    vectors = [[1.0] + [0.0] * 31, [0.0, 1.0] + [0.0] * 30]
    for name in names:
        table = pa.table(
            {
                "vector": pa.array(vectors, type=pa.list_(pa.float32(), 32)),
                "chip_id": [name + "-0", name + "-1"],
                "chip_row": [0, 128],
                "chip_col": [0, 0],
                "chip_size": [128, 128],
                "center_lat": [35.0, 35.1],
                "center_lon": [-100.0, -100.0],
                "embedding_contract": [json.dumps(contract)] * 2,
                "source_id": ["/private/source/MTD_MSIL2A.xml"] * 2,
                "metadata_json": [json.dumps({"product_uri": "/private/source/S2_TEST.SAFE"})] * 2,
            }
        )
        pq.write_table(table, root / "parts" / name)
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"fragments": names, "vector_dim": 32, "embedding_contract": contract, "rows": 4}
        )
    )
    config = DatasetConfig(
        id="dataset", root=root, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    authority = DatasetSources([config])
    recipe, space = ExternalSpaceConfig(
        model="clay-v1.5",
        **(
            {"weights_sha256": "b" * 64}
            if request.param == "verified-weights"
            else {"dataset_revision": config.manifest_sha256}
        ),
        preparation_revision="a" * 40,
        preparation_json=json.dumps({"embedding_contract": contract}),
        dimension=32,
        output="l2-normalized-cls",
    ).contracts()
    profile = RetrievalProfile((space.id,), group_by="representation")

    def forbidden(*args):
        pytest.fail("precomputed import must never invoke a model or provider")

    host = RetrievalHost(
        MemoryRegistry(),
        FilesystemArtifacts(tmp_path / "artifacts"),
        ExactIndex(),
        {"dataset": authority},
        [recipe],
        [space],
        [profile],
        {},
        {},
        authorize=lambda *args: None,
        execution_grant=forbidden,
        admit=forbidden,
        query_admit=forbidden,
        maintenance_admit=lambda _: nullcontext(),
        allow_vector_imports=True,
        external_space_ids={space.id},
    )
    principal = SimpleNamespace(user_id="owner", deployment_id=None, require=lambda _: None)
    return host, principal, authority, recipe, space, profile, vectors


def test_manifest_import_is_restartable_and_keeps_originals_and_chip_metadata(dataset_host):
    host, principal, authority, recipe, space, profile, vectors = dataset_host
    first = list(
        import_dataset(
            host,
            principal,
            "dataset",
            space.id,
            corpus_prefix="imported",
            producer="cugeo",
            limit=1,
        )
    )
    rest = list(
        import_dataset(
            host,
            principal,
            "dataset",
            space.id,
            corpus_prefix="imported",
            producer="cugeo",
            start=1,
            limit=1,
        )
    )
    assert first[0]["next_fragment"] == 1 and rest[0]["next_fragment"] == 2
    before = list(host.service.artifacts.root.iterdir())
    again = list(
        import_dataset(
            host,
            principal,
            "dataset",
            space.id,
            corpus_prefix="imported",
            producer="cugeo",
            limit=2,
        )
    )
    assert [row["job_id"] for row in again] == [first[0]["job_id"], rest[0]["job_id"]]
    assert list(host.service.artifacts.root.iterdir()) == before
    for row in again:
        job = host.lifecycle.job(row["corpus_id"], row["job_id"])
        for i, raw in enumerate(job["receipts"]["artifacts"]):
            ref = artifact_ref(raw)
            assert host.service.artifacts.read(ref, space) == tuple(vectors[i])
            assert "/private/" not in json.dumps(asdict(ref))
            assert json.loads(ref.representation.locator_json)["chip_row"] == i * 128
    assert all(row["state"] == "completed" for row in host.worker.run_once())
    result = host.service.search(
        principal,
        RetrievalSearch(
            corpus_id="imported-000000",
            profile_id=profile.id,
            queries={space.id: {"kind": "vector", "values": vectors[0]}},
        ),
    )
    assert len(result["items"]) == 4 and not result["partial"]
    assert all(item["matches"][0]["origin"] == "external" for item in result["items"])
    assert host.service.snapshot(
        principal, "imported-000000", SimpleNamespace(profile_id=profile.id)
    )


def test_selected_rows_preserve_original_ordinals_and_decode_only_candidates(
    dataset_host, monkeypatch
):
    _, _, authority, recipe, space, _, _ = dataset_host
    args = (authority, "dataset", "part-1.parquet", recipe, space)
    source, whole = fragment_import(*args, producer="cugeo")
    calls = []
    vector = type(space).vector

    def decode(self, values):
        calls.append(len(values))
        return vector(self, values)

    monkeypatch.setattr(type(space), "vector", decode)
    selected_source, selected = fragment_import(*args, producer="cugeo", rows=[1])
    assert selected_source == source and selected.items == [whole.items[1]]
    assert calls == [space.dimension]
    _, reversed_rows = fragment_import(*args, producer="cugeo", rows=[1, 0])
    assert reversed_rows.items == list(reversed(whole.items))
    for invalid in ([2], [-1], [0, 0], [True], []):
        with pytest.raises(RetrievalError, match="row does not exist"):
            fragment_import(*args, producer="cugeo", rows=invalid)


def test_unverified_space_cannot_import_a_different_dataset_snapshot(dataset_host):
    from geonemo.client.retrieval import CorpusCreate, RetrievalSource

    host, principal, authority, recipe, space, _, _ = dataset_host
    source, body = fragment_import(
        authority, "dataset", "part-1.parquet", recipe, space, producer="cugeo"
    )
    other = replace(space, weights_digest=None, compatibility="producer-snapshot:" + "f" * 64)
    host.service.spaces[other.id] = other
    host.service.create_corpus(
        principal, CorpusCreate(id="other", sources=[RetrievalSource(**asdict(source))])
    )
    with pytest.raises(RetrievalError, match="isolated dataset space"):
        host.service.import_vectors(
            principal, "other", body.model_copy(update={"space_id": other.id})
        )
    with host.lifecycle.registry.transaction("other") as tx:
        assert not tx.page("other", "artifact") and not tx.page("other", "job")


def test_metadata_hydration_never_reads_or_decodes_vector_columns(dataset_host, monkeypatch):
    _, _, authority, recipe, space, _, _ = dataset_host
    args = (authority, "dataset", "part-1.parquet", recipe, space)
    source, original = fragment_import(*args, producer="cugeo", rows=[1])
    parquet_file = pq.ParquetFile
    reads = []

    class MetadataOnlyParquet:
        def __init__(self, *args, **kwargs):
            self.parquet = parquet_file(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.parquet, name)

        def read(self, *, columns):
            reads.append(columns)
            assert "vector" not in columns
            return self.parquet.read(columns=columns)

    monkeypatch.setattr(pq, "ParquetFile", MetadataOnlyParquet)
    monkeypatch.setattr(
        type(space), "vector", lambda *args: pytest.fail("metadata decoded a vector")
    )
    resolved, metadata = fragment_metadata(*args, rows=[1])
    assert resolved == source and len(reads) == 1
    assert metadata == [
        {
            "locator_json": original.items[0].locator_json,
            "content_digest": original.items[0].content_digest,
        }
    ]
    for invalid in ([2], [-1], [0, 0], [True], []):
        with pytest.raises(RetrievalError, match="row does not exist"):
            fragment_metadata(*args, rows=invalid)


def test_metadata_and_original_reads_reject_oversized_locators(dataset_host):
    _, _, authority, recipe, space, _, _ = dataset_host
    path = authority.configs["dataset"].root / "parts" / "part-1.parquet"
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("metadata_json"),
        "metadata_json",
        pa.array([json.dumps({"product_uri": "x" * 16384})] * len(table)),
    )
    pq.write_table(table, path)
    args = (authority, "dataset", "part-1.parquet", recipe, space)
    with pytest.raises(ValueError, match="locator exceeds its metadata budget"):
        fragment_metadata(*args, rows=[0])
    with pytest.raises(ValueError, match="locator exceeds its metadata budget"):
        fragment_import(*args, producer="cugeo", rows=[0])


@pytest.mark.parametrize("change", ["contract", "encoding", "norm", "partial", "mutated"])
def test_import_does_not_relabel_incompatible_or_incomplete_data(dataset_host, change):
    host, principal, authority, recipe, space, _, _ = dataset_host
    name = authority.manifest("dataset")["fragments"][0]
    path, _ = authority.fragment("dataset", name)
    if change in {"contract", "encoding", "norm"}:
        table = pq.read_table(path)
        if change == "contract":
            table = table.set_column(
                table.schema.get_field_index("embedding_contract"),
                "embedding_contract",
                pa.array(["{}", "{}"]),
            )
        else:
            table = table.set_column(
                table.schema.get_field_index("vector"),
                "vector",
                pa.array(
                    [[2.0] + [0.0] * 31] * 2,
                    type=pa.list_(pa.float64() if change == "encoding" else pa.float32(), 32),
                ),
            )
        pq.write_table(table, path)
        with pytest.raises(ValueError):
            fragment_import(authority, "dataset", name, recipe, space, producer="cugeo")
    else:
        list(
            import_dataset(
                host,
                principal,
                "dataset",
                space.id,
                corpus_prefix="imported",
                producer="cugeo",
                limit=1,
            )
        )
        source, body = fragment_import(authority, "dataset", name, recipe, space, producer="cugeo")
        if change == "partial":
            with pytest.raises(ValueError, match="vector count"):
                host.service.import_vectors(
                    principal,
                    "imported-000000",
                    body.model_copy(update={"items": body.items[:1], "idempotency_key": "partial"}),
                )
        else:
            path.write_bytes(b"corrupt")
            with pytest.raises(RetrievalError):
                host.service.import_vectors(principal, "imported-000000", body)
