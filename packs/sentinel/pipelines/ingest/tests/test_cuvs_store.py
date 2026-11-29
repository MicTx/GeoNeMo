# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the cuVS backend.

Only the search path needs a GPU. Record parsing, payload storage, filter
evaluation, and bitset packing are pure NumPy/Parquet and are covered here so
the backend is not entirely unverified on non-CUDA machines.
"""

from __future__ import annotations

import fcntl
import json
import multiprocessing as mp
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cugeo.pipeline.vectorstore import BACKENDS, DEFAULT_BACKEND, build_vdb, cuvs_store
from cugeo.pipeline.vectorstore.cuvs_store import (
    CuvsUnavailableError,
    CuvsVDB,
    _normalize,
    _pack_bitset,
    _similarity,
)

DIM = 8


def _record(chip_id: str, cloud: float, lat: float, vector=None) -> dict:
    return {
        "document_type": "image",
        "metadata": {
            "embedding": (vector if vector is not None else np.random.default_rng(2026).random(DIM)).tolist(),
            "content": "",
            "content_metadata": {
                "type": "image",
                "page_number": 0,
                "chip_id": chip_id,
                "cloud_cover_pct": cloud,
                "center_lat": lat,
            },
            "source_metadata": {"source_id": f"/tiles/{chip_id}.png", "source_name": f"{chip_id}.png"},
        },
    }


@pytest.fixture
def store(tmp_path) -> CuvsVDB:
    return CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=DIM)


def test_backend_registry_lists_cuvs():
    assert "cuvs" in BACKENDS
    assert DEFAULT_BACKEND == "cuvs"


def test_default_store_uri_follows_backend() -> None:
    from cugeo.pipeline.ingest import DEFAULT_CUVS_URI, DEFAULT_LANCEDB_URI, default_db_uri

    assert default_db_uri("cuvs") == DEFAULT_CUVS_URI
    assert default_db_uri("lancedb") == DEFAULT_LANCEDB_URI


def test_build_vdb_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unknown backend"):
        build_vdb("faiss")


def test_instantiating_satisfies_the_vdb_abc(store):
    from nemo_retriever.common.vdb.adt_vdb import VDB

    assert isinstance(store, VDB)


def test_write_persists_vectors_and_payload(store):
    result = store.write_to_index([[_record("a", 1.0, 42.0), _record("b", 9.0, 43.0)]])

    assert result == {"written": 2, "total_rows": 2}
    payload = store._load_payload()
    assert list(payload["chip_id"]) == ["a", "b"]
    assert store._load_vectors().shape == (2, DIM)


def test_append_vectors_writes_a_fragment_without_nrl_records(store):
    vectors = np.ones((2, DIM), dtype=np.float32)
    rows = [
        {"text": "", "source_id": "a", "center_lat": 1.0, "page_number": 0, "metadata_json": "{}"},
        {"text": "", "source_id": "b", "center_lat": 2.0, "page_number": 1, "metadata_json": "{}"},
    ]

    result = store.append_vectors(vectors, rows)

    assert result == {"written": 2, "total_rows": 2}
    assert store._manifest()["stale"] is True
    assert store._load_vectors().shape == (2, DIM)
    assert list(store._load_payload()["source_id"]) == ["a", "b"]


def test_writes_append_as_separate_fragments(store):
    store.write_to_index([[_record("a", 1.0, 42.0)]])
    store.write_to_index([[_record("b", 2.0, 43.0)]])

    assert store._manifest()["parts"] == 2
    assert store._manifest()["rows"] == 2
    assert list(store._load_payload()["chip_id"]) == ["a", "b"]


def test_writes_leave_the_index_stale_rather_than_rebuilding(store):
    store.write_to_index([[_record("a", 1.0, 42.0)]])

    assert store._manifest()["stale"] is True


def test_stored_vectors_are_unit_length(store):
    store.write_to_index([[_record("a", 1.0, 42.0, vector=np.array([3.0] + [4.0] + [0.0] * (DIM - 2)))]])

    assert np.linalg.norm(store._load_vectors()[0]) == pytest.approx(1.0)


def test_geo_fields_are_promoted_to_filterable_columns(store):
    store.write_to_index([[_record("a", 1.0, 42.0)]])

    payload = store._load_payload()
    assert {"chip_id", "cloud_cover_pct", "center_lat"} <= set(payload.columns)


def test_metadata_json_round_trips_the_full_content_metadata(store):
    store.write_to_index([[_record("a", 1.0, 42.0)]])

    metadata = json.loads(store._load_payload().iloc[0]["metadata_json"])
    assert metadata["chip_id"] == "a"
    assert metadata["type"] == "image"


def test_custom_content_is_merged_when_content_metadata_is_absent(store):
    record = {
        "document_type": "image",
        "metadata": {
            "embedding": np.random.default_rng(2026).random(DIM).tolist(),
            "content": "",
            "custom_content": {"chip_id": "z", "cloud_cover_pct": 3.0},
            "source_metadata": {},
        },
    }
    store.write_to_index([[record]])

    assert store._load_payload().iloc[0]["chip_id"] == "z"


def test_records_without_usable_embeddings_are_dropped(store):
    bad = _record("bad", 1.0, 42.0)
    bad["metadata"]["embedding"] = [0.1, 0.2]  # wrong dimension

    result = store.write_to_index([[bad, _record("good", 1.0, 42.0)]])

    assert result["written"] == 1


def test_bad_embeddings_raise_when_configured_to(tmp_path):
    store = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=DIM, on_bad_vectors="error")
    bad = _record("bad", 1.0, 42.0)
    bad["metadata"]["embedding"] = None

    with pytest.raises(ValueError, match="no usable"):
        store.write_to_index([[bad]])


def test_flat_record_lists_are_accepted(store):
    assert store.write_to_index([_record("a", 1.0, 42.0)])["written"] == 1


def test_overwrite_replaces_only_after_a_successful_write(tmp_path):
    first = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=DIM)
    first.write_to_index([[_record("a", 1.0, 42.0)]])

    second = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=DIM, overwrite=True)

    assert second.create_index()["rows"] == 0
    assert list(first.snapshot()[0]["chip_id"]) == ["a"]
    second.run([_record("replacement", 0, 42)])
    assert list(first.snapshot()[0]["chip_id"]) == ["replacement"]


class TestFiltering:
    def test_where_selects_matching_rows(self, store):
        store.write_to_index([[_record("a", 1.0, 42.0), _record("b", 90.0, 43.0)]])
        payload = store._load_payload()

        mask = store._allowed_mask(payload, "cloud_cover_pct < 5")

        assert list(mask) == [True, False]

    def test_where_spanning_fragments_indexes_positionally(self, store):
        store.write_to_index([[_record("a", 1.0, 42.0)]])
        store.write_to_index([[_record("b", 2.0, 43.0)]])
        payload = store._load_payload()

        mask = store._allowed_mask(payload, "chip_id == 'b'")

        assert list(mask) == [False, True]

    def test_absent_where_means_no_filter(self, store):
        assert store._allowed_mask(store._load_payload(), None) is None

    def test_sql_syntax_fails_with_a_message_naming_the_columns(self, store):
        store.write_to_index([[_record("a", 1.0, 42.0)]])
        payload = store._load_payload()

        with pytest.raises(ValueError, match="pandas query syntax"):
            store._allowed_mask(payload, "cloud_cover_pct < 5 AND chip_id LIKE '%a%'")


class TestBitsetPacking:
    def test_bit_order_is_least_significant_first(self):
        assert _pack_bitset(np.array([True, False, True], dtype=bool)).tolist() == [5]

    def test_mask_spans_multiple_words(self):
        mask = np.zeros(33, dtype=bool)
        mask[32] = True

        assert _pack_bitset(mask).tolist() == [0, 1]

    def test_word_count_covers_every_sample(self):
        assert len(_pack_bitset(np.ones(65, dtype=bool))) == 3

    def test_dtype_is_uint32_as_cuvs_requires(self):
        assert _pack_bitset(np.ones(8, dtype=bool)).dtype == np.uint32


class TestSimilarity:
    def test_identical_unit_vectors_score_one(self):
        assert _similarity(0.0, "sqeuclidean") == pytest.approx(1.0)

    def test_orthogonal_unit_vectors_score_zero(self):
        assert _similarity(2.0, "sqeuclidean") == pytest.approx(0.0)

    def test_opposite_unit_vectors_score_minus_one(self):
        assert _similarity(4.0, "sqeuclidean") == pytest.approx(-1.0)

    def test_inner_product_is_already_a_similarity(self):
        assert _similarity(0.7, "inner_product") == pytest.approx(0.7)


def test_normalize_leaves_zero_vectors_finite():
    assert np.isfinite(_normalize(np.zeros((1, DIM), dtype=np.float32))).all()


def test_retrieval_without_cuvs_installed_explains_why(store):
    try:
        import cuvs  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("cuvs is installed, so the unavailable-path message does not apply")

    store.write_to_index([[_record("a", 1.0, 42.0)]])
    with pytest.raises(CuvsUnavailableError, match="manylinux"):
        store.retrieval([np.random.default_rng(2026).random(DIM).tolist()])


def test_retrieval_on_an_empty_store_returns_empty_hits(store):
    assert store.retrieval([np.random.default_rng(2026).random(DIM).tolist()]) == [[]]


def test_gpu_retrieval_ranks_the_matching_vector(tmp_path) -> None:
    pytest.importorskip("cuvs")
    pytest.importorskip("cupy")
    target = np.zeros(DIM, dtype=np.float32)
    target[0] = 1.0
    other = np.zeros(DIM, dtype=np.float32)
    other[1] = 1.0
    store = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=DIM, overwrite=True)
    store.write_to_index(
        [
            _record("hit", 1.0, 42.0, vector=target),
            _record("miss", 9.0, 41.0, vector=other),
        ]
    )
    hits = store.retrieval([target.tolist()], top_k=1)
    assert hits[0][0]["metadata"]["chip_id"] == "hit"


def test_collection_api_is_explicitly_unsupported(store):
    with pytest.raises(NotImplementedError, match="LanceDB backend"):
        store.create_collection(scope="s", request=None)


def _recipe_row(recipe):
    row = {"metadata_json": "{}"}
    if recipe is not None:
        row["embedding_contract"] = json.dumps(recipe)
    return row


@pytest.mark.parametrize(
    "first,second",
    [
        (None, {"sensor": "l2a", "precision": "fp32"}),
        ({"sensor": "l2a", "precision": "fp32"}, None),
        ({"sensor": "l2a", "precision": "fp32"}, {"sensor": "l2a", "precision": "bf16"}),
        ({"sensor": "l2a", "precision": "fp32"}, {"sensor": "l2a", "precision": "fp16-patch32"}),
        ({"sensor": "l2a"}, {"sensor": "tci"}),
    ],
)
def test_store_rejects_incompatible_recipes_without_changing_fragments(store, first, second):
    vectors = np.ones((1, DIM), dtype=np.float32)
    store.append_vectors(vectors, [_recipe_row(first)])
    before = (store.root / "manifest.json").read_bytes()
    # A second actor must consult the manifest, not an instance-local contract.
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM)
    with pytest.raises(ValueError, match="recipe.*incompatible"):
        other.append_vectors(vectors, [_recipe_row(second)])
    assert (store.root / "manifest.json").read_bytes() == before
    assert not list(store.parts_dir.glob("*.npy"))
    assert len(list(store.parts_dir.glob("*.parquet"))) == 1


def test_store_accepts_matching_recipe_after_reopen(store):
    recipe = {"sensor": "l2a", "precision": "fp32"}
    vectors = np.ones((1, DIM), dtype=np.float32)
    store.append_vectors(vectors, [_recipe_row(recipe)])
    reopened = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM)
    reopened.append_vectors(vectors, [_recipe_row(dict(reversed(list(recipe.items()))))])
    assert reopened._manifest()["rows"] == 2
    assert reopened._manifest()["embedding_contract"] == recipe


def test_mixed_recipe_batch_rejected_before_first_fragment(store):
    with pytest.raises(ValueError, match="mix embedding recipes"):
        store.append_vectors(np.ones((2, DIM)), [_recipe_row(None), _recipe_row({"sensor": "l2a"})])
    assert not list(store.parts_dir.glob("part-*"))
    assert store._manifest()["rows"] == 0


def test_nrl_write_cannot_bypass_recipe_check(store):
    recipe = {"sensor": "l2a"}
    record = _record("a", 0, 42)
    record["metadata"]["content_metadata"]["embedding_contract"] = json.dumps(recipe)
    store.write_to_index([record])
    assert store._manifest()["embedding_contract"] == recipe
    with pytest.raises(ValueError, match="recipe.*incompatible"):
        store.write_to_index([_record("b", 0, 42)])
    assert store._manifest()["rows"] == 1


class _CpuNeighbors:
    """CPU provider boundary for adapter tests; GPU qualification uses real cuVS."""

    IndexParams = SimpleNamespace
    SearchParams = SimpleNamespace
    Index = SimpleNamespace
    Dataset = SimpleNamespace

    def __init__(self, before_build=None):
        self.before_build = before_build
        self.fail_build = False

    def build(self, params_or_data, dataset=None, *, metric=None):
        if self.fail_build:
            raise AssertionError("Building disabled: the persisted cache must serve this search")
        if self.before_build:
            self.before_build()
        if dataset is None:
            dataset = params_or_data
        else:
            metric = params_or_data.metric
        return SimpleNamespace(vectors=np.array(dataset, copy=True), metric=metric)

    @staticmethod
    def search(*args, prefilter=None, filter=None):
        index, queries, k = args[-3:]
        if index.metric == "inner_product":
            distances = queries @ index.vectors.T
            ordering = -distances
        else:
            distances = ((queries[:, None, :] - index.vectors[None, :, :]) ** 2).sum(axis=2)
            ordering = distances.copy()
        bits = prefilter if prefilter is not None else filter
        if bits is not None:
            allowed = np.array([bool(bits[i // 32] & (1 << (i % 32))) for i in range(len(index.vectors))])
            ordering[:, ~allowed] = np.inf
            distances[:, ~allowed] = np.inf
        neighbors = np.argsort(ordering, axis=1)[:, :k]
        return np.take_along_axis(distances, neighbors, axis=1), neighbors

    @staticmethod
    def save(filename, index, *, include_dataset):
        assert include_dataset
        Path(filename).write_text(json.dumps({"vectors": index.vectors.tolist(), "metric": index.metric}))

    @staticmethod
    def load(index, filename, *, out_dataset):
        saved = json.loads(Path(filename).read_text())
        out_dataset.vectors = np.asarray(saved["vectors"], dtype=np.float32)
        index.vectors = out_dataset.vectors
        index.metric = saved["metric"]


def _provider(neighbors):
    return (
        SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray),
        neighbors,
        neighbors,
        SimpleNamespace(from_bitset=lambda bits: bits),
    )


@pytest.fixture
def cpu_provider(monkeypatch):
    provider = _CpuNeighbors()
    monkeypatch.setattr(cuvs_store, "_import_cuvs", lambda: _provider(provider))
    return provider


def _append_worker(uri, barrier, prefix):
    store = CuvsVDB(uri=uri, table_name="chips", vector_dim=DIM)
    barrier.wait(timeout=20)
    for i in range(0, 6, 3):
        store.create_index()
        store.run([_record(f"{prefix}-{i}", i, 42, vector=np.eye(DIM, dtype=np.float32)[i])])
        with store.product_transaction():
            store.run([_record(f"{prefix}-{i + 1}", i + 1, 42, vector=np.eye(DIM, dtype=np.float32)[i + 1])])
            store.append_vectors(
                np.eye(DIM, dtype=np.float32)[i + 2 : i + 3],
                [
                    {
                        "chip_id": f"{prefix}-{i + 2}",
                        "metadata_json": json.dumps({"chip_id": f"{prefix}-{i + 2}"}),
                    }
                ],
            )


def _build_worker(uri, started, release):
    def wait_for_append():
        started.set()
        if not release.wait(timeout=20):
            raise TimeoutError("Concurrent writer did not release index build")

    provider = _CpuNeighbors(wait_for_append)
    cuvs_store._import_cuvs = lambda: _provider(provider)
    store = CuvsVDB(uri=uri, table_name="chips", vector_dim=DIM, index_type="cagra")
    hits = store.retrieval([np.eye(DIM)[0].tolist()], top_k=10)
    assert [hit["metadata"]["chip_id"] for hit in hits[0]] == ["initial"]


def _finish(process):
    process.join(timeout=25)
    assert not process.is_alive(), "Worker did not finish"
    assert process.exitcode == 0


def _stop(processes):
    for process in processes:
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)


def test_parquet_carries_vectors_and_payload_independently(store):
    vectors = np.array([[3, 4, 0, 0, 0, 0, 0, 0], [0, 0, 0, -2, 0, 0, 0, 0]], dtype=np.float32)
    store.append_vectors(vectors, [{"chip_id": "a"}, {"chip_id": "b"}])
    tables = [pq.read_table(path) for path in store.parts_dir.iterdir()]
    table = pa.concat_tables(tables)
    assert table.schema.field("vector").type == pa.list_(pa.float32(), DIM)
    assert table["chip_id"].to_pylist() == ["a", "b"]
    np.testing.assert_allclose(
        table["vector"].to_pylist(), [[0.6, 0.8, 0, 0, 0, 0, 0, 0], [0, 0, 0, -1, 0, 0, 0, 0]], atol=1e-7
    )


def test_uncommitted_orphan_does_not_enter_search(store, cpu_provider):
    store.write_to_index([_record("committed", 0, 42, vector=np.eye(DIM)[0])])
    pq.write_table(
        pa.table({"vector": pa.array([[1.0] * DIM], type=pa.list_(pa.float32(), DIM)), "chip_id": ["orphan"]}),
        store.parts_dir / "part-orphan.parquet",
    )
    hits = store.retrieval([np.ones(DIM).tolist()], top_k=10)
    assert [hit["metadata"]["chip_id"] for hit in hits[0]] == ["committed"]
    assert store._load_vectors().shape == (1, DIM)


@pytest.mark.parametrize("damage", ["missing", "count", "vector_type"])
def test_corrupt_committed_data_fails_closed(store, damage):
    store.write_to_index([_record("a", 0, 42)])
    manifest = json.loads((store.root / "manifest.json").read_text())
    fragment = store.parts_dir / manifest["fragments"][0]
    if damage == "missing":
        fragment.unlink()
        expected = FileNotFoundError
    elif damage == "count":
        manifest["rows"] += 1
        (store.root / "manifest.json").write_text(json.dumps(manifest))
        expected = ValueError
    else:
        table = pq.read_table(fragment)
        table = table.set_column(table.schema.get_field_index("vector"), "vector", pa.array([[1.0] * DIM]))
        pq.write_table(table, fragment)
        expected = ValueError
    with pytest.raises(expected):
        store.retrieval([np.ones(DIM).tolist()])


def test_concurrent_run_and_create_preserve_every_payload_and_vector(store):
    store.create_index()
    context = mp.get_context("spawn")
    barrier = context.Barrier(3)
    processes = [context.Process(target=_append_worker, args=(store.uri, barrier, prefix)) for prefix in ("a", "b")]
    for process in processes:
        process.start()
    try:
        barrier.wait(timeout=20)
        while any(process.is_alive() for process in processes):
            store.create_index()
            manifest = json.loads((store.root / "manifest.json").read_text())
            table_rows = sum(pq.read_metadata(store.parts_dir / name).num_rows for name in manifest["fragments"])
            assert manifest["rows"] == table_rows
        for process in processes:
            _finish(process)
    finally:
        _stop(processes)
    payload, vectors = store._load_payload(), store._load_vectors()
    actual = {row.chip_id: vector.tolist() for row, vector in zip(payload.itertuples(), vectors, strict=True)}
    expected = {f"{prefix}-{i}": np.eye(DIM)[i].tolist() for prefix in ("a", "b") for i in range(6)}
    assert actual == expected
    assert len(payload) == len(expected)


def test_append_during_index_build_cannot_erase_new_generation(store, cpu_provider):
    store.write_to_index([_record("initial", 0, 42, vector=np.eye(DIM)[0])])
    context = mp.get_context("spawn")
    started, release = context.Event(), context.Event()
    process = context.Process(target=_build_worker, args=(store.uri, started, release))
    process.start()
    try:
        assert started.wait(timeout=20)
        store.run([_record("appended", 0, 42, vector=np.eye(DIM)[1])])
        release.set()
        _finish(process)
    finally:
        release.set()
        _stop([process])
    assert store._manifest()["stale"]
    hits = store.retrieval([np.eye(DIM)[1].tolist()], top_k=2)[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["appended", "initial"]


def test_manifest_replace_failure_rolls_back_product(store, monkeypatch):
    store.run([_record("initial", 0, 42)])
    original = cuvs_store.os.replace

    def fail_manifest(source, destination):
        if Path(destination).name == "manifest.json":
            raise OSError("injected manifest publication failure")
        return original(source, destination)

    monkeypatch.setattr(cuvs_store.os, "replace", fail_manifest)
    with pytest.raises(OSError):
        with store.product_transaction():
            store.run([_record("uncommitted-a", 0, 42)])
            store.run([_record("uncommitted-b", 0, 42)])
    assert list(store._load_payload()["chip_id"]) == ["initial"]
    assert sorted(path.name for path in store.parts_dir.iterdir()) == store._manifest()["fragments"]
    assert not list(store.root.glob(".product-*"))
    assert not list(store.root.glob(".manifest-*"))


def test_product_publishes_both_append_surfaces_only_on_success(store, cpu_provider):
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM)
    with store.product_transaction() as transaction:
        transaction.write_to_index([_record("nrl", 0, 42, vector=np.eye(DIM)[0])])
        transaction.append_vectors(np.eye(DIM)[1:2], [{"chip_id": "direct", "metadata_json": '{"chip_id":"direct"}'}])
        assert other.retrieval([np.eye(DIM)[0].tolist()]) == [[]]
        assert store.retrieval([np.eye(DIM)[0].tolist()]) == [[]]
    assert list(other._load_payload()["chip_id"]) == ["nrl", "direct"]
    np.testing.assert_array_equal(other._load_vectors(), np.eye(DIM)[:2])
    assert not list(store.root.glob(".product-*"))


@pytest.mark.parametrize("surface", ["direct", "nrl"])
def test_product_row_totals_use_entry_snapshot_and_include_staged_rows(store, surface):
    """product_transaction totals include its entry snapshot and staged batches."""
    vectors = np.eye(DIM, dtype=np.float32)[:5]
    chip_ids = ["initial", "product-a", "concurrent", "product-b", "next-product"]

    def append(target, index=None):
        if surface == "nrl":
            records = [] if index is None else [_record(chip_ids[index], 0, 42, vector=vectors[index])]
            return target.write_to_index(records)
        rows = [] if index is None else [{"chip_id": chip_ids[index]}]
        batch = vectors[:0] if index is None else vectors[index : index + 1]
        return target.append_vectors(batch, rows)

    append(store, 0)
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM)
    with store.product_transaction():
        assert append(store, 1) == {"written": 1, "total_rows": 2}
        assert append(store) == {"written": 0, "total_rows": 2}
        append(other, 2)
        assert append(store, 3) == {"written": 1, "total_rows": 3}
        assert append(store) == {"written": 0, "total_rows": 3}
    assert append(store) == {"written": 0, "total_rows": 4}
    with store.product_transaction():
        assert append(store, 4) == {"written": 1, "total_rows": 5}
    payload, actual = store.snapshot()
    expected_order = [0, 2, 1, 3, 4]
    assert payload["chip_id"].tolist() == [chip_ids[index] for index in expected_order]
    np.testing.assert_array_equal(actual, vectors[expected_order])


def test_failed_product_leaves_only_concurrent_commits(store, cpu_provider):
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM)
    with pytest.raises(MemoryError):
        with store.product_transaction():
            store.run([_record("failed", 0, 42)])
            other.run([_record("concurrent", 0, 42, vector=np.eye(DIM)[0])])
            raise MemoryError("injected product resource failure")
    hits = store.retrieval([np.eye(DIM)[0].tolist()])[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["concurrent"]
    assert not list(store.root.glob(".product-*"))


def test_product_commit_rechecks_recipe_against_concurrent_writer(store):
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM)
    with pytest.raises(ValueError):
        with store.product_transaction():
            store.append_vectors(np.eye(DIM)[:1], [_recipe_row({"sensor": "l2a"})])
            other.append_vectors(np.eye(DIM)[1:2], [_recipe_row({"sensor": "tci"})])
    assert store._manifest()["embedding_contract"] == {"sensor": "tci"}
    np.testing.assert_array_equal(store._load_vectors(), np.eye(DIM)[1:2])
    assert not list(store.root.glob(".product-*"))


def test_product_rejects_mixed_batches_and_nested_transactions(store):
    with pytest.raises(ValueError):
        with store.product_transaction():
            store.append_vectors(np.eye(DIM)[:1], [_recipe_row({"sensor": "l2a"})])
            store.append_vectors(np.eye(DIM)[1:2], [_recipe_row(None)])
    with pytest.raises(RuntimeError):
        with store.product_transaction(), store.product_transaction():
            pass
    assert store._load_payload().empty
    assert not list(store.root.glob(".product-*"))


def test_empty_product_does_not_publish(store):
    with store.product_transaction():
        pass
    assert store._load_payload().empty
    assert not list(store.root.glob(".product-*"))


@pytest.mark.parametrize("metric", ["sqeuclidean", "inner_product"])
@pytest.mark.parametrize("index_type", ["brute_force", "cagra"])
def test_search_matches_independent_cosine_oracle(tmp_path, cpu_provider, metric, index_type):
    rng = np.random.default_rng(953)
    vectors = rng.normal(size=(80, DIM)).astype(np.float32)
    queries = rng.normal(size=(3, DIM)).astype(np.float32)
    store = CuvsVDB(uri=str(tmp_path), vector_dim=DIM, metric=metric, index_type=index_type)
    store.write_to_index([_record(str(i), i % 7, 42, vector=vector) for i, vector in enumerate(vectors)])
    cosine = (queries.astype(float) @ vectors.astype(float).T) / (
        np.linalg.norm(queries.astype(float), axis=1)[:, None] * np.linalg.norm(vectors.astype(float), axis=1)[None, :]
    )
    allowed = np.arange(len(vectors)) % 7 < 2
    cosine[:, ~allowed] = -np.inf
    expected = np.argsort(-cosine, axis=1)[:, :5]
    for hits, indices, scores in zip(
        store.retrieval(queries.tolist(), top_k=5, where="cloud_cover_pct < 2"), expected, cosine, strict=True
    ):
        assert [hit["metadata"]["chip_id"] for hit in hits] == [str(index) for index in indices]
        np.testing.assert_allclose([hit["_score"] for hit in hits], scores[indices], atol=2e-6, rtol=0)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "l2_expanded", "unknown"])
def test_uncalibrated_metrics_rejected_before_persistence(tmp_path, metric):
    with pytest.raises(ValueError):
        CuvsVDB(uri=str(tmp_path), metric=metric)
    assert not list(tmp_path.iterdir())


def test_filter_rechecks_provider_neighbors_and_finite_distances(store, cpu_provider, monkeypatch):
    store.run([_record(str(i), i, 42) for i in range(6)])
    monkeypatch.setattr(
        cpu_provider,
        "search",
        lambda *args, **kwargs: (
            np.array([[0.0, 0.1, np.inf, np.nan, -np.inf, 0.5, 0.6, 0.7]]),
            np.array([[0, 1, 2, 3, 4, 5, -1, 100]]),
        ),
    )
    hits = store.retrieval([np.eye(DIM)[0].tolist()], top_k=8, where="cloud_cover_pct != 1")[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["0", "5"]
    np.testing.assert_allclose([hit["_score"] for hit in hits], [1, 0.75])


def test_sparse_filter_returns_only_matching_rows(store, cpu_provider):
    store.run([_record(str(i), i, 42) for i in range(40)])
    hits = store.retrieval([np.eye(DIM)[0].tolist()], top_k=50, where="cloud_cover_pct < 2")[0]
    assert sorted(hit["metadata"]["chip_id"] for hit in hits) == ["0", "1"]


def test_live_reader_refreshes_payload_filter_and_index(store, cpu_provider):
    store.run([_record("old", 9, 42, vector=np.eye(DIM)[0])])
    assert store.retrieval([np.eye(DIM)[0].tolist()])[0][0]["metadata"]["chip_id"] == "old"
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM)
    other.run([_record("new", 0, 42, vector=np.eye(DIM)[1])])
    hits = store.retrieval([np.eye(DIM)[1].tolist()], where="cloud_cover_pct < 2")[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["new"]


def test_live_reader_refreshes_after_same_size_overwrite(store, cpu_provider):
    store.run([_record("old", 0, 42, vector=np.eye(DIM)[0])])
    store.retrieval([np.eye(DIM)[0].tolist()])
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM, overwrite=True)
    other.run([_record("replacement", 0, 42, vector=np.eye(DIM)[1])])
    hits = store.retrieval([np.eye(DIM)[1].tolist()])[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["replacement"]
    assert hits[0]["_score"] == pytest.approx(1)


def test_reopened_cagra_uses_saved_index_without_building(store, cpu_provider):
    store.index_type = "cagra"
    store.run([_record("persisted", 0, 42, vector=np.eye(DIM)[0])])
    store.retrieval([np.eye(DIM)[0].tolist()])
    reopened = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM, index_type="cagra")
    cpu_provider.fail_build = True
    hits = reopened.retrieval([np.eye(DIM)[0].tolist()])[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["persisted"]
    assert hits[0]["_score"] == pytest.approx(1)


def test_appending_invalidates_saved_index(store, cpu_provider):
    store.index_type = "cagra"
    store.run([_record("old", 0, 42, vector=np.eye(DIM)[0])])
    store.retrieval([np.eye(DIM)[0].tolist()])
    store.run([_record("new", 0, 42, vector=np.eye(DIM)[1])])
    reopened = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM, index_type="cagra")
    hits = reopened.retrieval([np.eye(DIM)[1].tolist()], top_k=1)[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["new"]


@pytest.mark.parametrize("index_type", ["brute_force", "cagra"])
def test_gpu_filtered_search_against_numpy_oracle_and_reopen(tmp_path, monkeypatch, index_type):
    """On-demand GPU reference check; needs the cuVS extra and a CUDA device."""
    pytest.importorskip("cuvs", reason="cuVS GPU extra is unavailable")
    cp = pytest.importorskip("cupy", reason="CuPy GPU extra is unavailable")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("CUDA device is unavailable")
    rng = np.random.default_rng(953)
    vectors = rng.normal(size=(512, DIM)).astype(np.float32)
    queries = vectors[[1, 11, 21]]
    store = CuvsVDB(
        uri=str(tmp_path),
        vector_dim=DIM,
        index_type="auto",
        brute_force_max_rows=1 if index_type == "cagra" else len(vectors),
    )
    store.write_to_index([_record(str(i), i % 10, 42, vector=vector) for i, vector in enumerate(vectors)])
    cosine = queries.astype(float) @ vectors.astype(float).T
    cosine /= np.linalg.norm(queries.astype(float), axis=1)[:, None] * np.linalg.norm(vectors.astype(float), axis=1)
    cosine[:, np.arange(len(vectors)) % 10 >= 2] = -np.inf
    expected = np.argsort(-cosine, axis=1)[:, :5]
    for hits, indices, scores in zip(
        store.retrieval(queries.tolist(), top_k=5, where="cloud_cover_pct < 2"), expected, cosine, strict=True
    ):
        assert [hit["metadata"]["chip_id"] for hit in hits] == [str(i) for i in indices]
        np.testing.assert_allclose([hit["_score"] for hit in hits], scores[indices], atol=2e-5, rtol=0)
    if index_type == "cagra":
        from cuvs.neighbors import cagra

        def no_build(*args, **kwargs):
            raise AssertionError("A current saved index must be loaded")

        monkeypatch.setattr(cagra, "build", no_build)
        reopened = CuvsVDB(uri=str(tmp_path), vector_dim=DIM, brute_force_max_rows=1)
        assert [hit["metadata"]["chip_id"] for hit in reopened.retrieval([queries[0].tolist()], top_k=1)[0]] == ["1"]


def test_reader_sees_committed_manifest_during_serialization(store, monkeypatch):
    store.run([_record("initial", 0, 42)])
    before = (store.root / "manifest.json").read_bytes()
    dump = cuvs_store.json.dump
    observed = []

    def observe_partial_write(value, handle, **kwargs):
        handle.write('{"rows":')
        handle.flush()
        observed.append((store.root / "manifest.json").read_bytes())
        handle.seek(0)
        handle.truncate()
        return dump(value, handle, **kwargs)

    monkeypatch.setattr(cuvs_store.json, "dump", observe_partial_write)
    store.run([_record("appended", 0, 42)])
    assert observed
    assert all(content == before for content in observed)
    assert list(store._load_payload()["chip_id"]) == ["initial", "appended"]


def test_fragment_move_failure_rolls_back_product(store, monkeypatch):
    store.run([_record("initial", 0, 42)])
    replace = cuvs_store.os.replace
    moved = []

    def fail_second_fragment(source, destination):
        if Path(destination).suffix == ".parquet":
            if moved:
                raise OSError("injected fragment publication failure")
            moved.append(destination)
        return replace(source, destination)

    monkeypatch.setattr(cuvs_store.os, "replace", fail_second_fragment)
    with pytest.raises(OSError):
        with store.product_transaction():
            store.run([_record("uncommitted-a", 0, 42)])
            store.run([_record("uncommitted-b", 0, 42)])
    assert list(store._load_payload()["chip_id"]) == ["initial"]
    assert sorted(path.name for path in store.parts_dir.iterdir()) == store._manifest()["fragments"]
    assert not list(store.root.glob(".product-*"))


@pytest.mark.parametrize("options", [{"vector_dim": DIM + 1}, {"metric": "inner_product"}])
def test_store_dimension_and_metric_guard_preserves_committed_rows(store, options):
    store.run([_record("original", 0, 42, vector=np.eye(DIM)[0])])
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, **{"vector_dim": DIM, **options})
    with pytest.raises(ValueError):
        other.append_vectors(np.ones((1, other.vector_dim)), [{"chip_id": "incompatible"}])
    with pytest.raises(ValueError):
        other.create_index()
    assert list(store._load_payload()["chip_id"]) == ["original"]
    np.testing.assert_array_equal(store._load_vectors(), np.eye(DIM)[:1])


def test_missing_index_cache_rebuilds_from_parquet(store, cpu_provider):
    store.index_type = "cagra"
    store.run([_record("stored", 0, 42, vector=np.eye(DIM)[0])])
    store.retrieval([np.eye(DIM)[0].tolist()])
    (store.root / store._manifest()["index_cache"]["file"]).unlink()
    reopened = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM, index_type="cagra")
    hits = reopened.retrieval([np.eye(DIM)[0].tolist()])[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["stored"]


def test_recreate_forces_index_rebuild(store, cpu_provider):
    store.index_type = "cagra"
    store.run([_record("stored", 0, 42, vector=np.eye(DIM)[0])])
    store.retrieval([np.eye(DIM)[0].tolist()])
    cpu_provider.fail_build = True
    with pytest.raises(AssertionError):
        store.create_index(recreate=True)


@pytest.mark.parametrize("failure", ["reserved_column", "bad_shape", "bad_nrl_vector"])
def test_caught_failed_staged_write_cannot_commit_a_partial_product(store, failure):
    with pytest.raises(RuntimeError):
        with store.product_transaction():
            store.run([_record("partial", 0, 42)])
            with pytest.raises(ValueError):
                if failure == "reserved_column":
                    store.append_vectors(np.eye(DIM)[:1], [{"vector": "reserved"}])
                elif failure == "bad_shape":
                    store.append_vectors(np.eye(DIM)[:2], [{"chip_id": "bad"}])
                else:
                    store.on_bad_vectors = "error"
                    record = _record("bad", 0, 42)
                    record["metadata"]["embedding"] = None
                    store.write_to_index([record])
    assert store._load_payload().empty
    assert not list(store.root.glob(".product-*"))
    store.run([_record("recovery", 0, 42)])
    assert list(store._load_payload()["chip_id"]) == ["recovery"]


@pytest.mark.parametrize("metric", ["sqeuclidean", "inner_product"])
@pytest.mark.parametrize("zero_query", [False, True])
def test_search_scores_zero_vectors_and_keeps_duplicate_hits(store, cpu_provider, metric, zero_query):
    store.metric = metric
    vectors = np.vstack([np.zeros(DIM), np.eye(DIM)[0], np.eye(DIM)[0], -np.eye(DIM)[0], np.eye(DIM)[1]])
    store.run([_record(str(i), 0, 42, vector=vector) for i, vector in enumerate(vectors)])
    query = np.zeros(DIM) if zero_query else np.eye(DIM)[0]
    hits = store.retrieval([query.tolist()], top_k=10)[0]
    if metric == "inner_product":
        expected = [0, 0, 0, 0, 0] if zero_query else [0, 1, 1, -1, 0]
    else:
        expected = [1, 0.5, 0.5, 0.5, 0.5] if zero_query else [0.5, 1, 1, -1, 0]
    assert {hit["metadata"]["chip_id"]: hit["_score"] for hit in hits} == pytest.approx(
        {str(i): value for i, value in enumerate(expected)}
    )
    assert len(hits) == len(vectors)


def test_extreme_finite_vectors_normalize_without_overflow_or_clamping(store):
    vectors = np.zeros((3, DIM), dtype=np.float32)
    vectors[0, 0] = 1e-40
    vectors[1, :2] = 3e38
    store.append_vectors(vectors, [{"chip_id": str(i)} for i in range(len(vectors))])
    expected = np.zeros((3, DIM))
    expected[0, 0] = 1
    expected[1, :2] = 1 / np.sqrt(2)
    np.testing.assert_allclose(store._load_vectors(), expected, atol=1e-7)


def test_zero_limit_empty_query_and_empty_filter_need_no_gpu(store):
    store.run([_record("stored", 0, 42)])
    assert store.retrieval([], top_k=1) == []
    assert store.retrieval([np.eye(DIM)[0].tolist()], top_k=0) == [[]]
    assert store.retrieval([np.eye(DIM)[0].tolist()], where="cloud_cover_pct > 100") == [[]]


def test_changed_build_configuration_rebuilds_instead_of_loading_cache(store, cpu_provider, monkeypatch):
    store.index_type = "cagra"
    store.run([_record("stored", 0, 42, vector=np.eye(DIM)[0])])
    store.retrieval([np.eye(DIM)[0].tolist()])

    def incompatible_load(filename):
        raise AssertionError("Cache from a different build configuration must not be loaded")

    monkeypatch.setattr(cpu_provider, "load", incompatible_load)
    reopened = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM, index_type="cagra", graph_degree=32)
    hits = reopened.retrieval([np.eye(DIM)[0].tolist()])[0]
    assert [hit["metadata"]["chip_id"] for hit in hits] == ["stored"]


def _paused_publication_worker(uri, started, release):
    replace = cuvs_store.os.replace

    def pause_manifest(source, destination):
        if Path(destination).name == "manifest.json":
            started.set()
            if not release.wait(timeout=20):
                raise TimeoutError("Concurrent writer did not release publication")
        return replace(source, destination)

    cuvs_store.os.replace = pause_manifest
    store = CuvsVDB(uri=uri, table_name="chips", vector_dim=DIM)
    store.run([_record("paused", 0, 42, vector=np.eye(DIM)[0])])


def test_competing_publications_cannot_lose_a_committed_append(store):
    """Force overlapping publication when the store admits a competing writer."""
    store.run([_record("initial", 0, 42, vector=np.eye(DIM)[2])])
    context = mp.get_context("spawn")
    started, release = context.Event(), context.Event()
    process = context.Process(target=_paused_publication_worker, args=(store.uri, started, release))
    process.start()
    try:
        assert started.wait(timeout=20)
        with (store.root / ".write.lock").open("a+") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                serialized = True
            else:
                serialized = False
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        if serialized:
            release.set()
            _finish(process)
        store.run([_record("competing", 0, 42, vector=np.eye(DIM)[1])])
        release.set()
        _finish(process)
    finally:
        release.set()
        _stop([process])
    payload, vectors = store._load_payload(), store._load_vectors()
    actual = {row.chip_id: vector.tolist() for row, vector in zip(payload.itertuples(), vectors, strict=True)}
    assert actual == {
        "initial": np.eye(DIM)[2].tolist(),
        "paused": np.eye(DIM)[0].tolist(),
        "competing": np.eye(DIM)[1].tolist(),
    }


def test_public_snapshot_retains_aligned_identity_after_overwrite(store):
    original = np.eye(DIM, dtype=np.float32)[0:1]
    replacement = np.eye(DIM, dtype=np.float32)[1:2]
    store.append_vectors(original, [{"chip_id": "old"}])
    payload, vectors = store.snapshot()
    other = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM, overwrite=True)
    other.append_vectors(replacement, [{"chip_id": "new"}])
    assert payload["chip_id"].tolist() == ["old"]
    np.testing.assert_array_equal(vectors, original)
    current_payload, current_vectors = store.snapshot()
    assert current_payload["chip_id"].tolist() == ["new"]
    np.testing.assert_array_equal(current_vectors, replacement)


@pytest.mark.parametrize("surface", ["api", "cli"])
def test_stored_chip_search_matches_vector_oracle(tmp_path, cpu_provider, monkeypatch, surface):
    """Merge tier: real Parquet, lookup, filtering, scoring and hit formatting."""
    import httpx
    from typer.testing import CliRunner

    from cugeo.pipeline.cli import app
    from cugeo.pipeline.query import search

    def unexpected_embedding(*args, **kwargs):
        pytest.fail("Stored-vector search must not call an embedding endpoint")

    monkeypatch.setattr(httpx.Client, "post", unexpected_embedding)
    rng = np.random.default_rng(17)
    vectors = rng.normal(size=(12, 1024)).astype(np.float32)
    rows = [
        {
            "chip_id": f"scene:{i}",
            "source_id": f"/tiles/{i}.xml",
            "source_name": f"{i}.xml",
            "cloud_cover_pct": i % 3,
            "metadata_json": json.dumps({
                "chip_id": f"scene:{i}", "center_lat": 42 + i / 10, "center_lon": -71.25,
                "chip_row": i * 256, "chip_col": 512, "chip_size": 256, "gsd": 10,
                "view": "10m", "sensing_time": "2026-09-12T15:37:11Z", "mgrs_tile": "19TCG",
                "bbox_wkt": "POLYGON((-72 42,-71 42,-71 43,-72 43,-72 42))",
            }),
        }
        for i in range(len(vectors))
    ]
    store = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=1024)
    store.append_vectors(vectors, rows)
    reference = vectors.astype(np.float64)
    reference /= np.linalg.norm(reference, axis=1)[:, None]
    scores = reference @ reference[2]
    scores[np.arange(len(vectors)) % 3 >= 2] = -np.inf
    expected = np.argsort(-scores)[:3]
    if surface == "api":
        hits = search(chip_id="scene:2", db_uri=str(tmp_path), table_name="chips", top_k=3,
                      where="cloud_cover_pct < 2")
        assert [hit.chip_id for hit in hits] == [f"scene:{i}" for i in expected]
        np.testing.assert_allclose([hit.score for hit in hits], scores[expected], atol=2e-6, rtol=0)
        for rank, (hit, i) in enumerate(zip(hits, expected, strict=True), start=1):
            assert hit.rank == rank
            assert hit.source_id == f"/tiles/{i}.xml"
            assert hit.source_name == f"{i}.xml"
            assert hit.chip_file == f"scene:{i}"
            assert (hit.center_lat, hit.center_lon) == (42 + i / 10, -71.25)
            assert (hit.chip_row, hit.chip_col, hit.chip_size, hit.gsd) == (i * 256, 512, 256, 10)
            assert (hit.view, hit.mgrs_tile) == ("10m", "19TCG")
            assert hit.sensing_date == hit.sensing_time == "2026-09-12T15:37:11Z"
            assert hit.bbox_wkt == "POLYGON((-72 42,-71 42,-71 43,-72 43,-72 42))"
            assert hit.map_url.endswith(f"/{42 + i / 10:.5f}/-71.25000")
    else:
        result = CliRunner().invoke(app, [
            "--no-log-file", "search", "--chip-id", "scene:2", "--db-uri", str(tmp_path),
            "--table", "chips", "--top-k", "3", "--where", "cloud_cover_pct < 2",
        ])
        assert result.exit_code == 0, result.output
        lines = result.output.splitlines()
        assert lines[0] == 'Top 3 chips for "scene:2":'
        assert lines[2:] == [
            f"{rank:>2}. scene:{i}  score={scores[i]:.4f}  ({42 + i / 10:.4f}, -71.2500)  "
            f"https://www.openstreetmap.org/#map=13/{42 + i / 10:.5f}/-71.25000"
            for rank, i in enumerate(expected, start=1)
        ]


@pytest.mark.parametrize("surface", ["api", "cli"])
def test_stored_chip_search_preserves_dimension_guard(tmp_path, surface):
    from typer.testing import CliRunner

    from cugeo.pipeline.cli import app
    from cugeo.pipeline.query import search

    store = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=2)
    store.append_vectors(np.array([[1, 0]], dtype=np.float32), [{"chip_id": "stored"}])
    if surface == "api":
        with pytest.raises(ValueError):
            search(chip_id="stored", db_uri=str(tmp_path), table_name="chips")
    else:
        result = CliRunner().invoke(app, [
            "--no-log-file", "search", "--chip-id", "stored", "--db-uri", str(tmp_path), "--table", "chips",
        ])
        assert result.exit_code == 2
    payload, vectors = store.snapshot()
    assert payload["chip_id"].tolist() == ["stored"]
    np.testing.assert_array_equal(vectors, [[1, 0]])


@pytest.mark.parametrize("identity", ["", "missing"])
def test_stored_chip_lookup_requires_existing_identity(store, identity):
    from cugeo.pipeline.query import QueryError, search

    store.append_vectors(np.eye(DIM)[:1], [{"chip_id": "stored"}])
    with pytest.raises(QueryError):
        search(chip_id=identity, db_uri=store.uri, table_name=store.table_name, vector_dim=DIM)


def test_gpu_stored_chip_search_matches_numpy_after_append(tmp_path):
    """On-demand: public search over real Parquet/cuVS, with an independent vector oracle."""
    pytest.importorskip("cuvs", reason="cuVS GPU extra is unavailable")
    cp = pytest.importorskip("cupy", reason="CuPy GPU extra is unavailable")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("CUDA device is unavailable")
    from cugeo.pipeline.query import search

    vectors = np.random.default_rng(161).normal(size=(32, DIM)).astype(np.float32)
    store = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=DIM)
    for stop in (16, 32):
        start = stop - 16
        store.write_to_index([[
            _record(f"chip:{i}", i % 3, float(i), vector=vectors[i]) for i in range(start, stop)
        ]])
        normalized = vectors[:stop].astype(np.float64)
        normalized /= np.linalg.norm(normalized, axis=1)[:, None]
        scores = normalized @ normalized[2]
        scores[np.arange(stop) % 3 >= 2] = -np.inf
        expected = np.argsort(-scores)[:5]
        hits = search(chip_id="chip:2", vector_dim=DIM, db_uri=str(tmp_path), table_name="chips",
                      where="cloud_cover_pct < 2", top_k=5)
        assert [hit.chip_id for hit in hits] == [f"chip:{i}" for i in expected]
        assert [hit.center_lat for hit in hits] == [float(i) for i in expected]
        np.testing.assert_allclose([hit.score for hit in hits], scores[expected], atol=2e-6, rtol=0)


def test_gpu_stored_chip_search_retains_generation_during_concurrent_append(tmp_path, monkeypatch):
    """On demand: lookup and candidates share a generation; the next call sees commits."""
    pytest.importorskip("cuvs", reason="cuVS GPU extra is unavailable")
    cp = pytest.importorskip("cupy", reason="CuPy GPU extra is unavailable")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("CUDA device is unavailable")
    from cugeo.pipeline.query import search

    writer = CuvsVDB(uri=str(tmp_path), table_name="chips", vector_dim=DIM)
    vectors = np.eye(DIM, dtype=np.float32)[:3]
    writer.write_to_index([_record(f"chip:{i}", 0, float(i), vector=vector)
                           for i, vector in enumerate(vectors)])
    read_table = pq.read_table
    published = False

    def read_then_publish(*args, **kwargs):
        nonlocal published
        table = read_table(*args, **kwargs)
        if not published:
            published = True
            writer.write_to_index([_record("late", 0, 99.0, vector=vectors[2])])
        return table

    monkeypatch.setattr(pq, "read_table", read_then_publish)
    options = dict(chip_id="chip:2", vector_dim=DIM, db_uri=str(tmp_path), table_name="chips", top_k=10)

    def observed(hits):
        return {hit.chip_id: (hit.score, hit.center_lat, hit.source_id, hit.source_name) for hit in hits}

    expected = {f"chip:{i}": (float(i == 2), float(i), f"/tiles/chip:{i}.png", f"chip:{i}.png")
                for i in range(3)}
    assert observed(search(**options)) == expected
    expected["late"] = (1.0, 99.0, "/tiles/late.png", "late.png")
    assert observed(search(**options)) == expected


def test_stored_chip_search_empty_candidates(store):
    from cugeo.pipeline.query import search

    store.append_vectors(np.eye(DIM)[:1], [{"chip_id": "stored", "cloud_cover_pct": 100}])
    assert search(chip_id="stored", db_uri=store.uri, table_name=store.table_name,
                  vector_dim=DIM, where="cloud_cover_pct < 2") == []


@pytest.mark.parametrize("transaction", [False, True], ids=["batch", "product"])
@pytest.mark.parametrize("failure", ["parquet", "manifest"])
def test_failed_overwrite_preserves_search_and_can_retry(store, cpu_provider, monkeypatch, transaction, failure):
    store.run([_record("old", 0, 42, vector=np.eye(DIM)[0])])
    assert store.retrieval([np.eye(DIM)[0].tolist()])[0][0]["metadata"]["chip_id"] == "old"
    committed = (store.root / "manifest.json").read_bytes()
    replacement = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=DIM, overwrite=True)
    original_replace = cuvs_store.os.replace

    def fail_parquet(*args, **kwargs):
        raise OSError("injected Parquet write failure")

    def fail_manifest(source, destination):
        if Path(destination).name == "manifest.json":
            raise OSError("injected manifest publication failure")
        return original_replace(source, destination)

    with monkeypatch.context() as boundary:
        if failure == "parquet":
            boundary.setattr(cuvs_store.pq, "write_table", fail_parquet)
        else:
            boundary.setattr(cuvs_store.os, "replace", fail_manifest)
        with pytest.raises(OSError, match="injected"):
            with replacement.product_transaction() if transaction else nullcontext():
                replacement.run([_record("replacement", 0, 42, vector=np.eye(DIM)[1])])
    assert (store.root / "manifest.json").read_bytes() == committed
    assert store.retrieval([np.eye(DIM)[0].tolist()])[0][0]["metadata"]["chip_id"] == "old"
    with replacement.product_transaction() if transaction else nullcontext():
        result = replacement.run([_record("replacement", 0, 42, vector=np.eye(DIM)[1])])
        assert result["total_rows"] == 1
        if transaction:
            assert store.snapshot()[0]["chip_id"].tolist() == ["old"]
    assert store.snapshot()[0]["chip_id"].tolist() == ["replacement"]
    replacement.run([_record("appended", 0, 42, vector=np.eye(DIM)[2])])
    assert store.snapshot()[0]["chip_id"].tolist() == ["replacement", "appended"]


@pytest.mark.parametrize("transaction", [False, True], ids=["batch", "product"])
def test_overwrite_can_replace_dimensions_metric_and_recipe(store, transaction):
    store.append_vectors(np.eye(DIM)[0:1], [{"chip_id": "old", "embedding_contract": '{"model":"old"}'}])
    replacement = CuvsVDB(
        uri=store.uri, table_name=store.table_name, vector_dim=2, metric="inner_product", overwrite=True,
    )
    assert replacement.create_index()["rows"] == 0
    assert replacement.append_vectors(np.empty((0, 2)), [])["written"] == 0
    with pytest.raises(ValueError, match="shape"):
        replacement.append_vectors(np.zeros((1, 3)), [{"chip_id": "invalid"}])
    assert store.snapshot()[0]["chip_id"].tolist() == ["old"]
    with replacement.product_transaction() if transaction else nullcontext():
        result = replacement.append_vectors(
            np.array([[1.0, 0.0]]), [{"chip_id": "new", "embedding_contract": '{"model":"new"}'}],
        )
        assert result["total_rows"] == 1
        if transaction:
            assert store.snapshot()[0]["chip_id"].tolist() == ["old"]
    fresh = CuvsVDB(uri=store.uri, table_name=store.table_name, vector_dim=2, metric="inner_product")
    payload, vectors = fresh.snapshot()
    assert payload["chip_id"].tolist() == ["new"]
    np.testing.assert_array_equal(vectors, [[1.0, 0.0]])
