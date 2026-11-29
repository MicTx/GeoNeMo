# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded native FLAT policy contracts; this offline oracle proves no live performance."""

import gc
import hashlib
import json
import threading
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_retrieval.archive import FORMAT, convert_archive
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.dataset_corpus import DatasetCorpus
from geonemo.knowledge.embedding_retrieval.datasets import (
    DatasetConfig,
    DatasetSources,
    flat_geometry,
)
from geonemo.knowledge.embedding_retrieval.deployment import ExternalSpaceConfig
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.host import RetrievalHost
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile
from test_embedding_retrieval_dataset_corpus import search
from test_embedding_retrieval_dataset_flat import FlatMilvus


class LargeFlatMilvus(FlatMilvus):
    def __init__(self):
        super().__init__()
        self.compactions = 0
        self.ghosts = 7
        self.iterator_closed = False
        self.identity_fault = None

    def compact(self, _name):
        self.compactions += 1
        self.ghosts = 0
        return 17

    def get_compaction_state(self, job):
        assert job == 17
        return "Completed"

    def describe_index(self, *_args):
        return {
            "state": "Finished",
            "index_type": "FLAT",
            "metric_type": "L2",
            "indexed_rows": len(self.rows),
            "pending_index_rows": 0,
        }

    def get_query_segment_info(self, _name, **_kwargs):
        return [
            SimpleNamespace(segmentID=7, num_rows=len(self.rows) + self.ghosts, state=3, indexID=19)
        ]

    def query(self, _name, **kwargs):
        assert kwargs["output_fields"] == ["count(*)"], "large IDs require bounded iterator"
        return [{"count(*)": len(self.rows)}]

    def query_iterator(self, **kwargs):
        assert kwargs["batch_size"] == 4096 and kwargs["output_fields"] == ["id"]
        values = [{"id": key} for key in reversed(self.rows)]
        if self.identity_fault == "missing":
            values.pop()
        elif self.identity_fault == "duplicate":
            values[-1] = values[0]
        elif self.identity_fault == "outside":
            values[-1] = {"id": 2**62}
        pages = iter([values[:511], values[511:], []])

        def close():
            self.iterator_closed = True

        return SimpleNamespace(next=lambda: next(pages), close=close)


def archive(tmp_path, count=1025, dimension=2048):
    header = {
        "format": FORMAT,
        "dataset_id": "dataset",
        "owner_id": "owner",
        "project_id": None,
        "producer": "historical",
        "producer_revision": "a" * 40,
        "model_label": "synthetic-text",
        "legacy_space_id": "old",
        "dimension": dimension,
        "stored_metric": "cosine",
        "stored_output": "raw",
    }
    path = tmp_path / "input.jsonl"
    with path.open("w") as target:
        target.write(json.dumps(header) + "\n")
        for index in range(count):
            vector = [0.0] * dimension
            vector[index % dimension] = 2.0
            target.write(
                json.dumps({"id": str(index), "vector": vector, "payload": {}, "provenance": {}})
                + "\n"
            )
    return path


@pytest.fixture
def large_flat(tmp_path):
    source = archive(tmp_path)
    output = tmp_path / "converted"
    original_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    convert_archive(source, output, run=True, index_type="FLAT")
    configuration = json.loads((output / "retrieval-config-fragment.json").read_text())
    authority = DatasetSources([DatasetConfig(**configuration["datasets"][0])])
    recipe, space = ExternalSpaceConfig(**configuration["external_spaces"][0]).contracts()
    profile = RetrievalProfile((space.id,), group_by="representation")

    def forbidden(*_args):
        pytest.fail("explicit CPU policy must not invoke a model, GPU admission or GPU proof")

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
        authorize=lambda *_: None,
        execution_grant=forbidden,
        admit=forbidden,
        query_admit=forbidden,
        maintenance_admit=lambda _: nullcontext(),
        allow_vector_imports=True,
        external_space_ids={space.id},
    )
    principal = SimpleNamespace(user_id="owner", deployment_id=None, require=lambda _: None)
    client = LargeFlatMilvus()
    operator = DatasetCorpus(host.service, client, admit=forbidden, verify_build=forbidden)
    host.service.dataset_corpora = operator
    operator.provision("whole", "dataset", space.id, producer="historical")
    list(operator.ingest("whole"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_sha
    return host, principal, authority, space, profile, operator, client


def test_large_flat_compacts_replayed_upserts_streams_ids_and_preserves_raw_geometry(
    large_flat, monkeypatch
):
    host, principal, _, space, profile, operator, client = large_flat
    original = operator._vectors
    live = []

    def bounded(*args):
        gc.collect()
        assert sum(reference() is not None for reference in live) <= 1
        source, rows = original(*args)
        assert len(rows) <= 256
        live.append(weakref.ref(rows[0]["vector"]))
        return source, rows

    monkeypatch.setattr(operator, "_vectors", bounded)
    assert operator.build("whole")["state"] == "ready"
    receipt = operator.binding("whole")["receipt"]
    assert receipt["gpu_constructed"] is False
    assert receipt["logical_rows"] == receipt["physical_rows"] == receipt["indexed_rows"] == 1025
    assert receipt["growing_rows"] == receipt["pending_index_rows"] == 0
    assert receipt["self_check_count"] == 3 and client.compactions == 1 and client.iterator_closed
    result = search(host, principal, space, profile, vector=[2.0] + [0.0] * 2047)
    match = result["items"][0]["matches"][0]
    assert match["score"] == 0
    assert (
        host.service.artifact(principal, "whole", match["artifact_id"])["values"]
        == [2.0] + [0.0] * 2047
    )
    operator.build("whole")
    assert client.builds == client.compactions == 1 and client.loads == 2


@pytest.mark.parametrize(
    "fault",
    [
        "indexed",
        "pending",
        "physical",
        "unindexed",
        "self",
        "missing",
        "duplicate",
        "outside",
        "wrong_original",
    ],
)
def test_large_flat_fails_closed_on_counts_id_visibility_and_native_faults(
    large_flat, monkeypatch, fault
):
    _, _, _, _, _, operator, client = large_flat
    if fault in {"indexed", "pending"}:
        original = client.describe_index

        def description(*args):
            value = original(*args)
            value["indexed_rows" if fault == "indexed" else "pending_index_rows"] = 1
            return value

        monkeypatch.setattr(client, "describe_index", description)
    elif fault in {"physical", "unindexed"}:
        original = client.get_query_segment_info

        def segments(*args, **kwargs):
            value = original(*args, **kwargs)
            if fault == "physical":
                value[0].num_rows += 1
            else:
                value[0].indexID = 0
            return value

        monkeypatch.setattr(client, "get_query_segment_info", segments)
    elif fault == "self":
        client.self_matches = False
    elif fault == "wrong_original":
        # A corrupt native index reports zero distance for unrelated coordinates.
        monkeypatch.setattr(
            client,
            "search",
            lambda *_args, **kwargs: [[{"id": 0, "distance": 0.0}] for _ in kwargs["data"]],
        )
    else:
        client.identity_fault = fault
    with pytest.raises(RetrievalError):
        operator.build("whole")
    assert operator.status("whole")["state"] == "building"


def test_large_flat_resumes_same_compaction_job(large_flat, monkeypatch):
    _, _, _, _, _, operator, client = large_flat
    original = client.get_compaction_state
    monkeypatch.setattr(client, "get_compaction_state", lambda _: "Failed")
    with pytest.raises(RetrievalError, match="compaction failed"):
        operator.build("whole")
    assert operator.status("whole")["state"] == "compacting" and client.compactions == 1
    monkeypatch.setattr(client, "get_compaction_state", original)
    operator.build("whole")
    assert client.compactions == 1


@pytest.mark.parametrize("recover", [False, True])
def test_reload_revokes_inflight_reader_even_after_recovery(large_flat, monkeypatch, recover):
    host, principal, _, space, profile, operator, client = large_flat
    operator.build("whole")
    captured = operator.binding("whole")
    entered, release = threading.Event(), threading.Event()
    original = client.search

    def barrier(*args, **kwargs):
        result = original(*args, **kwargs)
        if threading.current_thread().name == "inflight-reader":
            entered.set()
            assert release.wait(20)
        return result

    monkeypatch.setattr(client, "search", barrier)
    outcomes = []

    def reader():
        try:
            search(host, principal, space, profile, vector=[2.0] + [0.0] * 2047)
        except RetrievalError as exc:
            outcomes.append(exc.code)
        else:
            outcomes.append("leaked")

    thread = threading.Thread(target=reader, name="inflight-reader")
    thread.start()
    try:
        assert entered.wait(20)
        client.self_matches = False
        with pytest.raises(RetrievalError):
            operator.build("whole")
        client.self_matches = True
        if recover:
            operator.build("whole")
            assert client.builds == 1
        with pytest.raises(RetrievalError):
            operator.snapshot("whole", captured, profile)
    finally:
        release.set()
        thread.join(20)
    assert not thread.is_alive() and outcomes == ["GENERATION_UNAVAILABLE"]


@pytest.mark.parametrize(
    "rows,dimension,valid",
    [
        (1023, 32, True),
        (1024, 2048, True),
        (250000, 2048, True),
        (250001, 2048, False),
        (1024, 1024, False),
        (0, 2048, False),
        (True, 2048, False),
    ],
)
def test_flat_geometry_is_explicitly_bounded(rows, dimension, valid):
    assert flat_geometry(rows, dimension) is valid


def test_archive_default_unchanged_and_explicit_override_bound(tmp_path):
    source = archive(tmp_path, count=1024)
    convert_archive(source, tmp_path / "default", run=True)
    configuration = json.loads((tmp_path / "default/retrieval-config-fragment.json").read_text())
    assert configuration["datasets"][0]["index_type"] == "AISAQ"
    small = archive(tmp_path, count=3)
    with pytest.raises(ValueError, match="explicit FLAT requires"):
        convert_archive(small, tmp_path / "small", index_type="FLAT")


def test_explicit_converter_rejects_header_before_writing_and_stops_at_row_cap(
    tmp_path, monkeypatch
):
    source = archive(tmp_path, count=1, dimension=32)
    with pytest.raises(ValueError, match="explicit FLAT requires"):
        convert_archive(source, tmp_path / "wrong-dimension", run=True, index_type="FLAT")
    assert not (tmp_path / "wrong-dimension").exists()
    source = archive(tmp_path, count=5)
    with source.open("a") as target:
        target.write("invalid JSON must never be read after the row cap\n")
    monkeypatch.setattr("geonemo.knowledge.embedding_retrieval.archive.FLAT_MAX_ROWS", 4)
    with pytest.raises(ValueError, match="bounded row inventory"):
        convert_archive(source, tmp_path / "over-cap", index_type="FLAT")
