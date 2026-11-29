# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Neutral historical archives preserve stored values and fail closed on scope changes."""

import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from types import SimpleNamespace as N

import numpy as np
import pyarrow.parquet as pq
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from geonemo.client.retrieval import CorpusCreate, RetrievalSearch, SourceResolve
from geonemo.core.access.security import ALL_SCOPES, AccessService, Principal
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.knowledge.embedding_retrieval.archive import FORMAT, convert_archive
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.datasets import DatasetConfig, DatasetSources
from geonemo.knowledge.embedding_retrieval.deployment import ExternalSpaceConfig
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.host import RetrievalHost
from geonemo.knowledge.embedding_retrieval.parquet import fragment_import, import_dataset
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile


def neutral(tmp_path, name="private", *, owner="alice", count=3, metric="cosine"):
    header = {
        "format": FORMAT,
        "dataset_id": name,
        "owner_id": owner,
        "project_id": "project",
        "producer": "historical-export",
        "producer_revision": "a" * 40,
        "model_label": "producer-reported-model",
        "legacy_space_id": "prior-space",
        "dimension": 32,
        "stored_metric": metric,
        "stored_output": "stored-normalized",
    }
    rows = [
        {
            "id": f"/private/original/{index}",
            "vector": [1.0] + [0.0] * 31,
            "payload": {"owner_id": owner, "project_id": "project", "path": "/private/source"},
            "provenance": {"original_locator": "/private/prepared", "model_identity": "unverified"},
        }
        for index in range(count)
    ]
    path = tmp_path / (name + ".jsonl")
    path.write_text("\n".join(json.dumps(value) for value in [header, *rows]) + "\n")
    return path, header, rows


def test_neutral_archive_preserves_originals_private_provenance_and_snapshot_identity(tmp_path):
    path, header, rows = neutral(tmp_path, count=257)
    rows[0]["vector"][0] = float(np.float32(0.999508))
    path.write_text("\n".join(json.dumps(value) for value in [header, *rows]) + "\n")
    output = tmp_path / "converted"
    assert convert_archive(path, output)["status"] == "preflight"
    assert not output.exists()
    receipt = convert_archive(path, output, run=True)
    assert receipt["rows"] == 257 and receipt["fragments"] == 2
    assert not receipt["searchable"] and receipt["index_qualification"] == "not_run"
    configuration = json.loads((output / "retrieval-config-fragment.json").read_text())
    config = DatasetConfig(**configuration["datasets"][0])
    assert config.allowed_user_ids == ["alice"] and config.index_type == "FLAT"
    recipe, space = ExternalSpaceConfig(**configuration["external_spaces"][0]).contracts()
    assert (
        space.weights_digest is None
        and space.compatibility == "producer-snapshot:" + config.manifest_sha256
    )
    assert space.metric == "cosine" and space.output == "stored-original"
    assert "fp64-l2-unit-fp32-v1" in recipe.parameters_json
    authority = DatasetSources([config])
    manifest = authority.manifest(header["dataset_id"])
    count = 0
    for name in manifest["fragments"]:
        table = pq.read_table(output / "parts" / name)
        assert len(table) <= 256
        for row in table.to_pylist():
            np.testing.assert_array_equal(
                np.asarray(row["vector"], dtype="<f4"),
                np.asarray(rows[count]["vector"], dtype="<f4"),
            )
            private = json.loads(row["metadata_json"])
            assert private["payload"] == rows[count]["payload"]
            assert private["provenance"] == rows[count]["provenance"]
            count += 1
        _, imported = fragment_import(
            authority, header["dataset_id"], name, recipe, space, producer=header["producer"]
        )
        assert (
            "/private" not in imported.model_dump_json()
            and "owner_id" not in imported.model_dump_json()
        )
    assert count == 257
    with pytest.raises(FileExistsError):
        convert_archive(path, output, run=True)


@pytest.mark.parametrize(
    "mutation", ["owner", "project", "duplicate", "fp64", "nonfinite", "dimension", "zero"]
)
def test_neutral_archive_rejects_conflicting_scope_or_changed_originals(tmp_path, mutation):
    path, header, rows = neutral(tmp_path)
    if mutation in {"owner", "project"}:
        rows[0]["payload"][mutation + "_id"] = "other"
    elif mutation == "duplicate":
        rows[1]["id"] = rows[0]["id"]
    elif mutation == "fp64":
        rows[0]["vector"][0] = 0.1  # Not the exact FP32 value represented by the stored component.
    elif mutation == "nonfinite":
        rows[0]["vector"][0] = float("nan")
    elif mutation == "dimension":
        rows[0]["vector"] = [1.0]
    else:
        rows[0]["vector"][0] = 0.0
    path.write_text("\n".join(json.dumps(value) for value in [header, *rows]) + "\n")
    with pytest.raises(ValueError):
        convert_archive(path, tmp_path / "invalid")


def test_missing_owner_denies_access_unless_historical_sharing_is_explicit(tmp_path):
    path, _, _ = neutral(tmp_path, owner=None)
    for name, shared, expected in [("unknown", False, []), ("shared", True, None)]:
        output = tmp_path / name
        convert_archive(path, output, run=True, shared=shared)
        config = json.loads((output / "retrieval-config-fragment.json").read_text())
        assert config["datasets"][0]["allowed_user_ids"] == expected
    owned, _, _ = neutral(tmp_path, name="owned")
    with pytest.raises(ValueError, match="cannot opt into shared"):
        convert_archive(owned, tmp_path / "owned-public", run=True, shared=True)


def test_unqualified_inner_product_never_emits_enabled_serving_space(tmp_path):
    path, _, _ = neutral(tmp_path, metric="dot")
    output = tmp_path / "unsupported"
    receipt = convert_archive(path, output, run=True)
    configuration = json.loads((output / "retrieval-config-fragment.json").read_text())
    assert not receipt["serving_supported"] and not receipt["searchable"]
    assert configuration["external_spaces"] == [] and "blocked_reason" in configuration


@pytest.fixture
def scoped_host(tmp_path):
    configs, recipes, spaces, profiles = [], [], [], []
    for name, owner, shared in [("private", "alice", False), ("public", None, True)]:
        path, _, _ = neutral(tmp_path, name=name, owner=owner)
        output = tmp_path / (name + "-release")
        convert_archive(path, output, run=True, shared=shared)
        fragment = json.loads((output / "retrieval-config-fragment.json").read_text())
        configs.append(DatasetConfig(**fragment["datasets"][0]))
        recipe, space = ExternalSpaceConfig(**fragment["external_spaces"][0]).contracts()
        recipes.append(recipe)
        spaces.append(space)
        profiles.append(RetrievalProfile((space.id,), group_by="representation"))
    authority = DatasetSources(configs)

    def forbidden(*_args, **_kwargs):
        pytest.fail("archive work must not invoke a model or provider")

    host = RetrievalHost(
        MemoryRegistry(),
        FilesystemArtifacts(tmp_path / "artifacts"),
        ExactIndex(),
        {"dataset": authority},
        recipes,
        spaces,
        profiles,
        {},
        {},
        authorize=lambda principal, *_: principal.require("services:read"),
        execution_grant=forbidden,
        admit=forbidden,
        query_admit=forbidden,
        maintenance_admit=lambda _: nullcontext(),
        allow_vector_imports=True,
        external_space_ids={space.id for space in spaces},
    )
    alice = Principal("alice", frozenset(ALL_SCOPES))
    bob = Principal("bob", frozenset(ALL_SCOPES))
    for config, space in zip(configs, spaces, strict=True):
        list(
            import_dataset(
                host,
                alice,
                config.id,
                space.id,
                corpus_prefix=config.id,
                producer="historical-export",
            )
        )
    host.worker.run_once()
    settings = Settings(_env_file=None, auth_enabled=True)
    access = AccessService(settings, MemoryAccessStore())
    runtime = N(settings=settings, access=access, retrieval_service=host.service)
    app = create_app(runtime=runtime)
    app.state.runtime = runtime
    tokens = {
        user: access.issue(user, ["services:read", "tools:execute"], access.api_resource)[0]
        for user in ["alice", "bob"]
    }
    return host, authority, configs, spaces, profiles, alice, bob, TestClient(app), tokens


def test_scoped_archive_api_blocks_every_read_surface_before_any_results(scoped_host):
    host, _, _, spaces, profiles, _, _, http, tokens = scoped_host
    headers = {"Authorization": "Bearer " + tokens["bob"]}
    base = "/v1/retrieval/corpora/private-000000"
    for suffix in [
        "",
        "/sources",
        "/artifacts",
        "/jobs",
        "/artifacts/unknown",
        "/jobs/unknown",
        "/maintenance",
    ]:
        response = http.get(base + suffix, headers=headers)
        assert response.status_code == 403, (suffix, response.text)
        assert "/private" not in response.text and "original" not in response.text
    for path, body in [
        (
            "/v1/retrieval/search",
            {
                "corpus_id": "private-000000",
                "profile_id": profiles[0].id,
                "queries": {spaces[0].id: {"kind": "vector", "values": [1.0] + [0.0] * 31}},
            },
        ),
        (base + "/snapshots", {"profile_id": profiles[0].id}),
    ]:
        assert http.post(path, json=body, headers=headers).status_code == 403
    contracts = http.get("/v1/retrieval/contracts", headers=headers).json()
    assert contracts["datasets"] == ["public"]
    assert {space["id"] for space in contracts["spaces"]} == {spaces[1].id}
    corpora = http.get("/v1/retrieval/corpora?limit=1", headers=headers).json()
    assert [row["id"] for row in corpora["items"]] == ["public-000000"]
    assert corpora["next_after"] is None


def test_alias_mixed_membership_and_revocation_never_broaden_visibility(scoped_host):
    host, authority, configs, _, _, alice, bob, http, tokens = scoped_host
    private = authority.source("private", authority.manifest("private")["fragments"][0])
    public = authority.source("public", authority.manifest("public")["fragments"][0])
    body = CorpusCreate(id="mixed", maintained=True, sources=[asdict(private), asdict(public)])
    host.service.create_corpus(alice, body)
    with pytest.raises(HTTPException) as error:
        host.service.authorize(bob, "mixed", "read")
    assert error.value.status_code == 403
    with pytest.raises(HTTPException):
        host.service.create_corpus(bob, body.model_copy(update={"id": "copied"}))
    host.lifecycle.reconcile("mixed", [], revoked=[private.key])
    with pytest.raises(HTTPException):
        host.service.authorize(bob, "mixed", "read")
    authority.configs["private"] = configs[0].model_copy(update={"allowed_user_ids": []})
    with pytest.raises(HTTPException):
        host.service.authorize(alice, "private-000000", "read")
    response = http.post(
        "/v1/retrieval/sources/resolve",
        headers={"Authorization": "Bearer " + tokens["bob"]},
        json=SourceResolve(
            authority="dataset", collection="private", source_id="missing"
        ).model_dump(),
    )
    assert response.status_code == 403
    # Removing the last restricted config or its adapter cannot expose retained data.
    del authority.configs["private"]
    assert not authority.visibility_configured()
    for corpus in ["mixed", "private-000000"]:
        with pytest.raises(HTTPException):
            host.service.authorize(alice, corpus, "read")
    del host.service.reader.sources["dataset"]
    with pytest.raises(HTTPException):
        host.service.authorize(alice, "private-000000", "read")


def test_pre_policy_corpus_cannot_become_public_after_policy_removal(scoped_host):
    host, authority, _, _, _, alice, _, _, _ = scoped_host
    host.lifecycle.create_corpus("pre-policy")
    host.lifecycle.registry.delete("pre-policy", "dataset", "visibility")
    for _ in range(2):
        with pytest.raises(HTTPException, match="authoritative inventory"):
            host.service.authorize(alice, "pre-policy", "read")
        authority.configs.pop("private", None)
    assert not authority.visibility_configured()
    del host.service.reader.sources["dataset"]
    with pytest.raises(HTTPException, match="authoritative inventory"):
        host.service.authorize(alice, "pre-policy", "read")


@pytest.mark.parametrize("adapter", [None, N(configs={"disabled": "unavailable"})])
def test_contracts_hide_snapshot_spaces_without_authoritative_dataset_policy(scoped_host, adapter):
    host, _, _, spaces, _, alice, _, _, _ = scoped_host
    service = host.service
    ordinary = replace(spaces[0], weights_digest="a" * 64, compatibility="same-encoder")
    service.spaces[ordinary.id] = ordinary
    if adapter is None:
        del service.reader.sources["dataset"]
    else:
        service.reader.sources["dataset"] = adapter
    contracts = service.contracts(alice)
    assert {space["id"] for space in contracts["spaces"]} == {ordinary.id}
    assert contracts["datasets"] == []
    assert all(
        not set(profile["spaces"]) & {s.id for s in spaces} for profile in contracts["profiles"]
    )


def test_partial_reconcile_cannot_publish_a_missing_pre_policy_origin_ledger(scoped_host):
    host, authority, _, _, _, alice, _, _, _ = scoped_host
    corpus_id = "private-000000"
    registry = host.lifecycle.registry
    # Model a maintained corpus with already stored private artifacts and a public source.
    corpus = registry.get(corpus_id, "corpus", corpus_id)
    corpus["maintained"] = True
    registry.put(corpus_id, "corpus", corpus_id, corpus)
    private = authority.source("private", authority.manifest("private")["fragments"][0])
    public = authority.source("public", authority.manifest("public")["fragments"][0])
    # This public member models already-existing pre-policy membership.
    registry.put(corpus_id, "source", public.key, {"source": asdict(public), "eligible": True})
    artifact_id, artifact = registry.page(corpus_id, "artifact", limit=1)[0]
    registry.delete(corpus_id, "dataset", "visibility")
    revision = host.lifecycle.corpus(corpus_id)["revision"]
    for sources, revoked in [([public], []), ([], [private.key])]:
        with pytest.raises(RetrievalError, match="authoritative inventory") as error:
            host.lifecycle.reconcile(corpus_id, sources, revoked=revoked)
        assert error.value.code == "INCOMPLETE_SNAPSHOT"
        assert registry.get(corpus_id, "dataset", "visibility") is None
        assert host.lifecycle.corpus(corpus_id)["revision"] == revision
        assert registry.get(corpus_id, "artifact", artifact_id) == artifact
        with pytest.raises(HTTPException, match="authoritative inventory"):
            host.service.artifact(alice, corpus_id, artifact_id)


def test_dataset_origins_are_initial_immutable_scope_and_reconcile_is_atomic(scoped_host):
    host, authority, _, _, _, alice, bob, _, _ = scoped_host
    private = authority.source("private", authority.manifest("private")["fragments"][0])
    public = authority.source("public", authority.manifest("public")["fragments"][0])
    corpus_id = "scoped-maintained"
    host.service.create_corpus(
        alice, CorpusCreate(id=corpus_id, maintained=True, sources=[asdict(private)])
    )
    registry = host.lifecycle.registry
    updated = replace(private, revision="future-revision")
    before = host.lifecycle.corpus(corpus_id)
    with pytest.raises(RetrievalError, match="fixed at corpus creation"):
        host.lifecycle.reconcile(corpus_id, [updated, public])
    assert host.lifecycle.corpus(corpus_id) == before
    assert registry.get(corpus_id, "source", private.key)["source"] == asdict(private)
    assert registry.get(corpus_id, "source", public.key) is None
    host.lifecycle.reconcile(corpus_id, [updated])
    assert registry.get(corpus_id, "source", private.key)["source"] == asdict(updated)
    host.lifecycle.reconcile(corpus_id, [], revoked=[updated.key])
    assert registry.get(corpus_id, "dataset", "visibility") == {"datasets": ["private"]}
    with pytest.raises(HTTPException):
        host.service.authorize(bob, corpus_id, "read")


def test_workload_requires_dataset_owner_and_captured_dataset_and_project(scoped_host):
    host, authority, _, spaces, profiles, alice, _, _, _ = scoped_host
    for user, grant, expected in [
        ("alice", {"datasets": ["private"], "project_id": "project"}, True),
        ("alice", {"datasets": [], "project_id": "project"}, False),
        ("alice", {"datasets": ["private"], "project_id": "other"}, False),
        ("bob", {"datasets": ["private"], "project_id": "project"}, False),
    ]:
        principal = Principal(user, alice.scopes, "deployment", grant)
        assert authority.permitted(principal, "private") is expected
        if expected:
            host.service.authorize(principal, "private-000000", "read")
        else:
            with pytest.raises(HTTPException):
                host.service.authorize(principal, "private-000000", "read")
    result = host.service.search(
        alice,
        RetrievalSearch(
            corpus_id="private-000000",
            profile_id=profiles[0].id,
            queries={spaces[0].id: {"kind": "vector", "values": [2.0] + [0.0] * 31}},
        ),
    )
    # Nonunit queries are allowed by the preserved cosine contract.
    assert len(result["items"]) == 3
    with pytest.raises(ValueError, match="zero-norm"):
        host.service.search(
            alice,
            RetrievalSearch(
                corpus_id="private-000000",
                profile_id=profiles[0].id,
                queries={spaces[0].id: {"kind": "vector", "values": [0.0] * 32}},
            ),
        )
