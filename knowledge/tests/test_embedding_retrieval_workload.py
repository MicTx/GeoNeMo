# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hosted MCP -> public SDK/API, fixed source scopes and deployment-bound execution."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from geonemo.client.agent_records import DeploymentStatus
from geonemo.core.access.security import Principal
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError, SourceRevision
from geonemo.knowledge.embedding_retrieval.providers import ProviderBindings
from geonemo.knowledge.embedding_retrieval.workload import (
    authorize_lookup,
    authorize_members,
    authorize_sources,
)
from mcp_fixtures import catalog as catalog_fixture
from test_embedding_profiles import system as system_fixture
from test_embedding_retrieval_api import api as api_fixture
from test_embedding_retrieval_api import setup as setup_fixture
from test_embedding_retrieval_models import configured

api, setup, system, catalog = api_fixture, setup_fixture, system_fixture, catalog_fixture


def test_dataset_authority_requires_an_explicit_creation_time_grant():
    from geonemo.client.retrieval import SourceResolve

    principal = Principal(
        "alice", frozenset(), "hosted", {"collections": ["imagery"], "datasets": ["conus"]}
    )
    source = SourceRevision(
        "dataset", '["conus","part-1.parquet"]', "snapshot", "application/vnd.apache.parquet"
    )
    authorize_lookup(
        principal,
        SourceResolve(authority="dataset", collection="conus", source_id="part-1.parquet"),
    )
    authorize_members(principal, [source])
    denied = Principal("alice", frozenset(), "hosted", {"collections": ["conus"]})
    with pytest.raises(HTTPException) as error:
        authorize_members(denied, [source])
    assert error.value.status_code == 403

    with pytest.raises(HTTPException) as error:
        authorize_lookup(
            denied,
            SourceResolve(authority="dataset", collection="conus", source_id="part-1.parquet"),
        )
    assert error.value.status_code == 403


def test_workload_corpus_discovery_filters_memberships_without_exposing_hidden_cursors(api, setup):
    _, runtime, _, _, _ = api
    service = runtime.retrieval_service
    denied = SourceRevision("catalog", '["outside","record"]', "r", "image/png")
    service.lifecycle.create_corpus("aaa-outside")
    service.lifecycle.reconcile("aaa-outside", [denied], initial=True)
    service.lifecycle.create_corpus("aab-allowed")
    service.lifecycle.reconcile("aab-allowed", [setup[1]], initial=True)
    principal = Principal(
        "alice", frozenset({"services:read"}), "hosted", {"project_id": "default"}
    )
    first = service.corpora(principal, limit=1)
    assert [item["id"] for item in first["items"]] == ["aab-allowed"]
    assert first["next_after"] is None
    assert "aaa-outside" not in str(first)


def deployment(binding=None):
    return SimpleNamespace(
        owner_id="alice",
        status=DeploymentStatus.HEALTHY,
        expires_at=None,
        inference_binding={"embedding": binding},
    )


class _Bindings:
    """Core's workload bindings port (core/workload_bindings.py) for one active deployment."""

    def __init__(self, deployed):
        self.deployed = deployed

    def embedding_binding(self, principal):
        if principal.user_id != self.deployed.owner_id:
            return "inactive", None
        return "active", self.deployed.inference_binding.get("embedding")


def test_hosted_binding_is_fixed_and_revocation_stops_queued_work(system):
    _, space, _, _, connection_id = configured(system)
    binding = system.embedding.snapshot(
        system.alice, {"profile_id": "demo", "connection_id": connection_id}
    )
    deployed = deployment(binding)
    system.embedding.workload_bindings = _Bindings(deployed)
    bindings = ProviderBindings(system.embedding, {space.id: "demo"})
    principal = Principal("alice", frozenset({"tools:execute"}), "deployment-a")
    grant = bindings.grant(principal, "deployment", space)
    with bindings.admission(grant, space.id, "encode"):
        encoder = bindings.bound(space)
        assert encoder.principal.deployment_id == "deployment-a"
        assert encoder.embed_text(["query"], is_query=True) == [[1, 2, 3]]
    with pytest.raises(RetrievalError, match="fixed at admission"):
        bindings.grant(principal, "user-selected-setup", space)
    with pytest.raises(RetrievalError, match="inactive"):
        bindings.grant(Principal("bob", principal.scopes, "deployment-a"), "deployment", space)
    system.inference.rotate(system.alice, connection_id, "rotated")
    reads = len(system.secrets.reads)
    with bindings.admission(grant, space.id, "index"):
        pass
    assert len(system.secrets.reads) == reads
    with pytest.raises(RetrievalError, match="renewed admission"):
        with bindings.admission(grant, space.id, "encode"):
            pytest.fail("rotation must require newly admitted credentials")
    system.store.put("revoked_workload", "deployment-a", {"revoked": True})
    with pytest.raises(RetrievalError, match="unavailable"):
        with bindings.admission(grant, space.id, "index"):
            pytest.fail("revoked workload must stop")


def test_workload_denies_mutable_uninitialized_and_out_of_scope_corpora(api, setup):
    _, runtime, _, _, _ = api
    service = runtime.retrieval_service
    principal = Principal(
        "alice", frozenset(), "hosted", {"project_id": "default", "collections": ["allowed"]}
    )
    service.lifecycle.create_corpus("fixed")
    service.lifecycle.reconcile("fixed", [setup[1]], initial=True)
    authorize_sources(service, principal, "fixed")
    for name, maintained in (("changing", True), ("empty", False)):
        service.lifecycle.create_corpus(name, maintained=maintained)
        with pytest.raises(HTTPException) as error:
            authorize_sources(service, principal, name)
        assert error.value.status_code == 403

    for authority, identifier, metadata in (
        ("catalog", '["other","record"]', "{}"),
        ("gkb", "outside", '{"project_id":"other"}'),
        ("custom", "outside", "{}"),
    ):
        source = SourceRevision(authority, identifier, "revision", "text/plain", metadata)
        with pytest.raises(HTTPException) as error:
            authorize_sources(
                service, principal, None, create={"id": "new", "sources": [asdict(source)]}
            )
        assert error.value.status_code == 403
