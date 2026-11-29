# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable selected maintenance, interruption, private grants and pause fencing."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from geonemo.client import GeoNeMoClient
from geonemo.client.retrieval import CorpusCreate, MaintenanceAction, MaintenanceConfigure
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.maintenance import Maintenance
from geonemo.knowledge.embedding_retrieval.retrieval import Retriever
from geonemo.knowledge.embedding_retrieval.service import RetrievalService
from test_embedding_retrieval_api import api as api_fixture
from test_embedding_retrieval_core import setup as core_setup

setup = core_setup
api = api_fixture


@pytest.fixture
def maintained(setup):
    sources, source, recipe, space, now, lifecycle, _, artifacts, index, pipeline = setup

    class Authority:
        scopes = {"default"}
        revision = "first"
        rows = {source.source_id: source}
        unavailable = set()
        scanned = []

        def watermark(self, scope):
            assert scope == "default"
            return self.revision

        def scan(self, selected, *, after, limit):
            keys = sorted(key for key in self.rows if key > after)[:limit]
            self.scanned.append((after, limit))
            return {
                "sources": tuple(
                    self.rows[key]
                    for key in keys
                    if key not in self.unavailable and selected.matches(self.rows[key])
                ),
                "unavailable": sum(key in self.unavailable for key in keys),
                "next_after": keys[-1] if len(keys) == limit else None,
            }

        def eligible(self, values, *, historical):
            return {
                value.id
                for value in values
                if self.rows.get(value.source_id) == value
                and value.source_id not in self.unavailable
            }

        def read(self, *args, **kwargs):
            return sources.read(*args, **kwargs)

    authority = Authority()
    reader = Retriever(lifecycle, {"gkb": authority}, {space.id: space}, index)
    service = RetrievalService(
        lifecycle,
        reader,
        {recipe.id: recipe},
        {space.id: space},
        {},
        authorize=lambda *args: None,
        execution_grant=lambda principal, setup_id, selected: "private-" + setup_id,
        artifacts=artifacts,
    )
    principal = SimpleNamespace(user_id="alice", deployment_id=None)
    lifecycle.create_corpus("selected", maintained=True)
    body = MaintenanceConfigure.model_validate(
        {
            "selection": {"authority": "gkb", "scope": "default"},
            "bindings": [{"space_id": space.id, "execution_setup_id": "mine"}],
            "interval_seconds": 1,
        }
    )
    service.maintenance_policies.configure(principal, "selected", body)
    runner = Maintenance(
        lifecycle,
        {space.id: space},
        sources={"gkb": authority},
        recipes={recipe.id: recipe},
        admit=lambda *args: nullcontext(),
    )
    pipeline.sources["gkb"] = authority
    return service, principal, body, runner, authority


def policy(maintained):
    service = maintained[0]
    with service.lifecycle.registry.transaction("selected") as tx:
        return tx.get("selected", "maintenance", "policy")


def rows(service, kind):
    with service.lifecycle.registry.transaction("selected") as tx:
        return tx.page("selected", kind)


def finish(maintained, *, limit=1):
    service, _, _, runner, _ = maintained
    for _ in range(20):
        runner.run_corpus("selected", limit=limit)
        with service.lifecycle.registry.transaction("selected") as tx:
            scan = tx.get("selected", "maintenance", "scan")
        if scan.get("completed_watermark") and scan["phase"] == "idle":
            return scan
    pytest.fail("bounded reconciliation did not finish")


def test_durable_policy_private_view_and_owner_boundary(maintained):
    service, principal, _, runner, _ = maintained
    view = service.maintenance_policies.get(principal, "selected")
    assert view["bindings"][0]["execution_setup_id"] == "mine"
    assert "private-" not in str(view) and "grant_id" not in str(view)
    assert policy(maintained)["bindings"][0]["grant_id"] == "private-mine"
    with pytest.raises(RetrievalError, match="does not exist"):
        service.maintenance_policies.get(
            SimpleNamespace(user_id="bob", deployment_id=None), "selected"
        )
    assert runner.run_corpus("selected", limit=1) >= 0
    # Reconstructing the runner loses no policy, source-page or outbox progress.
    restored = Maintenance(
        service.lifecycle,
        runner.spaces,
        admit=runner.admit,
        sources=runner.sources,
        recipes=runner.recipes,
    )
    restored.run_corpus("selected", limit=1)
    assert len(rows(service, "job")) == 1
    assert finish(maintained)["completed_watermark"] == "first"


def test_complete_scan_then_bounded_sweep_adds_updates_and_deletes(maintained, setup):
    service, _, _, runner, authority = maintained
    source = setup[1]
    finish(maintained)
    extra = setup[0].add("gkb", "z-last", b"new content")
    authority.rows = {extra.source_id: extra}
    authority.revision = "second"
    setup[4][0] += 2
    runner.scan_once("selected", policy(maintained), limit=1)
    assert service.lifecycle.eligible("selected", [source]) == {source.id}
    assert service.lifecycle.eligible("selected", [extra]) == {extra.id}
    finish(maintained)
    assert service.lifecycle.eligible("selected", [source]) == set()
    assert service.lifecycle.corpus("selected")["counts"]["sources"] == 1
    assert service.lifecycle.corpus("selected")["source_watermark"] == "second"


def test_unavailable_page_forbids_all_deletions_and_freshness(maintained, setup):
    service, _, _, runner, authority = maintained
    finish(maintained)
    existing = setup[1]
    new = setup[0].add("gkb", "z-last", b"new content")
    authority.rows = {new.source_id: new}
    authority.unavailable = {new.source_id}
    authority.revision = "second"
    setup[4][0] += 2
    for _ in range(3):
        runner.run_corpus("selected", limit=1)
    assert service.lifecycle.eligible("selected", [existing]) == {existing.id}
    scan = service.maintenance_policies.get(maintained[1], "selected")
    assert scan["error"] == "SOURCE_UNAVAILABLE" and scan["unavailable"] == 1
    assert scan["completed_watermark"] == "first"
    assert service.lifecycle.corpus("selected")["source_watermark"] is None


@pytest.mark.parametrize("when", ["scan", "sweep"])
def test_changing_watermark_restarts_without_false_deletion(maintained, setup, when):
    service, _, _, runner, authority = maintained
    finish(maintained)
    authority.rows = {}
    authority.revision = "second"
    setup[4][0] += 2
    original = authority.scan
    if when == "scan":

        def scan(*args, **kwargs):
            page = original(*args, **kwargs)
            authority.revision = "changed"
            return page

        authority.scan = scan
    runner.scan_once("selected", policy(maintained), limit=1)
    authority.revision = "changed"
    runner.scan_once("selected", policy(maintained), limit=1)
    assert service.lifecycle.eligible("selected", [setup[1]]) == {setup[1].id}


def test_membership_outbox_seen_and_cursor_rollback_together(maintained, monkeypatch):
    service, _, _, runner, _ = maintained
    registry = service.lifecycle.registry
    original = registry.put

    def interrupted(corpus, kind, key, value):
        original(corpus, kind, key, value)
        if corpus == "selected" and kind == "maintenance" and key == "scan":
            raise KeyboardInterrupt("interrupted before commit")

    with monkeypatch.context() as patch:
        patch.setattr(registry, "put", interrupted)
        with pytest.raises(KeyboardInterrupt):
            runner.scan_once("selected", policy(maintained), limit=1)
    assert rows(service, "source") == []
    assert rows(service, "outbox") == []
    assert rows(service, "maintenance_seen") == []
    finish(maintained)
    assert len(rows(service, "source")) == len(rows(service, "job")) == 1


def test_stale_concurrent_scan_cannot_publish_page(maintained):
    service, principal, body, runner, authority = maintained
    original = authority.scan

    def concurrent(*args, **kwargs):
        page = original(*args, **kwargs)
        service.maintenance_policies.configure(principal, "selected", body)
        return page

    authority.scan = concurrent
    runner.scan_once("selected", policy(maintained), limit=1)
    assert rows(service, "source") == []


def test_pause_fences_queued_job_and_resume_revisits_safe_work(maintained, setup):
    service, principal, _, runner, _ = maintained
    runner.run_corpus("selected", limit=1)
    job = rows(service, "job")[0][1]
    service.maintenance_policies.action(principal, "selected", MaintenanceAction(action="pause"))
    paused = service.lifecycle.claim("selected", job["id"], "worker")
    assert paused["state"] == "paused"
    service.maintenance_policies.action(principal, "selected", MaintenanceAction(action="resume"))
    finish(maintained)
    fresh = [value for _, value in rows(service, "job") if value["id"] != job["id"]][0]
    assert fresh["request"]["maintenance_version"] != job["request"]["maintenance_version"]
    assert setup[-1].run("selected", fresh["id"], setup[2], setup[3])["state"] == "completed"


def test_pause_resume_during_encode_never_retries_ambiguous_inference(maintained, setup):
    service, principal, body, runner, _ = maintained
    runner.run_corpus("selected", limit=1)
    job = rows(service, "job")[0][1]
    lifecycle = service.lifecycle
    leased = lifecycle.claim("selected", job["id"], "worker")
    lifecycle.checkpoint(
        "selected", job["id"], leased["epoch"], receipts={"inference_started": True}
    )
    service.maintenance_policies.action(principal, "selected", MaintenanceAction(action="pause"))
    service.maintenance_policies.action(principal, "selected", MaintenanceAction(action="resume"))
    with pytest.raises(RetrievalError, match="renewed admission"):
        lifecycle.checkpoint("selected", job["id"], leased["epoch"])
    lifecycle.worker_error("selected", job["id"], "worker", "POLICY_CHANGED")
    service.maintenance_policies.configure(principal, "selected", body)
    for _ in range(6):
        runner.run_corpus("selected", limit=32)
    assert len(rows(service, "job")) == 1
    assert lifecycle.job("selected", job["id"])["error"] == "AMBIGUOUS_PROVIDER_OUTCOME"
    with pytest.raises(RetrievalError, match="explicit new attempt"):
        lifecycle.action("selected", job["id"], "resume")


def test_grant_revocation_preserves_membership_and_does_not_block_other_events(maintained):
    service, _, _, runner, _ = maintained

    def denied(*args):
        raise RetrievalError("DISABLED_CAPABILITY", "private credential data")

    runner.admit = denied
    finish(maintained)
    assert service.lifecycle.corpus("selected")["counts"]["sources"] == 1
    assert rows(service, "job") == []
    assert all(value["state"] == "pending" for _, value in rows(service, "outbox"))
    assert "private credential" not in str(rows(service, "maintenance"))


def test_new_policy_space_revisits_unchanged_members(maintained, setup):
    service, principal, body, runner, _ = maintained
    finish(maintained)
    second = replace(setup[3], output="other-space")
    service.spaces[second.id] = runner.spaces[second.id] = second
    service.encoding_spaces.add(second.id)
    body = body.model_copy(
        update={
            "bindings": body.bindings
            + [
                body.bindings[0].model_copy(
                    update={"space_id": second.id, "execution_setup_id": "second"}
                )
            ]
        }
    )
    service.maintenance_policies.configure(principal, "selected", body)
    finish(maintained)
    assert {value["request"]["space_id"] for _, value in rows(service, "job")} == {
        setup[3].id,
        second.id,
    }


def test_fixed_empty_corpus_and_unbounded_duplicate_bindings_are_rejected(maintained):
    with pytest.raises(ValueError):
        CorpusCreate(id="fixed")
    assert CorpusCreate(id="empty", maintained=True).sources == []
    body = maintained[2].model_dump()
    for bindings in ([], body["bindings"] * 2, body["bindings"] * 9):
        with pytest.raises(ValueError):
            MaintenanceConfigure.model_validate(body | {"bindings": bindings})


def test_policy_api_sdk_and_secret_free_owner_responses(api, setup):
    client, runtime, _, alice, bob = api
    runtime.retrieval_service.reader.sources["gkb"].scopes = {"default"}
    body = MaintenanceConfigure.model_validate(
        {
            "selection": {"authority": "gkb", "scope": "default"},
            "bindings": [{"space_id": setup[3].id, "execution_setup_id": "my-setup"}],
        }
    )

    def dispatch(request):
        response = client.request(
            request.method, str(request.url), headers=dict(request.headers), content=request.content
        )
        return httpx.Response(response.status_code, content=response.content)

    with httpx.Client(transport=httpx.MockTransport(dispatch)) as http:
        sdk = GeoNeMoClient("http://testserver", token=alice, client=http)
        view = sdk.retrieval.configure_maintenance("test", body)
        assert view.owner_id == "alice" and view.bindings[0].execution_setup_id == "my-setup"
        assert sdk.retrieval.maintenance("test") == view
        assert "private-grant" not in view.model_dump_json()
        assert sdk.retrieval.maintenance_action("test", "pause").paused
        assert not sdk.retrieval.maintenance_action("test", "resume").paused
    denied = client.get(
        "/v1/retrieval/corpora/test/maintenance", headers={"Authorization": "Bearer " + bob}
    )
    assert denied.status_code == 404
    unknown = body.model_dump() | {"selection": {"authority": "gkb", "scope": "outside"}}
    response = client.put(
        "/v1/retrieval/corpora/test/maintenance",
        json=unknown,
        headers={"Authorization": "Bearer " + alice},
    )
    assert response.status_code == 503


def test_host_rotates_bounded_corpora_after_failure_and_restart(setup):
    from test_embedding_retrieval_host import compose

    first = compose(setup)
    for identifier in ("aaa", "bbb", "ccc"):
        first.lifecycle.create_corpus(identifier, maintained=True, automatic=True)
    visited = []

    def run(identifier, **kwargs):
        assert kwargs["limit"] == 1
        visited.append(identifier)
        if identifier == "aaa":
            raise RetrievalError("DISABLED_CAPABILITY", "private failure")

    first.maintenance.run_corpus = run
    first.run_once(limit=1)
    restarted = compose(setup)
    restarted.maintenance.run_corpus = run
    for _ in range(3):
        restarted.run_once(limit=1)
    assert visited == ["aaa", "bbb", "ccc"]


def test_per_job_source_revocation_never_invokes_encoder(maintained, setup):
    service, _, _, runner, authority = maintained
    runner.run_corpus("selected", limit=1)
    job = rows(service, "job")[0][1]
    authority.unavailable = {setup[1].source_id}

    class Forbidden:
        def encode(self, *args, **kwargs):
            pytest.fail("revoked source reached the encoder")

    setup[-1].encoders[setup[3].id] = Forbidden()
    with pytest.raises(RetrievalError, match="inaccessible"):
        setup[-1].run("selected", job["id"], setup[2], setup[3])
    assert rows(service, "generation") == []


def test_provider_maintenance_owner_and_gpu_activity_metadata():
    from geonemo.knowledge.embedding_retrieval.maintenance import MaintenancePolicy
    from geonemo.knowledge.embedding_retrieval.providers import ProviderBindings

    records = {"grant": {"owner_id": "alice", "space_id": "space", "enabled": True}}
    gpu = []

    def admitted(principal, *, adapter, metadata):
        gpu.append((principal.user_id, metadata))
        return nullcontext()

    embedding = SimpleNamespace(
        store=SimpleNamespace(get=lambda kind, key: records.get(key)),
        profile=lambda key: SimpleNamespace(adapter="clay-triton"),
        admits_gpu=lambda profile: profile.adapter == "clay-triton",
        gpu_admission=admitted,
    )
    bindings = ProviderBindings(embedding, {"space": "clay"})
    with pytest.raises(RetrievalError, match="owner"):
        bindings.maintenance_admit(MaintenancePolicy((("space", "grant"),), "bob"), "space")
    with bindings.maintenance_admit(MaintenancePolicy((("space", "grant"),), "alice"), "space"):
        pass
    bindings.admission = lambda *args: nullcontext()
    job = {
        "id": "job",
        "corpus_id": "corpus",
        "request": {
            "grant_id": "grant",
            "space_id": "space",
            "owner_id": "alice",
        },
    }
    with bindings.job_admit(job, "encode"):
        pass
    assert gpu == [("alice", {"corpus_id": "corpus", "job_id": "job"})]


def test_removed_then_identically_readded_source_reindexes_retained_originals(maintained, setup):
    service, _, _, runner, authority = maintained
    finish(maintained)
    original = rows(service, "job")[0][1]
    pipeline, recipe, space = setup[-1], setup[2], setup[3]
    assert pipeline.run("selected", original["id"], recipe, space)["state"] == "completed"
    first_receipts = service.lifecycle.job("selected", original["id"])["receipts"]["artifacts"]
    authority.rows = {}
    authority.revision = "deleted"
    setup[4][0] += 2
    finish(maintained)
    assert service.lifecycle.corpus("selected")["counts"]["sources"] == 0
    authority.rows = {setup[1].source_id: setup[1]}
    authority.revision = "readded"
    setup[4][0] += 2
    finish(maintained)
    renewed = [value for _, value in rows(service, "job") if value["id"] != original["id"]][0]
    assert renewed["receipts"]["artifacts"] == first_receipts

    class NoInference:
        def encode(self, *args, **kwargs):
            pytest.fail("reinstated immutable source repeated encoding")

    pipeline.encoders[space.id] = NoInference()
    assert pipeline.run("selected", renewed["id"], recipe, space)["state"] == "completed"


def test_public_corpus_and_discovery_pin_the_search_serving_manifest(api, setup):
    client, _, profile, alice, _ = api
    _, _, recipe, space, _, _, job, _, _, pipeline = setup
    pipeline.run("test", job["id"], recipe, space)
    headers = {"Authorization": "Bearer " + alice}
    result = client.post(
        "/v1/retrieval/search",
        headers=headers,
        json={
            "corpus_id": "test",
            "profile_id": profile.id,
            "queries": {space.id: {"kind": "vector", "values": [1.0] * space.dimension}},
        },
    )
    assert result.status_code == 200, result.text
    manifest = result.json()["manifest_id"]
    assert manifest
    corpus = client.get("/v1/retrieval/corpora/test", headers=headers)
    page = client.get("/v1/retrieval/corpora", headers=headers)
    assert corpus.json()["manifest_id"] == manifest
    assert page.json()["items"][0]["manifest_id"] == manifest


@pytest.mark.parametrize(
    "field,value,status",
    [
        ("metadata.not-indexed", "x", 503),
        ("metadata.cloud_cover", 2**54, 422),
    ],
)
def test_unsupported_filter_rejects_before_any_query_admission(api, setup, field, value, status):
    client, runtime, profile, alice, _ = api
    service = runtime.retrieval_service

    def forbidden(*args, **kwargs):
        pytest.fail("invalid indexed filter reached model admission or preparation")

    service.execution_grant = forbidden
    service.query_encoder = SimpleNamespace(validate=forbidden, prepare=forbidden, encode=forbidden)
    result = client.post(
        "/v1/retrieval/search",
        headers={"Authorization": "Bearer " + alice},
        json={
            "corpus_id": "test",
            "profile_id": profile.id,
            "execution_setup_id": "mine",
            "queries": {setup[3].id: {"kind": "text", "text": "query"}},
            "filters": [{"field": field, "op": "eq", "value": value}],
        },
    )
    assert result.status_code == status, result.text
