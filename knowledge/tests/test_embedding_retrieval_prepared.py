# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared producers use retained bytes and the existing admitted encoder/job path."""

import base64
import hashlib
import json
from dataclasses import replace

import httpx
import pytest

from geonemo.client import GeoNeMoClient
from geonemo.client.retrieval import PreparedImportCreate
from geonemo.core.access.security import Principal
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.pipeline import artifact_ref
from geonemo.knowledge.embedding_retrieval.worker import Worker
from test_embedding_retrieval_api import api as api_fixture
from test_embedding_retrieval_core import setup as core_setup

api = api_fixture
setup = core_setup


def body(setup, **changes):
    source, recipe, space = setup[1:4]
    content = b"producer-prepared coastal observations"
    return PreparedImportCreate(
        **(
            {
                "source_key": source.key,
                "space_id": space.id,
                "recipe_id": recipe.id,
                "execution_setup_id": "owner-setup",
                "idempotency_key": "prepared-request",
                "producer": "offline-preparer",
                "producer_revision": "a" * 40,
                "items": [
                    {
                        "locator_json": '{"start":0,"end":20}',
                        "content_digest": hashlib.sha256(content).hexdigest(),
                        "schema_id": recipe.output_schema,
                        "content_base64": base64.b64encode(content).decode(),
                    }
                ],
            }
            | changes
        )
    )


def post(api, request):
    client, _, _, alice, _ = api
    return client.post(
        "/v1/retrieval/corpora/test/prepared-inputs",
        json=request.model_dump(),
        headers={"Authorization": "Bearer " + alice},
    )


@pytest.mark.parametrize("target", ["searchable", "originals"])
def test_sdk_submission_is_durable_replayable_and_bypasses_source_preparation(setup, api, target):
    client, runtime, _, alice, _ = api
    service = runtime.retrieval_service
    service.allow_prepared_inputs = True
    grants = []
    service.execution_grant = lambda *args: grants.append(args) or "owner-grant"

    def dispatch(request):
        response = client.request(
            request.method, str(request.url), headers=dict(request.headers), content=request.content
        )
        return httpx.Response(response.status_code, content=response.content)

    request = body(setup, target=target)
    with httpx.Client(transport=httpx.MockTransport(dispatch)) as http:
        sdk = GeoNeMoClient("http://testserver", token=alice, client=http)
        first = sdk.retrieval.submit_prepared("test", request)
        assert sdk.retrieval.submit_prepared("test", request) == first
        assert len(grants) == 1
        assert "prepared_" not in first.model_dump_json()
        assert "owner-grant" not in first.model_dump_json()
        assert len(list(setup[7].root.glob("prepared_*"))) == 1
        other_target = "originals" if target == "searchable" else "searchable"
        assert post(api, request.model_copy(update={"target": other_target})).status_code == 409
        changed = request.model_copy(update={"producer": "changed"})
        assert post(api, changed).status_code == 409

        sources, _, recipe, space, _, lifecycle, _, _, _, pipeline = setup
        sources.read = lambda *a, **k: pytest.fail("prepared job read canonical payload")
        pipeline.preparers.clear()
        # Reconstruct dispatch from persistent registry/shard state, as after restart.
        worker = Worker(pipeline, {recipe.id: recipe}, {space.id: space})
        # The core fixture also contains an ordinary unstarted job: cancel it.
        lifecycle.action("test", setup[6]["id"], "cancel")
        assert worker.run_once()[0]["state"] == "completed"
        job = lifecycle.job("test", first.id)
        if target == "originals":
            assert job["stage"] == "persisted" and not pipeline.index.generations
        ref = artifact_ref(job["receipts"]["artifacts"][0])
        assert ref.representation.content_digest == request.items[0].content_digest
        assert json.loads(ref.execution_json)["producer_revision"] == "a" * 40
        assert sdk.retrieval.artifact("test", ref.id).origin == "geonemo"
        assert sdk.retrieval.artifact("test", ref.id).values


def test_prepared_inputs_require_enablement_and_fixed_source_authority(setup, api):
    request = body(setup)
    assert post(api, request).status_code == 503
    service = api[1].retrieval_service
    service.allow_prepared_inputs = True
    sources, source = setup[:2]
    sources.revoked.add(source.key)
    assert post(api, request).status_code == 409
    assert list(setup[7].root.iterdir()) == []
    workload = Principal("alice", frozenset({"tools:execute"}), "hosted")
    with pytest.raises(RetrievalError, match="not enabled"):
        service.submit_prepared(workload, "test", request)


@pytest.mark.parametrize("change", ["recipe", "schema", "checksum", "locator", "duplicate"])
def test_invalid_prepared_batches_never_acquire_a_grant_or_write(setup, api, change):
    service = api[1].retrieval_service
    service.allow_prepared_inputs = True
    service.execution_grant = lambda *a: pytest.fail("invalid input acquired a private grant")
    raw = body(setup).model_dump()
    if change == "recipe":
        raw["recipe_id"] = "outside-recipe"
    elif change == "schema":
        raw["items"][0]["schema_id"] = "outside-schema"
    elif change == "checksum":
        raw["items"][0]["content_digest"] = "b" * 64
    elif change == "locator":
        raw["items"][0]["locator_json"] = "[]"
    else:
        raw["items"] *= 2
    assert post(api, PreparedImportCreate(**raw)).status_code == 422
    assert list(setup[7].root.iterdir()) == []


def test_prepared_shard_rechecks_checksum_ancestry_intent_and_limits(setup, api):
    service = api[1].retrieval_service
    service.allow_prepared_inputs = True
    response = post(api, body(setup))
    assert response.status_code == 202
    _, source, recipe, space, _, lifecycle, _, store, _, _ = setup
    ref = lifecycle.job("test", response.json()["id"])["request"]["prepared"]
    limits = {"max_members": 256, "max_bytes": 16 * 1024 * 1024}
    original = store.read_prepared(ref, source, recipe, **limits)
    assert original[0].value.startswith(b"producer-prepared")
    with pytest.raises(ValueError, match="ancestry"):
        store.read_prepared(ref, replace(source, revision="changed"), recipe, **limits)
    with pytest.raises(ValueError, match="intent"):
        store.read_prepared(ref | {"intent": "forged"}, source, recipe, **limits)
    with pytest.raises(ValueError, match="byte budget"):
        store.read_prepared(ref, source, recipe, max_members=256, max_bytes=1)
    with pytest.raises(ValueError, match="identifier"):
        store.read_prepared(ref | {"id": "../outside"}, source, recipe, **limits)
    path = store.root / ref["id"]
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        store.read_prepared(ref, source, recipe, **limits)


def test_prepared_worker_retains_ambiguity_and_recovers_index_without_inputs(setup, api):
    service = api[1].retrieval_service
    service.allow_prepared_inputs = True
    response = post(api, body(setup))
    _, _, recipe, space, now, lifecycle, _, store, index, pipeline = setup
    job_id = response.json()["id"]
    calls = []
    encode = pipeline.encoders[space.id].encode

    def counting(*a, **k):
        calls.append(1)
        return encode(*a, **k)

    pipeline.encoders[space.id].encode = counting
    build = index.build
    index.build = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("interrupted index"))
    with pytest.raises(RuntimeError, match="index"):
        pipeline.run("test", job_id, recipe, space)
    assert len(calls) == 1
    for path in store.root.glob("prepared_*"):
        path.unlink()
    index.build = build
    now[0] += 61
    assert pipeline.run("test", job_id, recipe, space)["state"] == "completed"
    assert len(calls) == 1

    # An encoder invocation with no output receipt still requires an explicit retry.
    next_request = body(setup, idempotency_key="ambiguous-prepared")
    response = post(api, next_request)
    job_id = response.json()["id"]
    claimed = lifecycle.claim("test", job_id, "crashed-worker", seconds=10)
    lifecycle.checkpoint("test", job_id, claimed["epoch"], receipts={"inference_started": True})
    now[0] += 61
    assert pipeline.run("test", job_id, recipe, space)["error"] == "AMBIGUOUS_PROVIDER_OUTCOME"
