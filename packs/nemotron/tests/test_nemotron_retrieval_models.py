# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Nemotron codec and private admission feed the shared lifecycle, offline.

Moved from the toolkit's retrieval model tests. The embedding fixture's profiles use the
real Nemotron VL adapter here.
"""

import io
import json

import httpx
import pytest
from PIL import Image

from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import (
    EmbeddingSpace,
    Recipe,
    RetrievalError,
    SourceRevision,
)
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.lifecycle import Lifecycle
from geonemo.knowledge.embedding_retrieval.pipeline import Pipeline, artifact_ref
from geonemo.knowledge.embedding_retrieval.providers import ProviderBindings
from geonemo.knowledge.embedding_retrieval.query import QueryEncoder
from geonemo.knowledge.embedding_retrieval.reference import MemorySources
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.packs.nemotron.retrieval import NEMOTRON_SCHEMA, NemotronEncoder, NemotronInputs
from test_embedding_profiles import connection
from test_embedding_profiles import system as provider_system

system = provider_system
# The embedding fixture's profiles use this pack's adapter.
EMBEDDING_ADAPTER = "nemotron-vl"


def configured(system):
    recipe = Recipe(
        "nemotron-inputs",
        "codec-v1",
        NEMOTRON_SCHEMA,
        NEMOTRON_SCHEMA,
        media_types=("text/plain", "image/png"),
    )
    space = EmbeddingSpace("canonical/model", "1", recipe.id, 3)
    bindings = ProviderBindings(system.embedding, {space.id: "demo"})
    connection_id = connection(system)
    setup = bindings.setups.save(
        system.alice,
        {"name": "Remote", "embedding": {"profile_id": "demo", "connection_id": connection_id}},
    )
    grant = bindings.grant(system.alice, setup["id"], space)
    return recipe, space, bindings, grant, connection_id


def test_image_job_uses_remote_modality_and_common_artifact_lifecycle(system, tmp_path):
    recipe, space, bindings, grant, _ = configured(system)
    content = io.BytesIO()
    Image.new("RGB", (8, 8), (30, 60, 90)).save(content, format="PNG")
    sources = MemorySources()
    source = sources.add("fixture", "new-image", content.getvalue(), media_type="image/png")
    lifecycle = Lifecycle(MemoryRegistry())
    lifecycle.create_corpus("images")
    lifecycle.reconcile("images", [source], initial=True)
    job = lifecycle.submit(
        "images",
        source=source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id=grant,
        idempotency_key="new-image",
        owner_id="alice",
    )
    artifacts = FilesystemArtifacts(tmp_path)
    pipeline = Pipeline(
        lifecycle,
        {"fixture": sources},
        {recipe.preparer: NemotronInputs()},
        {space.id: NemotronEncoder(bindings)},
        artifacts,
        ExactIndex(),
        admit=bindings.job_admit,
    )
    completed = pipeline.run("images", job["id"], recipe, space)
    assert completed["state"] == "completed"
    ref = artifact_ref(completed["receipts"]["artifacts"][0])
    assert artifacts.read(ref, space) == (1, 2, 3)
    assert ref.representation.source == source
    body = json.loads(system.requests[-1].content)
    assert body["modality"] == "image" and body["input_type"] == "passage"
    assert body["input"][0].startswith("data:image/png;base64,")
    assert "owned-key" not in str(lifecycle.registry.records)


def test_text_query_selects_query_role_and_image_query_is_rejected_before_inference(system):
    recipe, space, bindings, grant, _ = configured(system)
    encoder = QueryEncoder(
        {recipe.id: recipe},
        {recipe.preparer: NemotronInputs()},
        {space.id: NemotronEncoder(bindings)},
        admit=bindings.query_admit,
    )
    assert encoder.text("a forest", space, grant) == (1, 2, 3)
    body = json.loads(system.requests[-1].content)
    assert body["modality"] == "text" and body["input_type"] == "query"
    count = len(system.requests)
    with pytest.raises(RetrievalError, match="document role"):
        encoder.prepare(b"unused", space, grant, media_type="image/png")
    assert len(system.requests) == count


def test_grant_revocation_between_model_batches_prevents_next_call(system):
    system.embedding.profiles["demo"] = system.embedding.profiles["demo"].model_copy(
        update={"max_batch_size": 1}
    )
    recipe, space, bindings, grant, _ = configured(system)
    source = SourceRevision("gkb", "document", "revision", "text/plain")
    prepared = list(NemotronInputs().prepare(source, b"document", recipe)) * 2
    original = system.embedding.client
    calls = []

    def dispatch(request):
        calls.append(request)
        response = original.send(request)
        row = bindings.store.get("retrieval_execution", grant)
        bindings.store.put("retrieval_execution", grant, row | {"enabled": False})
        return response

    system.embedding.client = httpx.Client(transport=httpx.MockTransport(dispatch))
    with bindings.admission(grant, space.id, "encode"):
        with pytest.raises(RetrievalError, match="unavailable"):
            NemotronEncoder(bindings).encode(prepared, space, role="document")
    assert len(calls) == 1
