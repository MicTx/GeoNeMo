# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Directory registration feeds the shared source/job/search API with no legacy writer.

Moved from the toolkit's tests: the shared retrieval host composes the Nemotron model.
"""

import base64
import hashlib
import json

import httpx
from PIL import Image

from geonemo.client.retrieval import (
    CorpusCreate,
    MaintenanceConfigure,
    RetrievalJobCreate,
    RetrievalSearch,
    SnapshotCreate,
    SourceResolve,
)
from geonemo.core.access.security import ALL_SCOPES, Principal
from geonemo.knowledge.directory_ingest import discover_media
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.composition import create_model_host
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.knowledge.embedding_service import EmbeddingService
from geonemo.knowledge.embedding_setups import EmbeddingSetups
from nemotron_profiles import configured_profile
from test_api_contract import service_clients as service_clients
from test_embedding_profiles import system as system


def test_directory_ingest_resolve_generate_and_search_through_shared_sdk(
    service_clients, system, tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "offline-client-config"))
    http, sdk, _ = service_clients
    runtime = http.app.state.runtime
    runtime.settings.media_gateway_enabled = True
    root = runtime.settings.media_roots[0]
    incoming = root / "shared-images"
    incoming.mkdir()
    path = incoming / "scene.png"
    Image.new("RGB", (4, 3), "green").save(path)
    original = path.read_bytes()
    requests = []

    def response(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "data": [{"index": i, "embedding": [1.0] * 2048} for i in range(len(body["input"]))]
            },
        )

    profile = configured_profile("nemotron-vl").model_copy(update={"gateway_id": "local"})
    runtime.embedding_service = EmbeddingService(
        system.inference, [profile], client=httpx.Client(transport=httpx.MockTransport(response))
    )
    try:
        host = create_model_host(
            runtime,
            MemoryRegistry(),
            FilesystemArtifacts(tmp_path / "vectors"),
            ExactIndex(),
            authorize=lambda *_: None,
            catalog_allowed=lambda collection, _: collection == "imagery",
            gkb_allowed=lambda _: False,
            nemotron_profile_id=profile.id,
            catalog_scopes=("imagery",),
        )
        runtime.retrieval_host, runtime.retrieval_service = host, host.service
        setup = EmbeddingSetups(runtime.embedding_service).save(
            Principal("offline-development", frozenset(ALL_SCOPES)),
            {"name": "Local fixture", "embedding": {"profile_id": profile.id}},
        )
        receipt = http.post(
            "/v1/catalog/ingest-directory",
            json={"path": "shared-images", "replace_existing": False},
        )
        assert receipt.status_code == 200 and '"upserted": 1' in receipt.text
        assert not requests
        source = sdk.retrieval.resolve_source(
            SourceResolve(
                authority="catalog",
                collection="imagery",
                source_id=discover_media(incoming, root, limit=1)[0].record_id,
            )
        )
        assert source.source.revision == hashlib.sha256(original).hexdigest()
        assert str(root) not in source.model_dump_json()
        sdk.retrieval.create_corpus(
            CorpusCreate(id="directory", maintained=True, sources=[source.source])
        )
        contracts = sdk.retrieval.contracts()
        space, retrieval_profile = contracts.spaces[0], contracts.profiles[0]
        job = sdk.retrieval.submit(
            "directory",
            RetrievalJobCreate(
                source_key=source.source_key,
                space_id=space["id"],
                execution_setup_id=setup["id"],
                idempotency_key="directory-image",
            ),
        )
        host.run_once()
        completed = sdk.retrieval.job("directory", job.id)
        assert completed.state == "completed", completed
        assert requests[0]["modality"] == "image"
        assert base64.b64decode(requests[0]["input"][0].split(",", 1)[1]) == original
        artifact = sdk.retrieval.artifact("directory", completed.artifact_ids[0])
        assert artifact.values == [1.0] * 2048
        assert artifact.source.revision == source.source.revision
        sdk.retrieval.configure_maintenance(
            "directory",
            MaintenanceConfigure(
                selection={"authority": "catalog", "scope": "imagery"},
                bindings=[{"space_id": space["id"], "execution_setup_id": setup["id"]}],
            ),
        )
        for _ in range(3):
            host.run_once()
        snapshot = sdk.retrieval.snapshot(
            "directory", SnapshotCreate(profile_id=retrieval_profile["id"])
        )
        result = sdk.retrieval.search(
            RetrievalSearch(
                corpus_id="directory",
                profile_id=retrieval_profile["id"],
                snapshot_id=snapshot.snapshot_id,
                queries={space["id"]: {"kind": "artifact", "artifact_id": artifact.artifact_id}},
                require_current=True,
            )
        )
        assert len(result.items) == 1
        assert result.items[0].matches[0].source == source.source
        assert len(requests) == 1  # Stored search never calls the provider again.
    finally:
        runtime.embedding_service.close()
