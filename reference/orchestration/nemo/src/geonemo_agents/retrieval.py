# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named retrieval tools on the existing scoped native-agent bridge."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from geonemo_services_client.retrieval import (
    CorpusCreate,
    Identifier,
    RetrievalJobAction,
    RetrievalJobCreate,
    RetrievalSearch,
    SnapshotCreate,
    SourceResolve,
)

from .retrieval_catalog import DESCRIPTIONS as DESCRIPTIONS
from .retrieval_catalog import TOOLS as TOOLS


def functions(bridge):
    async def invoke(tool, operation, *args, **kwargs):
        bridge._require(tool)
        return await bridge._services.retrieval(
            bridge.scope.project_id, operation, *args, **kwargs
        )

    async def contracts() -> dict[str, Any]:
        return await invoke("retrieval_contracts", "contracts")

    async def list_corpora(
        after: Identifier | None = None,
        limit: int = 50,
        source_key: Identifier | None = None,
    ) -> dict[str, Any]:
        return await invoke(
            "retrieval_list_corpora", "corpora", after=after, limit=limit, source_key=source_key
        )

    async def list_sources(
        corpus_id: Identifier, after: Identifier | None = None, limit: int = 50
    ) -> dict[str, Any]:
        return await invoke(
            "retrieval_list_sources", "sources", corpus_id, after=after, limit=limit
        )

    async def list_artifacts(
        corpus_id: Identifier,
        source_key: Identifier | None = None,
        after: Identifier | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        return await invoke(
            "retrieval_list_artifacts",
            "artifacts",
            corpus_id,
            source_key=source_key,
            after=after,
            limit=limit,
        )

    async def list_jobs(
        corpus_id: Identifier, after: Identifier | None = None, limit: int = 50
    ) -> dict[str, Any]:
        return await invoke("retrieval_list_jobs", "jobs", corpus_id, after=after, limit=limit)

    async def resolve_source(request: SourceResolve) -> dict[str, Any]:
        bridge._require("retrieval_resolve_source")
        if request.authority == "catalog":
            bridge._collection(request.collection)
        elif request.authority == "dataset" and request.collection not in bridge.scope.datasets:
            raise PermissionError("dataset is outside the deployment scope")
        return await invoke("retrieval_resolve_source", "resolve_source", request)

    async def create(corpus_id: Identifier, sources: list[dict[str, Any]]) -> dict[str, Any]:
        bridge._require("retrieval_create_corpus")
        body = CorpusCreate(id=corpus_id, sources=sources)
        for source in body.sources:
            if source.authority in {"catalog", "dataset"}:
                key = json.loads(source.source_id)
                if not isinstance(key, list) or len(key) != 2 or not isinstance(key[0], str):
                    raise ValueError("source must identify a collection/dataset and member")
                if source.authority == "catalog":
                    bridge._collection(key[0])
                elif key[0] not in bridge.scope.datasets:
                    raise PermissionError("dataset is outside the deployment scope")
            elif source.authority == "gkb":
                metadata = json.loads(source.metadata_json)
                if not isinstance(metadata, dict) or (
                    metadata.get("project_id", "default") != bridge.scope.project_id
                ):
                    raise PermissionError("source is outside the deployment project")
            else:
                raise PermissionError("source authority is not admitted for hosted retrieval")
        return await invoke("retrieval_create_corpus", "create_corpus", body)

    async def corpus(corpus_id: Identifier) -> dict[str, Any]:
        return await invoke("retrieval_corpus", "corpus", corpus_id)

    async def submit(
        corpus_id: Identifier,
        source_key: Identifier,
        space_id: Identifier,
        request_id: Identifier,
    ) -> dict[str, Any]:
        key = hashlib.sha256(
            json.dumps(
                [
                    bridge.scope.instance_id or bridge.scope.run_id,
                    bridge.scope.project_id,
                    corpus_id,
                    source_key,
                    space_id,
                    request_id,
                ],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        body = RetrievalJobCreate(
            source_key=source_key,
            space_id=space_id,
            execution_setup_id="deployment",
            idempotency_key=key,
        )
        return await invoke("retrieval_submit", "submit", corpus_id, body)

    async def job(corpus_id: Identifier, job_id: Identifier) -> dict[str, Any]:
        return await invoke("retrieval_job", "job", corpus_id, job_id)

    async def action(
        corpus_id: Identifier,
        job_id: Identifier,
        request: RetrievalJobAction,
    ) -> dict[str, Any]:
        return await invoke("retrieval_job_action", "action", corpus_id, job_id, request)

    async def search(request: RetrievalSearch) -> dict[str, Any]:
        if request.execution_setup_id not in {None, "deployment"}:
            raise PermissionError("embedding setup is fixed at deployment")
        body = request.model_copy(update={"execution_setup_id": "deployment"})
        return await invoke("retrieval_search", "search", body)

    async def artifact(
        corpus_id: Identifier,
        artifact_id: Identifier,
        require_current: bool = False,
    ) -> dict[str, Any]:
        return await invoke(
            "retrieval_artifact",
            "artifact",
            corpus_id,
            artifact_id,
            require_current=require_current,
        )

    async def snapshot(corpus_id: Identifier, profile_id: Identifier) -> dict[str, Any]:
        return await invoke(
            "retrieval_snapshot", "snapshot", corpus_id, SnapshotCreate(profile_id=profile_id)
        )

    return {
        "retrieval_contracts": contracts,
        "retrieval_list_corpora": list_corpora,
        "retrieval_list_sources": list_sources,
        "retrieval_list_artifacts": list_artifacts,
        "retrieval_list_jobs": list_jobs,
        "retrieval_resolve_source": resolve_source,
        "retrieval_create_corpus": create,
        "retrieval_corpus": corpus,
        "retrieval_submit": submit,
        "retrieval_job": job,
        "retrieval_job_action": action,
        "retrieval_search": search,
        "retrieval_artifact": artifact,
        "retrieval_snapshot": snapshot,
    }
