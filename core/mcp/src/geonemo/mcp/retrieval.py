# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hosted retrieval tools use the public client and creation-time model binding."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from geonemo.client.retrieval import (
    CorpusCreate,
    Identifier,
    RetrievalJobAction,
    RetrievalJobCreate,
    RetrievalSearch,
    SnapshotCreate,
    SourceResolve,
)
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

TOOL_NAMES = frozenset(
    {
        "retrieval_contracts",
        "retrieval_list_corpora",
        "retrieval_list_sources",
        "retrieval_list_artifacts",
        "retrieval_list_jobs",
        "retrieval_resolve_source",
        "retrieval_create_corpus",
        "retrieval_corpus",
        "retrieval_submit",
        "retrieval_job",
        "retrieval_job_action",
        "retrieval_search",
        "retrieval_artifact",
        "retrieval_snapshot",
    }
)


def register(server, scope, invoke):
    def tool(name, *, read=True):
        return server.tool(
            name=name,
            structured_output=True,
            annotations=ToolAnnotations(
                readOnlyHint=read,
                destructiveHint=False,
                idempotentHint=read,
                openWorldHint=False,
            ),
        )

    def require(name):
        if scope is None or name not in scope.allowed_tools:
            raise ToolError("retrieval tool requires an admitted deployment scope")

    @tool("retrieval_contracts")
    async def contracts() -> dict[str, Any]:
        """List the spaces, recipes and retrieval profiles this deployment enables."""
        require("retrieval_contracts")
        return (await invoke(lambda c: c.retrieval.contracts())).model_dump(mode="json")

    @tool("retrieval_list_corpora")
    async def list_corpora(
        after: Identifier | None = None,
        limit: int = 50,
        source_key: Identifier | None = None,
    ) -> dict[str, Any]:
        """List a page of corpora in the deployment scope; filter by source_key."""
        require("retrieval_list_corpora")
        return (
            await invoke(
                lambda c: c.retrieval.corpora(after=after, limit=limit, source_key=source_key)
            )
        ).model_dump(mode="json")

    @tool("retrieval_list_sources")
    async def list_sources(
        corpus_id: Identifier, after: Identifier | None = None, limit: int = 50
    ) -> dict[str, Any]:
        """List a page of the sources captured in one corpus (corpus_id)."""
        require("retrieval_list_sources")
        return (
            await invoke(lambda c: c.retrieval.sources(corpus_id, after=after, limit=limit))
        ).model_dump(mode="json")

    @tool("retrieval_list_artifacts")
    async def list_artifacts(
        corpus_id: Identifier,
        source_key: Identifier | None = None,
        after: Identifier | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List a corpus's stored artifacts (identity and provenance, no vectors)."""
        require("retrieval_list_artifacts")
        return (
            await invoke(
                lambda c: c.retrieval.artifacts(
                    corpus_id, source_key=source_key, after=after, limit=limit
                )
            )
        ).model_dump(mode="json")

    @tool("retrieval_list_jobs")
    async def list_jobs(
        corpus_id: Identifier, after: Identifier | None = None, limit: int = 50
    ) -> dict[str, Any]:
        """List a page of this deployment's embedding jobs for one corpus."""
        require("retrieval_list_jobs")
        return (
            await invoke(lambda c: c.retrieval.jobs(corpus_id, after=after, limit=limit))
        ).model_dump(mode="json")

    @tool("retrieval_create_corpus", read=False)
    async def create(corpus_id: Identifier, sources: list[dict[str, Any]]) -> dict[str, Any]:
        """Create a corpus from catalog, dataset or GKB sources at their current revisions."""
        require("retrieval_create_corpus")
        body = CorpusCreate(id=corpus_id, sources=sources)
        for source in body.sources:
            try:
                if source.authority in {"catalog", "dataset"}:
                    key = json.loads(source.source_id)
                    allowed = (
                        isinstance(key, list)
                        and len(key) == 2
                        and key[0]
                        in (
                            scope.allowed_collections
                            if source.authority == "catalog"
                            else scope.allowed_datasets
                        )
                    )
                elif source.authority == "gkb":
                    allowed = (
                        json.loads(source.metadata_json).get("project_id", "default")
                        == scope.project_id
                    )
                else:
                    allowed = False
            except (ValueError, TypeError, AttributeError):
                allowed = False
            if not allowed:
                raise ToolError("source is outside the deployment scope")
        return (await invoke(lambda c: c.retrieval.create_corpus(body))).model_dump(mode="json")

    @tool("retrieval_resolve_source")
    async def resolve_source(request: SourceResolve) -> dict[str, Any]:
        """Resolve a source reference to its descriptor and submission key; copy both unchanged."""
        require("retrieval_resolve_source")
        if request.authority == "catalog" and request.collection not in scope.allowed_collections:
            raise ToolError("source is outside the deployment scope")
        if request.authority == "dataset" and request.collection not in scope.allowed_datasets:
            raise ToolError("dataset is outside the deployment scope")
        # Services checks canonical GKB project metadata against the workload grant.
        return (await invoke(lambda c: c.retrieval.resolve_source(request))).model_dump(mode="json")

    @tool("retrieval_corpus")
    async def corpus(corpus_id: Identifier) -> dict[str, Any]:
        """Read one corpus: its sources and coverage. Vectors may await indexing."""
        require("retrieval_corpus")
        return (await invoke(lambda c: c.retrieval.corpus(corpus_id))).model_dump(mode="json")

    @tool("retrieval_submit", read=False)
    async def submit(
        corpus_id: Identifier,
        source_key: Identifier,
        space_id: Identifier,
        request_id: Identifier,
    ) -> dict[str, Any]:
        """Queue embedding of one corpus source in a space; reuse request_id on retries."""
        require("retrieval_submit")
        key = hashlib.sha256(
            json.dumps(
                [scope.instance_id, scope.project_id, corpus_id, source_key, space_id, request_id],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        body = RetrievalJobCreate(
            source_key=source_key,
            space_id=space_id,
            execution_setup_id="deployment",
            idempotency_key=key,
        )
        return (await invoke(lambda c: c.retrieval.submit(corpus_id, body))).model_dump(mode="json")

    @tool("retrieval_job")
    async def job(corpus_id: Identifier, job_id: Identifier) -> dict[str, Any]:
        """Read one embedding job (corpus_id, job_id): its state and current stage."""
        require("retrieval_job")
        return (await invoke(lambda c: c.retrieval.job(corpus_id, job_id))).model_dump(mode="json")

    @tool("retrieval_job_action", read=False)
    async def action(
        corpus_id: Identifier,
        job_id: Identifier,
        request: RetrievalJobAction,
    ) -> dict[str, Any]:
        """Pause, resume or cancel one embedding job; returns the job."""
        require("retrieval_job_action")
        return (
            await invoke(
                lambda c: c.retrieval.action(
                    corpus_id,
                    job_id,
                    request,
                )
            )
        ).model_dump(mode="json")

    @tool("retrieval_search")
    async def search(request: RetrievalSearch) -> dict[str, Any]:
        """Similarity search over one corpus; returns ranked hits with coverage and snapshot."""
        require("retrieval_search")
        if request.execution_setup_id not in {None, "deployment"}:
            raise ToolError("embedding setup is fixed at deployment")
        request = request.model_copy(update={"execution_setup_id": "deployment"})
        return (await invoke(lambda c: c.retrieval.search(request))).model_dump(mode="json")

    @tool("retrieval_artifact")
    async def artifact(
        corpus_id: Identifier,
        artifact_id: Identifier,
        require_current: bool = False,
    ) -> dict[str, Any]:
        """Read one stored artifact: its verified vector and provenance. Runs no model."""
        require("retrieval_artifact")
        return (
            await invoke(
                lambda c: c.retrieval.artifact(
                    corpus_id,
                    artifact_id,
                    require_current=require_current,
                )
            )
        ).model_dump(mode="json")

    @tool("retrieval_snapshot", read=False)
    async def snapshot(corpus_id: Identifier, profile_id: Identifier) -> dict[str, Any]:
        """Publish a corpus snapshot for a profile once its representations are searchable."""
        require("retrieval_snapshot")
        return (
            await invoke(
                lambda c: c.retrieval.snapshot(
                    corpus_id,
                    SnapshotCreate(profile_id=profile_id),
                )
            )
        ).model_dump(mode="json")
