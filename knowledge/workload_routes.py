# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tools that let an agent workload call the toolkit's knowledge routes (#95, P212).

A workload credential grants tools, and each route needs one of them (decision P30).
Knowledge registers ``workload_tools`` with core (``part.py``), which asks it for every
workload request to a toolkit route, before the packs' registrations. It returns the tools
that let a workload call a route of the catalog, collection layers, the ontology, media,
the GKB or retrieval, or None for any other route, and checks what a route needs beyond its
tool: the project of the GKB artifact it names, the publication claim, retrieval's sources.

These are the rules the agent service applied when it held them (P30, P192), unchanged:
the same tools, checks, statuses and messages. A use case's tools that may call these
routes are added by the orchestration's admission (its route grants), not here.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from geonemo.core.orchestration import granted_tools
from geonemo.core.parts import CheckedTools

# Retrieval routes that name no corpus, so they read no sources.
_SOURCELESS = {"retrieval_contracts", "retrieval_resolve_source", "retrieval_list_corpora"}
_GKB_SEARCHES = (
    "/search",
    "/search-page",
    "/query",
    "/catalog-page",
    "/relationships",
    "/map-page",
    "/timeline-overview",
)


def workload_tools(
    request: Any, runtime: Any, principal: Any, body: dict[str, Any]
) -> frozenset[str] | None:
    """The tools that let a workload call one of knowledge's routes; None for other routes."""
    path, method = request.url.path, request.method
    if path.startswith("/v1/retrieval/"):
        return _retrieval(request, runtime, principal, body)
    grant = principal.grant or {}
    project = request.headers.get("x-geonemo-project-id", "default")
    allowed: set[str] = set()
    # Match layer routes by the segments after the collection ID so collection IDs such as
    # "layers" or "records" cannot change which tool a route requires.
    segments = path.split("/")
    layer_route = segments[1:4] == ["v1", "catalog", "collections"] and segments[5:6] == ["layers"]
    if path == "/v1/catalog/collections" and method == "GET":
        allowed = {"catalog_list_collections", "catalog_search", "catalog_summary"}
    elif layer_route:
        if method == "GET":
            allowed = (
                {"collection_layer_read"}
                if segments[7:8] == ["records"]
                else {"collection_layers_list"}
            )
        elif method == "POST" and len(segments) == 12 and segments[11] == "window":
            allowed = {"collection_layer_window"}
    elif path.startswith("/v1/ontology/"):
        if method == "GET":
            allowed = {"ontology_get", "ontology_search"}
        elif method == "POST" and path == "/v1/ontology/search":
            allowed = {"ontology_search"}
    elif path.startswith("/v1/catalog/"):
        if path.endswith("/scan") and method == "POST":
            allowed = {"catalog_scan"}
        elif path.endswith(("/search", "/search-page", "/facets")) and method == "POST":
            allowed = {"catalog_search"}
        elif path.endswith(("/stats", "/metadata-fields")) and method == "GET":
            allowed = {"catalog_summary", "catalog_extent", "catalog_overlap"}
        elif method == "GET" or (method == "POST" and path.endswith("/records/batch")):
            allowed = {"catalog_record", "catalog_get_record", "catalog_overlap"}
    elif path.startswith("/v1/media/") and method == "GET":
        allowed = {"media_inspect"}
    elif path.startswith("/v1/gkb/"):
        if path == "/v1/gkb/artifacts" and method == "POST":
            allowed = {"gkb_publish"}
            _publication(request, principal, grant, project, body)
        elif path.endswith(_GKB_SEARCHES) and method == "POST":
            allowed = {"gkb_search"}
            if body.get("project_id") != project:
                raise HTTPException(403, "outside workload project")
        elif method == "GET" and "/artifacts/" in path:
            allowed = {"gkb_read", "gkb_get_artifact"}
            artifact = runtime.repository.get(request.path_params.get("artifact_id", ""))
            if artifact is not None and artifact.metadata.get("project_id", "default") != project:
                raise HTTPException(403, "outside workload project")
    # A route none of these rules names is another part's, such as a pack's.
    return frozenset(allowed) if allowed else None


def _publication(request, principal, grant, project, body) -> None:
    """A GKB commit needs publication authority, in the workload's own project."""
    principal.require("gkb:publish")
    if not grant.get("publication"):
        raise HTTPException(403, "outside workload publication authority")
    from geonemo.core.api.schemas import GkbCommitRequest

    from .gkb.artifacts import KnowledgeArtifact, draft_from_dict

    # Match the public commit contract, including canonical Markdown.
    # Claimed JSON metadata must never override the committed project.
    try:
        contribution = GkbCommitRequest.model_validate(body)
        artifact = (
            KnowledgeArtifact.parse(contribution.markdown)
            if contribution.markdown is not None
            else KnowledgeArtifact.from_draft(draft_from_dict(contribution.draft or {}))
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "artifact contribution is invalid") from exc
    if artifact.metadata.get("project_id", "default") != project:
        raise HTTPException(403, "outside workload project")


def _retrieval(request, runtime, principal, body) -> frozenset[str]:
    """Retrieval checks its tool before its sources, and the sources itself."""
    from .embedding_retrieval.workload import authorize_sources, required_tool

    tool = required_tool(request.method, request.url.path)
    if tool is None or tool not in granted_tools(principal):
        raise HTTPException(403, "tool is outside workload authority")
    if tool not in _SOURCELESS:
        authorize_sources(
            getattr(runtime, "retrieval_service", None),
            principal,
            request.path_params.get("corpus_id") or body.get("corpus_id"),
            create=body if tool == "retrieval_create_corpus" else None,
        )
    if tool in {"retrieval_submit", "retrieval_search"}:
        if body.get("execution_setup_id") not in {None, "deployment"}:
            raise HTTPException(403, "workload setup is fixed at admission")
    return CheckedTools({tool})


__all__ = ["workload_tools"]
