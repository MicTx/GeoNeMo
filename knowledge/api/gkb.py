# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical GKB contribution and query API."""

from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from datetime import datetime

from fastapi import APIRouter, Header, HTTPException, Path, Query, Request

from geonemo.client.gkb import ArtifactQuery as GkbQueryRequest
from geonemo.client.gkb import (
    ArtifactQueryResponse,
    ArtifactValidation,
    ContributionReceipt,
    ExtensionSchemaList,
    GkbActivityItem,
    GkbActivityResponse,
    GkbArtifactResponse,
    GkbBrowsePage,
    GkbBrowseRequest,
    GkbMapRequest,
    GkbProjectInfo,
    GkbProjectList,
    GkbProjectSummaries,
    GkbRelationshipRequest,
    GkbRelationships,
    GkbSearchPageResponse,
    GkbSearchRequest,
    GkbSearchResponse,
    GkbTimelineOverview,
    GkbTimelineRequest,
    GkbVisualizationEdge,
    GkbVisualizationNode,
    GkbVisualizationResponse,
    public_artifact_uri,
)
from geonemo.client.gkb import KnowledgeHit as PublicKnowledgeHit
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.api.schemas import GkbCommitRequest, GkbValidateRequest
from geonemo.core.conflicts import ConflictError
from geonemo.core.durable_calls import freeze_publication, publication_committed
from geonemo.core.idempotency import validate_idempotency_key

from ..gkb.artifacts import KnowledgeArtifact, draft_from_dict
from ..gkb.catalog import IdempotencyConflictError
from ..gkb.operations import FilesystemIdempotencyConflictError
from ..gkb.query import ArtifactQuery as InternalArtifactQuery
from ..gkb.repository import (
    ArtifactConflictError,
    UnsafeRepositoryPathError,
    _safe_component,
)

router = APIRouter(prefix="/v1/gkb", tags=["gkb"])


def _cursor_offset(value: str | None) -> int:
    if value is None:
        return 0
    try:
        decoded = urlsafe_b64decode(value + "=" * (-len(value) % 4)).decode("ascii")
        offset = int(decoded)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="invalid GKB cursor") from exc
    if not 0 <= offset <= 10_000:
        raise HTTPException(status_code=422, detail="invalid GKB cursor")
    return offset


def _next_cursor(offset: int | None) -> str | None:
    if offset is None:
        return None
    return urlsafe_b64encode(str(offset).encode("ascii")).decode("ascii").rstrip("=")


def _previous_cursor(offset: int, limit: int) -> str | None:
    if offset <= 0:
        return None
    return _next_cursor(max(0, offset - limit))


def _knowledge_hit(hit) -> PublicKnowledgeHit:
    return PublicKnowledgeHit(
        artifact_id=hit.artifact_id,
        artifact_uri=public_artifact_uri(hit.artifact_id),
        markdown=hit.markdown,
        metadata=hit.metadata,
        score=hit.score,
        access_path=hit.access_path,
        matched_sections=tuple(hit.matched_sections),
        warnings=_public_warnings(hit.warnings),
        relations=tuple(hit.relations),
    )


def _require_enabled(runtime: RuntimeDep) -> None:
    if not runtime.settings.gkb_enabled:
        raise HTTPException(status_code=503, detail="GKB capability is disabled")


def _report(runtime: RuntimeDep, exc: BaseException, operation: str) -> None:
    runtime.error_reporter.capture(exc, component="gkb-api", operation=operation)


def _public_warnings(warnings: list[str]) -> tuple[str, ...]:
    result: list[str] = []
    for warning in warnings:
        lowered = warning.casefold()
        if "catalog registration" in lowered:
            message = "canonical Markdown is durable; catalog reconciliation is pending"
        elif "approximate" in lowered:
            message = "semantic ranking covers a bounded approximate candidate set"
        elif "semantic" in lowered:
            message = "semantic ranking is unavailable; lexical ranking returned"
        elif "projection content hash" in lowered:
            message = "projection is stale; canonical Markdown returned"
        elif "filesystem" in lowered or "local" in lowered or "path" in lowered:
            message = "canonical artifact contains a non-portable evidence reference"
        else:
            message = "GKB completed with a degraded optional capability"
        if message not in result:
            result.append(message)
    return tuple(result)


def _public_projections(projections: dict[str, dict]) -> dict[str, dict]:
    public: dict[str, dict] = {}
    for name, state in projections.items():
        public[name] = {
            key: value
            for key, value in state.items()
            if key in {"projection", "version", "status", "indexed_at"}
        }
        if state.get("error"):
            public[name]["error"] = "projection unavailable"
    return public


def _browser(runtime):
    if getattr(runtime, "gkb_browser", None) is None:
        from ..gkb.browse import GkbBrowser

        runtime.gkb_browser = GkbBrowser(
            runtime.repository,
            runtime.artifact_catalog,
            runtime.error_reporter,
        )
    return runtime.gkb_browser


@router.post(
    "/catalog-page",
    operation_id="browseGkbCatalog",
    response_model=GkbBrowsePage,
    summary="Browse GKB catalog",
)
def catalog_page(request: GkbBrowseRequest, runtime: RuntimeDep) -> GkbBrowsePage:
    """Returns one page of GKB artifacts for browsing, filtered and ordered by the request (lexical
    ranking only). An invalid or expired cursor returns 422; refresh and start again. Returns 503
    when the GKB capability is disabled.
    """
    _require_enabled(runtime)
    try:
        return _browser(runtime).page(request)
    except ValueError as exc:
        raise HTTPException(
            422, "invalid or expired GKB browse cursor; refresh the results"
        ) from exc


@router.post(
    "/map-page", operation_id="browseGkbMap", response_model=GkbBrowsePage, summary="Browse GKB map"
)
def map_page(request: GkbMapRequest, runtime: RuntimeDep) -> GkbBrowsePage:
    """Returns one page of GKB artifacts that fall inside one or two map viewport boxes, with the
    same filters and cursors as the catalog page. Returns 503 when the GKB capability is disabled.
    """
    _require_enabled(runtime)
    try:
        return _browser(runtime).map_page(request)
    except ValueError as exc:
        raise HTTPException(
            422, "invalid or expired GKB browse cursor; refresh the results"
        ) from exc
    except Exception as exc:
        _report(runtime, exc, "map-page")
        raise HTTPException(503, "GKB viewport projection unavailable; refresh to retry") from exc


@router.post(
    "/timeline-overview",
    operation_id="getGkbTimelineOverview",
    response_model=GkbTimelineOverview,
    summary="Get GKB timeline overview",
)
def timeline_overview(request: GkbTimelineRequest, runtime: RuntimeDep) -> GkbTimelineOverview:
    """Summarises GKB artifacts into time buckets (default 100, at most 200) for a timeline view.
    Returns 503 when the capability is disabled or the projection is unavailable.
    """
    _require_enabled(runtime)
    try:
        return _browser(runtime).timeline_overview(request)
    except Exception as exc:
        _report(runtime, exc, "timeline-overview")
        raise HTTPException(503, "GKB timeline projection unavailable; refresh to retry") from exc


@router.get(
    "/project-summaries",
    operation_id="listGkbProjectSummaries",
    response_model=GkbProjectSummaries,
    summary="List GKB project summaries",
)
def project_summaries(
    runtime: RuntimeDep,
    limit: int = Query(default=200, ge=1, le=200),
    cursor: str | None = Query(default=None, max_length=128),
) -> GkbProjectSummaries:
    """Lists project summaries, up to `limit` (at most 200) per page, with `cursor` for the next
    page. Returns 503 when the GKB capability is disabled.
    """
    _require_enabled(runtime)
    try:
        return _browser(runtime).projects(limit, cursor)
    except ValueError as exc:
        raise HTTPException(422, "invalid project cursor") from exc


@router.post(
    "/relationships",
    operation_id="getGkbRelationships",
    response_model=GkbRelationships,
    summary="Get GKB relationships",
)
def relationships(request: GkbRelationshipRequest, runtime: RuntimeDep) -> GkbRelationships:
    """Returns the explicit relations of up to 100 artifacts, optionally within one project. Returns
    503 when the GKB capability is disabled.
    """
    _require_enabled(runtime)
    return _browser(runtime).relationships(request)


@router.post(
    "/artifacts/validate",
    operation_id="validateGkbArtifact",
    response_model=ArtifactValidation,
    summary="Validate GKB artifact",
)
def validate_artifact(request: GkbValidateRequest, runtime: RuntimeDep) -> ArtifactValidation:
    """Checks artifact Markdown without saving it. Always answers 200; `valid` is false and `errors`
    is set when it fails. Returns 503 when the GKB capability is disabled.
    """
    _require_enabled(runtime)
    try:
        artifact = runtime.validate_artifact(request.markdown)
    except (TypeError, ValueError) as exc:
        _report(runtime, exc, "validate-artifact")
        return ArtifactValidation(valid=False, errors=("artifact validation failed",))
    return ArtifactValidation(
        valid=True,
        errors=(),
        artifact_id=artifact.artifact_id,
        content_hash=artifact.content_hash,
        metadata=artifact.metadata,
    )


@router.get(
    "/extension-schemas",
    summary="List GKB extension schemas",
    operation_id="listGkbExtensionSchemas",
    response_model=ExtensionSchemaList,
)
def list_extension_schemas(runtime: RuntimeDep) -> ExtensionSchemaList:
    """List only service-pinned schema identity, never executable tool code."""
    _require_enabled(runtime)
    return ExtensionSchemaList.model_validate({"items": runtime.extension_registry.describe()})


@router.post(
    "/artifacts",
    status_code=201,
    operation_id="commitGkbArtifact",
    response_model=ContributionReceipt,
    summary="Commit GKB artifact",
)
def commit_artifact(
    request: GkbCommitRequest,
    runtime: RuntimeDep,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> ContributionReceipt:
    """Commits an artifact, from Markdown or a draft, to the canonical store. The `Idempotency-Key`
    header is required (400 when missing or invalid). A repeat with the same body returns the
    original receipt with `duplicate` set; a conflicting body or existing artifact returns 409. The
    receipt reports durability and projection state.
    """
    _require_enabled(runtime)
    try:
        key = validate_idempotency_key(idempotency_key or "")
    except ValueError as exc:
        _report(runtime, exc, "validate-idempotency-key")
        raise HTTPException(status_code=400, detail="invalid Idempotency-Key header") from exc
    try:
        artifact = (
            KnowledgeArtifact.parse(request.markdown)
            if request.markdown is not None
            else KnowledgeArtifact.from_draft(draft_from_dict(request.draft or {}))
        )
        artifact, intent = freeze_publication(runtime, artifact, key)
        result = runtime.knowledge_sink.contribute_artifact(artifact, idempotency_key=key)
        publication_committed(runtime, intent, result)
    except (
        ConflictError,
        ArtifactConflictError,
        IdempotencyConflictError,
        FilesystemIdempotencyConflictError,
    ) as exc:
        _report(runtime, exc, "commit-conflict")
        raise HTTPException(
            status_code=409,
            detail="artifact contribution conflicts with existing state",
        ) from exc
    except (TypeError, ValueError) as exc:
        _report(runtime, exc, "commit-validation")
        raise HTTPException(status_code=422, detail="artifact contribution is invalid") from exc
    return ContributionReceipt(
        artifact_id=result.artifact_id,
        artifact_uri=public_artifact_uri(result.artifact_id),
        content_hash=result.content_hash,
        durability=result.durability,
        projection_state=result.projection_state,
        event_sequence=result.event_sequence,
        duplicate=result.duplicate,
        warnings=_public_warnings(result.warnings),
        projections=_public_projections(result.projections),
    )


@router.get(
    "/artifacts/{artifact_id}",
    operation_id="getGkbArtifact",
    response_model=GkbArtifactResponse,
    summary="Get GKB artifact",
)
def get_artifact(artifact_id: str, runtime: RuntimeDep) -> GkbArtifactResponse:
    """Returns one artifact by ID. Returns 404 when it does not exist and 422 for an invalid ID."""
    _require_enabled(runtime)
    try:
        _safe_component(artifact_id, field="artifact_id")
        artifact = runtime.knowledge_reader.get(artifact_id)
    except UnsafeRepositoryPathError as exc:
        _report(runtime, exc, "get-validation")
        raise HTTPException(status_code=422, detail="invalid artifact identifier") from exc
    if artifact is None:
        raise HTTPException(status_code=404, detail="artifact not found")
    return GkbArtifactResponse(
        artifact_id=artifact.artifact_id,
        artifact_uri=public_artifact_uri(artifact.artifact_id),
        markdown=artifact.markdown,
        content_hash=artifact.content_hash,
        schema_version=artifact.schema_version,
        metadata=artifact.metadata,
    )


@router.post(
    "/query",
    operation_id="queryGkbArtifacts",
    response_model=ArtifactQueryResponse,
    summary="Query GKB artifacts",
)
def query_artifacts(request: GkbQueryRequest, runtime: RuntimeDep) -> ArtifactQueryResponse:
    """Lists artifacts matching text, project, bounding box, time and creation-time filters, with
    lexical ranking and a result `limit`. Returns 422 for an invalid query.
    """
    _require_enabled(runtime)
    if request.project_id is not None:
        try:
            _safe_component(request.project_id, field="project_id")
        except UnsafeRepositoryPathError as exc:
            _report(runtime, exc, "query-project-validation")
            raise HTTPException(status_code=422, detail="invalid project identifier") from exc
    query = InternalArtifactQuery(
        text=request.text,
        project_id=request.project_id,
        bbox=request.bbox,
        when_from=request.when_from,
        when_to=request.when_to,
        created_from=request.created_from,
        created_to=request.created_to,
        sort=request.sort or "auto",
        limit=request.limit,
        ranking="lexical",
    )
    try:
        hits = runtime.knowledge_reader.search(query)
    except (TypeError, ValueError) as exc:
        _report(runtime, exc, "query-validation")
        raise HTTPException(status_code=422, detail="invalid GKB query") from exc
    access_path = hits[0].access_path if hits else "canonical_filesystem"
    return ArtifactQueryResponse(
        access_path=access_path,
        hits=tuple(_knowledge_hit(hit) for hit in hits),
    )


@router.get(
    "/projects",
    operation_id="listGkbProjects",
    response_model=GkbProjectList,
    summary="List GKB projects",
)
def list_projects(runtime: RuntimeDep) -> GkbProjectList:
    """Lists the projects found in the canonical store with each one's artifact count and latest
    activity. Only the first 10,000 artifacts are scanned.
    """
    _require_enabled(runtime)
    projects: dict[str, dict] = {}
    try:
        for index, artifact in enumerate(runtime.repository.iter_artifacts()):
            if index >= 10_000:
                break
            project_id = str(artifact.metadata.get("project_id") or "default")
            state = projects.setdefault(project_id, {"count": 0, "latest": None})
            state["count"] += 1
            created = artifact.metadata.get("created_at")
            if created is not None:
                parsed = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
                if state["latest"] is None or parsed > state["latest"]:
                    state["latest"] = parsed
    except Exception as exc:  # noqa: BLE001
        _report(runtime, exc, "list-projects")
        raise HTTPException(status_code=503, detail="GKB projects are unavailable") from exc
    return GkbProjectList(
        items=tuple(
            GkbProjectInfo(
                project_id=project_id,
                artifact_count=state["count"],
                latest_activity=state["latest"],
            )
            for project_id, state in sorted(projects.items())
        )
    )


@router.post(
    "/search-page",
    operation_id="searchGkbArtifactPage",
    response_model=GkbSearchPageResponse,
    summary="Search GKB artifacts with total",
)
@router.post(
    "/search",
    operation_id="searchGkbArtifacts",
    response_model=GkbSearchResponse,
    summary="Search GKB artifacts",
)
def structured_search(
    request: GkbSearchRequest, runtime: RuntimeDep, http_request: Request
) -> GkbSearchPageResponse:
    """Searches artifacts with structured filters, in pages; pass `next_cursor` back as `cursor` for
    the next page. The `/search-page` form also returns `total`. Returns 503 when the GKB capability
    is disabled.
    """
    _require_enabled(runtime)
    offset = _cursor_offset(request.cursor)
    scan_limit = min(10_001, offset + request.limit + 1)
    internal = InternalArtifactQuery(
        text=request.text,
        project_id=request.project_id,
        bbox=request.bbox,
        when_from=request.when_from,
        when_to=request.when_to,
        created_from=request.created_from,
        created_to=request.created_to,
        sort=request.sort or "auto",
        limit=scan_limit,
        ranking="lexical",
    )
    try:
        hits = runtime.knowledge_reader.search(internal)
    except (TypeError, ValueError) as exc:
        _report(runtime, exc, "structured-search-validation")
        raise HTTPException(status_code=422, detail="invalid GKB search") from exc
    page = hits[offset : offset + request.limit]
    has_more = len(hits) > offset + request.limit
    return GkbSearchPageResponse(
        access_path=page[0].access_path if page else "canonical_filesystem",
        hits=tuple(_knowledge_hit(hit) for hit in page),
        next_cursor=_next_cursor(offset + len(page)) if has_more else None,
        previous_cursor=_previous_cursor(offset, request.limit),
        complete=len(hits) < 10_001,
        total=len(hits),
    )


def _project_hits(runtime: RuntimeDep, project_id: str):
    try:
        _safe_component(project_id, field="project_id")
        return runtime.knowledge_reader.search(
            InternalArtifactQuery(project_id=project_id, limit=500)
        )
    except UnsafeRepositoryPathError as exc:
        raise HTTPException(status_code=422, detail="invalid project identifier") from exc


@router.get(
    "/projects/{project_id}/visualization",
    operation_id="getGkbVisualization",
    response_model=GkbVisualizationResponse,
    summary="Get GKB project graph",
)
def visualization(
    runtime: RuntimeDep,
    project_id: str = Path(min_length=1, max_length=128),
) -> GkbVisualizationResponse:
    """Returns a project's artifacts and their links as nodes and edges for graph display."""
    _require_enabled(runtime)
    hits = _project_hits(runtime, project_id)
    nodes = []
    edges = []
    identities = {hit.artifact_id for hit in hits}
    for hit in hits:
        metadata = hit.metadata
        created = metadata.get("created_at")
        nodes.append(
            GkbVisualizationNode(
                id=hit.artifact_id,
                label=str(metadata.get("subject") or metadata.get("title") or hit.artifact_id),
                kind=str(metadata.get("document_type") or "artifact"),
                project_id=project_id,
                geometry=metadata.get("geometry"),
                occurred_at=created,
            )
        )
        for relation in hit.relations:
            target = str(relation.get("target_artifact_id") or relation.get("target") or "")
            if target in identities:
                edges.append(
                    GkbVisualizationEdge(
                        source=hit.artifact_id,
                        target=target,
                        relation=str(relation.get("relation") or relation.get("type") or "related"),
                    )
                )
    return GkbVisualizationResponse(nodes=tuple(nodes), edges=tuple(edges))


@router.get(
    "/projects/{project_id}/activity",
    operation_id="getGkbActivity",
    response_model=GkbActivityResponse,
    summary="Get GKB project activity",
)
def activity(
    runtime: RuntimeDep,
    project_id: str = Path(min_length=1, max_length=128),
) -> GkbActivityResponse:
    """Returns a project's artifacts as activity entries based on their creation times."""
    _require_enabled(runtime)
    items = []
    for hit in _project_hits(runtime, project_id):
        metadata = hit.metadata
        created = metadata.get("created_at")
        if created is None:
            continue
        canonical = runtime.repository.get(hit.artifact_id)
        if canonical is None:
            continue
        items.append(
            GkbActivityItem(
                artifact_id=hit.artifact_id,
                artifact_uri=public_artifact_uri(hit.artifact_id),
                project_id=project_id,
                subject=str(
                    metadata.get("subject") or metadata.get("title") or "Untitled artifact"
                ),
                created_at=created,
                content_hash=str(metadata.get("content_hash") or canonical.content_hash),
            )
        )
    items.sort(key=lambda item: (item.created_at, item.artifact_id), reverse=True)
    return GkbActivityResponse(items=tuple(items))
