# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned common retrieval surface; all persistence/execution stays in Services."""

from fastapi import APIRouter, HTTPException, Query, Request

from geonemo.client.retrieval import (
    CorpusCreate,
    CorpusDirectory,
    CorpusMetadata,
    CorpusSummary,
    CorpusView,
    MaintenanceAction,
    MaintenanceConfigure,
    MaintenanceView,
    PreparedImportCreate,
    ResolvedSource,
    RetrievalArtifact,
    RetrievalArtifactPage,
    RetrievalContracts,
    RetrievalCorpusPage,
    RetrievalJobAction,
    RetrievalJobCreate,
    RetrievalJobPage,
    RetrievalJobView,
    RetrievalResult,
    RetrievalSample,
    RetrievalSearch,
    RetrievalSnapshotPage,
    RetrievalSourcePage,
    SnapshotCreate,
    SnapshotView,
    SourceResolve,
    VectorImportCreate,
)

from ..embedding_retrieval.contracts import RetrievalError

router = APIRouter(prefix="/v1/retrieval", tags=["retrieval"])


def service(request):
    value = getattr(request.app.state.runtime, "retrieval_service", None)
    if value is None:
        raise HTTPException(
            503, {"code": "DISABLED_CAPABILITY", "message": "shared retrieval is not configured"}
        )
    return value


def invoke(operation, *args):
    try:
        return operation(*args)
    except RetrievalError as exc:
        status = {
            "NOT_FOUND": 404,
            "SOURCE_UNAVAILABLE": 404,
            "CONFLICT": 409,
            "LEASE_HELD": 409,
            "LEASE_LOST": 409,
            "NOT_RUNNABLE": 409,
            "STALE_SOURCE": 409,
            "INCOMPLETE_SNAPSHOT": 409,
            "AMBIGUOUS_PROVIDER_OUTCOME": 409,
            "INCOMPATIBLE_SPACE": 422,
            "INCOMPATIBLE_QUERY": 422,
            "INCOMPATIBLE_RECIPE": 422,
            "INVALID_SOURCE": 422,
            "BUDGET_EXHAUSTED": 422,
            "FIXED_CORPUS": 409,
        }.get(exc.code, 503)
        raise HTTPException(status, {"code": exc.code, "message": str(exc)}) from None
    except ValueError:
        raise HTTPException(
            422, {"code": "INVALID_CONTRACT", "message": "request violates the retrieval contract"}
        ) from None


@router.get("/contracts", response_model=RetrievalContracts, summary="Get retrieval contracts")
def contracts(request: Request):
    """Returns the retrieval profiles, embedding spaces and limits this deployment enables."""
    return service(request).contracts(request.state.principal)


@router.post("/corpora", response_model=CorpusView, status_code=201, summary="Create corpus")
def create(body: CorpusCreate, request: Request):
    """Creates a corpus: either a fixed set of captured sources, or a maintained corpus the service
    keeps up to date.
    """
    return invoke(service(request).create_corpus, request.state.principal, body)


@router.get("/corpora", response_model=RetrievalCorpusPage, summary="List corpora")
def corpora(
    request: Request,
    after: str | None = Query(None, max_length=128),
    source_key: str | None = Query(None, max_length=128),
    limit: int = Query(50, ge=1, le=100),
):
    """Lists corpora, paged by `after` and `limit` (at most 100), optionally for one
    `source_key`.
    """
    return invoke(service(request).corpora, request.state.principal, after, limit, source_key)


@router.get(
    "/corpora/{corpus_id}/sources",
    response_model=RetrievalSourcePage,
    summary="List corpus sources",
)
def sources(
    corpus_id: str,
    request: Request,
    after: str | None = Query(None, max_length=128),
    limit: int = Query(50, ge=1, le=100),
):
    """Lists a corpus's sources, paged by `after` and `limit` (at most 100)."""
    return invoke(
        service(request).corpus_page, request.state.principal, corpus_id, "source", after, limit
    )


@router.get(
    "/corpora/{corpus_id}/jobs", response_model=RetrievalJobPage, summary="List corpus jobs"
)
def jobs(
    corpus_id: str,
    request: Request,
    after: str | None = Query(None, max_length=128),
    limit: int = Query(50, ge=1, le=100),
):
    """Lists a corpus's retrieval jobs, paged by `after` and `limit` (at most 100)."""
    return invoke(
        service(request).corpus_page, request.state.principal, corpus_id, "job", after, limit
    )


@router.get(
    "/corpora/{corpus_id}/artifacts",
    response_model=RetrievalArtifactPage,
    summary="List corpus artifacts",
)
def artifacts(
    corpus_id: str,
    request: Request,
    source_key: str | None = Query(None, max_length=128),
    after: str | None = Query(None, max_length=128),
    limit: int = Query(50, ge=1, le=100),
    space_id: str | None = Query(None, max_length=128),
):
    """Lists a corpus's artifacts, optionally for one `source_key` or `space_id`, paged by `after`
    and `limit` (at most 100).
    """
    return invoke(
        service(request).artifact_page,
        request.state.principal,
        corpus_id,
        source_key,
        after,
        limit,
        space_id,
    )


@router.get("/directory", response_model=CorpusDirectory, summary="List corpus directory")
def directory(
    request: Request,
    after: str | None = Query(None, max_length=2048),
    limit: int = Query(50, ge=1, le=100),
    search: str = Query("", max_length=256),
    membership: str | None = Query(None, pattern="^(fixed_release|fixed|maintained)$"),
    family: str | None = Query(None, max_length=128),
    model: str | None = Query(None, max_length=256),
    readiness: str | None = Query(
        None, pattern="^(ready|partial|empty|importing|building|updating|unknown|unavailable)$"
    ),
    sort: str = Query("name", pattern="^(name|vectors|freshness)$"),
    descending: bool = False,
):
    """Lists corpus summaries with filters for search text, membership kind, model family, model and
    readiness, sorted by name, vector count or freshness, and paged by `after` and `limit` (at most
    100). Also returns totals across the directory.
    """
    return invoke(
        lambda: service(request).workspace.directory(
            request.state.principal,
            after=after,
            limit=limit,
            search=search,
            membership=membership,
            family=family,
            model=model,
            readiness=readiness,
            sort=sort,
            descending=descending,
        )
    )


@router.get(
    "/corpora/{corpus_id}/summary", response_model=CorpusSummary, summary="Get corpus summary"
)
def summary(corpus_id: str, request: Request):
    """Returns a corpus's metadata, membership, vector counts, per-space details, readiness and job
    counts, with the actions the caller may take.
    """
    return invoke(service(request).workspace.summary, request.state.principal, corpus_id)


@router.put(
    "/corpora/{corpus_id}/metadata", response_model=CorpusSummary, summary="Update corpus metadata"
)
def metadata(corpus_id: str, body: CorpusMetadata, request: Request):
    """Replaces a corpus's display name, description and tags and returns its summary."""
    return invoke(service(request).workspace.metadata, request.state.principal, corpus_id, body)


@router.get(
    "/corpora/{corpus_id}/sample", response_model=RetrievalSample, summary="Sample corpus artifacts"
)
def sample(
    corpus_id: str,
    request: Request,
    space_id: str = Query(..., max_length=128),
    seed: str = Query("default", min_length=1, max_length=128),
    limit: int = Query(12, ge=1, le=32),
):
    """Returns up to `limit` (at most 32) artifacts from one embedding space, chosen
    deterministically by `seed`.
    """
    return invoke(
        service(request).workspace.sample, request.state.principal, corpus_id, space_id, seed, limit
    )


@router.get(
    "/corpora/{corpus_id}/snapshots",
    response_model=RetrievalSnapshotPage,
    summary="List corpus snapshots",
)
def snapshots(
    corpus_id: str,
    request: Request,
    after: str | None = Query(None, max_length=128),
    limit: int = Query(50, ge=1, le=100),
):
    """Lists a corpus's snapshots, paged by `after` and `limit` (at most 100)."""
    return invoke(
        service(request).workspace.snapshots, request.state.principal, corpus_id, after, limit
    )


@router.post("/sources/resolve", response_model=ResolvedSource, summary="Resolve retrieval source")
def resolve_source(body: SourceResolve, request: Request):
    """Resolves a catalog, GKB or dataset source identity to a retrieval source without reading
    payloads or calling a model. `collection` is required for catalog and dataset sources. Read-only
    despite using POST.
    """
    return invoke(service(request).resolve_source, request.state.principal, body)


@router.get("/corpora/{corpus_id}", response_model=CorpusView, summary="Get corpus")
def corpus(corpus_id: str, request: Request):
    """Returns one corpus. Requires read access to it."""
    s = service(request)
    s.authorize(request.state.principal, corpus_id, "read")
    return invoke(s.corpus_view, corpus_id)


@router.put(
    "/corpora/{corpus_id}/maintenance",
    response_model=MaintenanceView,
    summary="Configure corpus maintenance",
)
def configure_maintenance(corpus_id: str, body: MaintenanceConfigure, request: Request):
    """Sets what a maintained corpus follows: the catalog or GKB selection and filters, one binding
    of execution setup per embedding space, and the scan interval in seconds (1 to 86400).
    """
    return invoke(
        service(request).maintenance_policies.configure, request.state.principal, corpus_id, body
    )


@router.get(
    "/corpora/{corpus_id}/maintenance",
    response_model=MaintenanceView,
    summary="Get corpus maintenance",
)
def maintenance(corpus_id: str, request: Request):
    """Returns a corpus's maintenance configuration with its version, pause state, phase and last
    completed scan.
    """
    return invoke(service(request).maintenance_policies.get, request.state.principal, corpus_id)


@router.post(
    "/corpora/{corpus_id}/maintenance/actions",
    response_model=MaintenanceView,
    summary="Pause or resume maintenance",
)
def maintenance_action(corpus_id: str, body: MaintenanceAction, request: Request):
    """Pauses or resumes a corpus's maintenance and returns its updated state."""
    return invoke(
        service(request).maintenance_policies.action, request.state.principal, corpus_id, body
    )


@router.post(
    "/corpora/{corpus_id}/jobs",
    response_model=RetrievalJobView,
    status_code=202,
    summary="Submit retrieval job",
)
def submit(corpus_id: str, body: RetrievalJobCreate, request: Request):
    """Queues a job that makes one source searchable, or keeps its originals, in one embedding
    space. Returns 202 with the job; poll the job for progress. The body's `idempotency_key` makes a
    retry return the same job.
    """
    return invoke(service(request).submit, request.state.principal, corpus_id, body)


@router.post(
    "/corpora/{corpus_id}/imports",
    response_model=RetrievalJobView,
    status_code=202,
    summary="Import precomputed vectors",
)
def import_vectors(corpus_id: str, body: VectorImportCreate, request: Request):
    """Queues a job that imports precomputed vectors into an embedding space, recording the producer
    and its revision. Returns 202 with the job. The body's `idempotency_key` makes a retry return
    the same job. Returns 503 when external vector imports are not enabled.
    """
    return invoke(service(request).import_vectors, request.state.principal, corpus_id, body)


@router.post(
    "/corpora/{corpus_id}/prepared-inputs",
    response_model=RetrievalJobView,
    status_code=202,
    summary="Submit prepared inputs",
)
def submit_prepared(corpus_id: str, body: PreparedImportCreate, request: Request):
    """Queues a job from prepared inputs the caller supplies instead of having the service read the
    source. Returns 202 with the job. Returns 503 when prepared inputs are not enabled.
    """
    return invoke(service(request).submit_prepared, request.state.principal, corpus_id, body)


@router.get(
    "/corpora/{corpus_id}/jobs/{job_id}",
    response_model=RetrievalJobView,
    summary="Get retrieval job",
)
def job(corpus_id: str, job_id: str, request: Request):
    """Returns a job's state, stage, error and the artifacts it produced."""
    return invoke(service(request).job, request.state.principal, corpus_id, job_id)


@router.post(
    "/corpora/{corpus_id}/jobs/{job_id}/actions",
    response_model=RetrievalJobView,
    summary="Act on retrieval job",
)
def action(corpus_id: str, job_id: str, body: RetrievalJobAction, request: Request):
    """Pauses, resumes or cancels a job. `retry_ambiguous` retries work whose outcome is unknown."""
    return invoke(service(request).job, request.state.principal, corpus_id, job_id, body)


@router.post("/search", response_model=RetrievalResult, summary="Search retrieval corpora")
def search(body: RetrievalSearch, request: Request):
    """Runs up to 8 named queries (vector, text, content or retained artifact) against a corpus with
    a profile, filters and a result `limit` (default 20, at most 500). `snapshot_id` repeats an
    earlier state. Read-only despite using POST; needs only `services:read`. Returns 503 when the
    profile is not enabled.
    """
    return invoke(service(request).search, request.state.principal, body)


@router.get(
    "/corpora/{corpus_id}/artifacts/{artifact_id}",
    response_model=RetrievalArtifact,
    summary="Get corpus artifact",
)
def artifact(corpus_id: str, artifact_id: str, request: Request, require_current: bool = False):
    """Returns one retained artifact of a corpus. With `require_current=true` it fails unless the
    artifact is current. Returns 503 when original artifact reads are unavailable.
    """
    return invoke(
        service(request).artifact, request.state.principal, corpus_id, artifact_id, require_current
    )


@router.post(
    "/corpora/{corpus_id}/snapshots",
    response_model=SnapshotView,
    status_code=201,
    summary="Create corpus snapshot",
)
def snapshot(corpus_id: str, body: SnapshotCreate, request: Request):
    """Pins the corpus's current state for a retrieval profile and returns the snapshot ID. Searches
    that name the snapshot give repeatable results. Returns 503 when the profile is not enabled.
    """
    return invoke(service(request).snapshot, request.state.principal, corpus_id, body)
