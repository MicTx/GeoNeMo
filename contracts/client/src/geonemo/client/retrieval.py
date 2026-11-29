# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable contracts for the common corpus/retrieval service; no backend imports."""

from __future__ import annotations

import base64
from typing import Annotated, Any, Literal
from urllib.parse import quote

from pydantic import Field, field_validator, model_validator

from ._models import WireModel, bounded_json

Identifier = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
]


class RetrievalSource(WireModel):
    """A source a retrieval artifact was built from, identified by authority, source ID and
    revision.
    """

    authority: Identifier
    source_id: str = Field(min_length=1, max_length=4096)
    revision: str = Field(min_length=1, max_length=256)
    media_type: str = Field(min_length=1, max_length=128)
    metadata_json: str = Field(default="{}", max_length=16384)


class SourceResolve(WireModel):
    """Request to resolve a catalog, GKB or dataset source to a retrieval source; ``collection`` is
    required for catalog and dataset sources.
    """

    authority: Literal["catalog", "gkb", "dataset"]
    source_id: str = Field(min_length=1, max_length=1024)
    collection: Identifier | None = None

    @model_validator(mode="after")
    def collection_for_catalog(self):
        """Require ``collection`` for catalog and dataset sources and forbid it for GKB."""
        if (self.authority in {"catalog", "dataset"}) != (self.collection is not None):
            raise ValueError("collection is required for catalog and dataset sources")
        return self


class ResolvedSource(WireModel):
    """A resolved retrieval source with the ``source_key`` that corpora refer to it by."""

    source_key: Identifier
    source: RetrievalSource


class CorpusCreate(WireModel):
    """Request to create a corpus: ``maintained`` for one the service keeps up to date, otherwise a
    fixed set of captured ``sources``.
    """

    id: Identifier
    maintained: bool = False
    sources: list[RetrievalSource] = Field(default_factory=list, max_length=1000)

    @model_validator(mode="after")
    def fixed_membership(self):
        """Require captured sources for a fixed (not maintained) corpus."""
        if not self.maintained and not self.sources:
            raise ValueError("fixed corpora require captured sources")
        return self


class CorpusView(WireModel):
    """A corpus's identity, membership kind, revision and artifact counts."""

    id: str
    maintained: bool
    automatic: bool
    revision: int
    source_watermark: str | None
    manifest_id: str | None
    counts: dict[str, int]


class CorpusMetadata(WireModel):
    """Editable display name, description and tags of a corpus."""

    display_name: str = Field(default="", max_length=160)
    description: str = Field(default="", max_length=2000)
    tags: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(
        default_factory=list, max_length=16
    )


class CorpusSpaceView(WireModel):
    """One embedding space of a corpus: model, vector shape and counts, supported query types and
    filters.
    """

    id: str
    model: str
    dimension: int
    metric: str
    dtype: str
    output: str
    preparation_id: str
    weights_digest: str | None
    searchable_vectors: int | None
    retained_vectors: int | None
    complete_sources: int | None
    query_types: list[Literal["artifact", "vector", "text", "content"]]
    profile_id: str | None
    max_results: int
    encoding_enabled: bool
    score_kind: Literal["negative_distance", "similarity"]
    filters_supported: bool
    filter_fields: list[str] = Field(default_factory=list)


class CorpusSummary(WireModel):
    """A corpus's metadata, membership, vector counts, per-space details, readiness, job counts and
    the
    actions the caller may take.
    """

    id: str
    metadata: CorpusMetadata
    membership: Literal["fixed_release", "fixed", "maintained"]
    revision: int
    manifest_id: str | None
    source_watermark: str | None
    source_count: int
    source_unit: str
    source_families: list[str]
    searchable_vectors: int | None
    retained_vectors: int | None
    expected_vectors: int | None
    spaces: list[CorpusSpaceView]
    readiness: Literal[
        "ready", "partial", "empty", "importing", "building", "updating", "unknown", "unavailable"
    ]
    reason: str
    observed_at: float
    updated_at: float | None
    last_scan_at: float | None
    maintenance_paused: bool | None
    active_jobs: int
    failed_jobs: int
    activity_scope: Literal["current_account"] = "current_account"
    can_edit: bool
    can_maintain: bool
    can_generate: bool
    can_snapshot: bool


class CorpusDirectory(WireModel):
    """A page of corpus summaries with totals across the directory."""

    items: list[CorpusSummary]
    next_after: str | None = None
    total_datasets: int
    matched_datasets: int
    searchable_vectors: int
    unknown_vector_counts: int
    needs_attention: int
    active_jobs: int
    observed_at: float
    can_create: bool
    count_semantics: Literal["corpus_space_memberships"] = "corpus_space_memberships"


class RetrievalSample(WireModel):
    """A deterministic sample of artifacts from one corpus space."""

    items: list[RetrievalArtifactSummary]
    seed: str
    method: Literal["deterministic_id_window"] = "deterministic_id_window"
    membership_revision: int
    manifest_id: str | None


class RetrievalSnapshotSummary(WireModel):
    """A retrieval snapshot and whether it is the current one for its profile."""

    snapshot_id: str
    profile_id: str
    manifest_id: str | None
    current: bool


class RetrievalSnapshotPage(WireModel):
    """A page of snapshot summaries; pass ``next_after`` to continue."""

    items: list[RetrievalSnapshotSummary]
    next_after: str | None = None


class RetrievalCorpusPage(WireModel):
    """A page of corpora; pass ``next_after`` to continue."""

    items: list[CorpusView]
    next_after: str | None = None


class RetrievalSourcePage(WireModel):
    """A page of resolved sources; pass ``next_after`` to continue."""

    items: list[ResolvedSource]
    next_after: str | None = None


class RetrievalJobCreate(WireModel):
    """Request to make a source searchable (or keep its originals) in one space, with an idempotency
    key.
    """

    target: Literal["searchable", "originals"] = "searchable"
    source_key: Identifier
    space_id: Identifier
    execution_setup_id: Identifier
    idempotency_key: str = Field(min_length=1, max_length=256)


class RetrievalJobView(WireModel):
    """State and stage of a retrieval job, with the artifacts it produced."""

    id: str
    corpus_id: str
    state: str
    stage: str
    error: str | None = None
    artifact_ids: list[str] = Field(default_factory=list, max_length=256)


class RetrievalJobPage(WireModel):
    """A page of retrieval jobs; pass ``next_after`` to continue."""

    items: list[RetrievalJobView]
    next_after: str | None = None


class RetrievalJobAction(WireModel):
    """Request to pause, resume or cancel a job; ``retry_ambiguous`` retries work whose outcome is
    unknown.
    """

    action: Literal["pause", "resume", "cancel"]
    retry_ambiguous: bool = False


class RetrievalFilter(WireModel):
    """One metadata condition (``eq``, ``ne``, ``in``, ``gt``, ``gte``, ``lt``, ``lte`` or
    ``exists``)
    on a field.
    """

    field: str = Field(min_length=1, max_length=128)
    op: Literal["eq", "ne", "in", "gt", "gte", "lt", "lte", "exists"]
    value: Any

    @field_validator("value")
    @classmethod
    def bounded_value(cls, value):
        """Reject values that exceed the JSON size limits."""
        return bounded_json(value, max_items=128)


class MaintenanceSelection(WireModel):
    """What a maintained corpus follows: a catalog or GKB scope, narrowed by filters."""

    authority: Literal["catalog", "gkb"]
    scope: Identifier
    filters: list[RetrievalFilter] = Field(default_factory=list, max_length=32)


class MaintenanceBinding(WireModel):
    """Binds an embedding space to the execution setup that fills it."""

    space_id: Identifier
    execution_setup_id: Identifier


class MaintenanceConfigure(WireModel):
    """Request to configure maintenance: selection, one binding per space, and the scan interval in
    seconds.
    """

    selection: MaintenanceSelection
    bindings: list[MaintenanceBinding] = Field(min_length=1, max_length=8)
    interval_seconds: int = Field(default=300, ge=1, le=86400)

    @field_validator("bindings")
    @classmethod
    def unique_spaces(cls, values):
        """Reject two bindings for the same space."""
        if len({value.space_id for value in values}) != len(values):
            raise ValueError("maintenance spaces must be unique")
        return values


class MaintenanceAction(WireModel):
    """Request to pause or resume maintenance."""

    action: Literal["pause", "resume"]


class MaintenanceView(MaintenanceConfigure):
    """Maintenance configuration plus its owner, version, pause state, phase and last completed
    scan.
    """

    owner_id: str
    version: int
    paused: bool
    phase: str
    unavailable: int
    completed_watermark: str | None = None
    completed_at: float | None = None
    error: str | None = None


class VectorQuery(WireModel):
    """Search by a finite numeric vector."""

    kind: Literal["vector"] = "vector"
    values: list[Annotated[float, Field(strict=True)]] = Field(min_length=1, max_length=65536)

    @field_validator("values")
    @classmethod
    def bounded_vectors(cls, values):
        """Reject non-finite components."""
        import math

        if not all(math.isfinite(x) for x in values):
            raise ValueError("query vectors require bounded finite components")
        return values


class TextQuery(WireModel):
    """Search by text, encoded by the space's model."""

    kind: Literal["text"] = "text"
    text: str = Field(min_length=1, max_length=65536)


class RetainedArtifactQuery(WireModel):
    """Search by the vector of an artifact the corpus already holds."""

    kind: Literal["artifact"] = "artifact"
    artifact_id: Identifier


class ImportedVector(VectorQuery):
    """A precomputed vector with its locator and content and vector digests."""

    locator_json: str = Field(min_length=2, max_length=16384)
    content_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    vector_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class VectorImportCreate(WireModel):
    """Request to import precomputed vectors into a space, with producer provenance and an
    idempotency
    key.
    """

    source_key: Identifier
    space_id: Identifier
    idempotency_key: str = Field(min_length=1, max_length=256)
    producer: str = Field(min_length=1, max_length=256)
    producer_revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})$")
    dataset_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    items: list[ImportedVector] = Field(min_length=1, max_length=256)

    @field_validator("items")
    @classmethod
    def total_components(cls, values):
        """Reject imports above the total vector component budget."""
        if sum(len(item.values) for item in values) > 1048576:
            raise ValueError("import exceeds the vector component budget")
        return values


class PreparedMember(WireModel):
    """One prepared input (base64 content, at most 8 MiB) with its locator, digest and schema."""

    locator_json: str = Field(min_length=2, max_length=16384)
    content_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_id: str = Field(min_length=1, max_length=256)
    content_base64: str = Field(min_length=4, max_length=11184812)

    @field_validator("content_base64")
    @classmethod
    def bounded_content(cls, value):
        """Reject empty or oversized content."""
        content = base64.b64decode(value, validate=True)
        if not content or len(content) > 8 * 1024 * 1024:
            raise ValueError("prepared member exceeds byte budget")
        return value


class PreparedImportCreate(RetrievalJobCreate):
    """Job request that supplies prepared inputs instead of letting the service read the source."""

    recipe_id: Identifier
    producer: str = Field(min_length=1, max_length=256)
    producer_revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})$")
    items: list[PreparedMember] = Field(min_length=1, max_length=256)

    @field_validator("items")
    @classmethod
    def total_budget(cls, values):
        """Reject inputs above the aggregate byte budget (16 MiB)."""
        if (
            sum(len(base64.b64decode(item.content_base64, validate=True)) for item in values)
            > 16 * 1024 * 1024
        ):
            raise ValueError("prepared inputs exceed aggregate byte budget")
        return values


class ContentQuery(WireModel):
    """Search by content (base64, at most 8 MiB) of a given media type."""

    kind: Literal["content"] = "content"
    media_type: str = Field(min_length=1, max_length=128)
    content_base64: str = Field(min_length=4, max_length=11184812)

    @field_validator("content_base64")
    @classmethod
    def bounded_content(cls, value):
        """Reject empty or oversized content."""
        content = base64.b64decode(value, validate=True)
        if not content or len(content) > 8 * 1024 * 1024:
            raise ValueError("query content exceeds byte budget")
        return value


class RetrievalSearch(WireModel):
    """Search request: named queries (up to 8), run against a corpus with a profile, filters and a
    result limit (default 20, at most 500).
    """

    corpus_id: Identifier
    profile_id: Identifier
    queries: dict[
        str,
        Annotated[
            VectorQuery | TextQuery | ContentQuery | RetainedArtifactQuery,
            Field(discriminator="kind"),
        ],
    ] = Field(min_length=1, max_length=8)
    execution_setup_id: Identifier | None = None
    filters: list[RetrievalFilter] = Field(default_factory=list, max_length=32)
    limit: int = Field(default=20, ge=1, le=500)
    snapshot_id: Identifier | None = None
    require_current: bool = False

    @field_validator("queries")
    @classmethod
    def total_budget(cls, values):
        """Reject query vectors, text or content above the aggregate budgets."""
        if sum(len(q.values) for q in values.values() if q.kind == "vector") > 262144:
            raise ValueError("query vectors exceed component budget")
        if sum(len(q.text.encode("utf-8")) for q in values.values() if q.kind == "text") > 65536:
            raise ValueError("query text exceeds byte budget")
        if sum(len(q.content_base64) for q in values.values() if q.kind == "content") > 11184812:
            raise ValueError("query content exceeds aggregate byte budget")
        return values


class ProducerProvenance(WireModel):
    """Which producer and dataset revision an externally built artifact came from."""

    producer: str
    producer_revision: str
    dataset_revision: str


class RetrievalMatch(WireModel):
    """One artifact that matched a query, with its rank, score and source."""

    artifact_id: str
    representation_id: str
    source: RetrievalSource
    space_id: str
    locator: dict[str, Any]
    rank: int
    score: float
    origin: Literal["geonemo", "external"] = "geonemo"
    producer: ProducerProvenance | None = None


class RetrievalItem(WireModel):
    """A fused result: the combined score and the per-query matches behind it."""

    id: str
    score: float
    matches: list[RetrievalMatch]


class RetrievalArtifactSummary(WireModel):
    """An artifact's identity, source, space, locator and digests, without its vector."""

    artifact_id: str
    representation_id: str
    source: RetrievalSource
    recipe_id: str
    space_id: str
    locator: dict[str, Any]
    vector_digest: str
    dtype: Literal["float32", "float64"]
    origin: Literal["geonemo", "external"] = "geonemo"
    producer: ProducerProvenance | None = None
    dimension: int | None = None
    content_digest: str | None = None


class RetrievalArtifact(RetrievalArtifactSummary):
    """An artifact summary with its vector ``values``."""

    values: list[float] = Field(min_length=1, max_length=65536)


class RetrievalArtifactPage(WireModel):
    """A page of artifact summaries; pass ``next_after`` to continue."""

    items: list[RetrievalArtifactSummary]
    next_after: str | None = None


class RetrievalResult(WireModel):
    """Search response: fused items and the snapshot, membership and coverage they were computed on.

    ``partial`` is true when some sources were not searchable and ``truncated`` when results were
    cut at the limit.
    """

    items: list[RetrievalItem]
    profile_id: str
    manifest_id: str | None
    snapshot_id: str | None
    historical: bool
    membership_revision: int
    source_watermark: str | None
    coverage: dict[str, int]
    partial: bool
    truncated: bool
    fusion: Literal["reciprocal_rank_fusion"]


class SnapshotCreate(WireModel):
    """Request to pin the corpus state for a profile."""

    profile_id: Identifier


class SnapshotView(WireModel):
    """The ID of a created snapshot."""

    snapshot_id: str


class RetrievalContracts(WireModel):
    """Spaces, recipes, profiles and dataset names the service supports."""

    spaces: list[dict[str, Any]]
    recipes: list[dict[str, Any]]
    profiles: list[dict[str, Any]]
    datasets: list[Identifier] = Field(default_factory=list, max_length=64)


class RetrievalClient:
    """Corpora, sources, jobs, artifacts and search under ``/v1/retrieval``.

    Paged methods take ``after`` (the previous page's ``next_after``) and ``limit``.
    Every method raises ``ServicesClientError`` subclasses on transport or HTTP failure.

    Args:
        transport: Shared ``HttpTransport``.
    """

    def __init__(self, transport):
        self.transport = transport

    def _request(self, method, path, model, body=None, *, params=None):
        return self.transport.request_json(
            method,
            "/v1/retrieval" + path,
            model,
            operation="retrieval",
            params=params,
            json=body.model_dump(mode="json") if body else None,
        )

    def contracts(self):
        """Get the supported spaces, recipes, profiles and datasets (``/v1/retrieval/contracts``).

        Returns:
            The ``RetrievalContracts``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request("GET", "/contracts", RetrievalContracts)

    def resolve_source(self, body: SourceResolve):
        """Resolve a source to a ``source_key`` (``/v1/retrieval/sources/resolve``, ``POST``).

        Args:
            body: The source to resolve.

        Returns:
            The ``ResolvedSource``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request("POST", "/sources/resolve", ResolvedSource, body)

    def create_corpus(self, body: CorpusCreate):
        """Create a corpus (``/v1/retrieval/corpora``, ``POST``).

        Args:
            body: Corpus identifier and membership.

        Returns:
            The new ``CorpusView``.

        Raises:
            ServicesConflictError: If the corpus ID is taken.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request("POST", "/corpora", CorpusView, body)

    def corpus(self, corpus_id):
        """Get one corpus (``/v1/retrieval/corpora/{corpus_id}``).

        Args:
            corpus_id: Corpus identifier.

        Returns:
            The ``CorpusView``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request("GET", "/corpora/" + quote(corpus_id, safe=""), CorpusView)

    def maintenance(self, corpus_id):
        """Get a maintained corpus's configuration and state
        (``/v1/retrieval/corpora/{corpus_id}/maintenance``).

        Args:
            corpus_id: Corpus identifier.

        Returns:
            The ``MaintenanceView``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET", f"/corpora/{quote(corpus_id, safe='')}/maintenance", MaintenanceView
        )

    def configure_maintenance(self, corpus_id, body: MaintenanceConfigure):
        """Set a maintained corpus's selection, bindings and interval
        (``/v1/retrieval/corpora/{corpus_id}/maintenance``, ``PUT``).

        Args:
            corpus_id: Corpus identifier.
            body: The new configuration.

        Returns:
            The resulting ``MaintenanceView``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "PUT", f"/corpora/{quote(corpus_id, safe='')}/maintenance", MaintenanceView, body
        )

    def maintenance_action(self, corpus_id, action):
        """Pause or resume maintenance (``/v1/retrieval/corpora/{corpus_id}/maintenance/actions``).

        Args:
            corpus_id: Corpus identifier.
            action: ``pause`` or ``resume``.

        Returns:
            The resulting ``MaintenanceView``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "POST",
            f"/corpora/{quote(corpus_id, safe='')}/maintenance/actions",
            MaintenanceView,
            MaintenanceAction(action=action),
        )

    def corpora(self, *, after=None, limit=50, source_key=None):
        """List corpora (``/v1/retrieval/corpora``).

        Args:
            after: Cursor from the previous page.
            limit: Page size.
            source_key: Only corpora that contain this source.

        Returns:
            A ``RetrievalCorpusPage``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET",
            "/corpora",
            RetrievalCorpusPage,
            params={
                "limit": limit,
                **({"after": after} if after else {}),
                **({"source_key": source_key} if source_key else {}),
            },
        )

    def sources(self, corpus_id, *, after=None, limit=50):
        """List a corpus's sources (``/v1/retrieval/corpora/{corpus_id}/sources``).

        Args:
            corpus_id: Corpus identifier.
            after: Cursor from the previous page.
            limit: Page size.

        Returns:
            A ``RetrievalSourcePage``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET",
            f"/corpora/{quote(corpus_id, safe='')}/sources",
            RetrievalSourcePage,
            params={"limit": limit, **({"after": after} if after else {})},
        )

    def jobs(self, corpus_id, *, after=None, limit=50):
        """List a corpus's jobs (``/v1/retrieval/corpora/{corpus_id}/jobs``).

        Args:
            corpus_id: Corpus identifier.
            after: Cursor from the previous page.
            limit: Page size.

        Returns:
            A ``RetrievalJobPage``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET",
            f"/corpora/{quote(corpus_id, safe='')}/jobs",
            RetrievalJobPage,
            params={"limit": limit, **({"after": after} if after else {})},
        )

    def artifacts(self, corpus_id, *, source_key=None, after=None, limit=50, space_id=None):
        """List a corpus's artifacts (``/v1/retrieval/corpora/{corpus_id}/artifacts``).

        Args:
            corpus_id: Corpus identifier.
            source_key: Only artifacts of this source.
            after: Cursor from the previous page.
            limit: Page size.
            space_id: Only artifacts in this space.

        Returns:
            A ``RetrievalArtifactPage``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET",
            f"/corpora/{quote(corpus_id, safe='')}/artifacts",
            RetrievalArtifactPage,
            params={
                "limit": limit,
                **({"after": after} if after else {}),
                **({"source_key": source_key} if source_key else {}),
                **({"space_id": space_id} if space_id else {}),
            },
        )

    def directory(
        self,
        *,
        after=None,
        limit=50,
        search="",
        membership=None,
        family=None,
        model=None,
        readiness=None,
        sort="name",
        descending=False,
    ):
        """Browse corpora with filters and totals (``/v1/retrieval/directory``).

        Args:
            after: Cursor from the previous page.
            limit: Page size.
            search: Text to match against corpus names.
            membership: Only this membership kind.
            family: Only this source family.
            model: Only this embedding model.
            readiness: Only this readiness state.
            sort: Sort key; defaults to ``name``.
            descending: Reverse the sort order.

        Returns:
            A ``CorpusDirectory``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        params = {"limit": limit, "search": search, "sort": sort, "descending": descending}
        params.update(
            {
                k: v
                for k, v in {
                    "after": after,
                    "membership": membership,
                    "family": family,
                    "model": model,
                    "readiness": readiness,
                }.items()
                if v is not None
            }
        )
        return self._request("GET", "/directory", CorpusDirectory, params=params)

    def summary(self, corpus_id):
        """Get a corpus summary (``/v1/retrieval/corpora/{corpus_id}/summary``).

        Args:
            corpus_id: Corpus identifier.

        Returns:
            The ``CorpusSummary``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request("GET", f"/corpora/{quote(corpus_id, safe='')}/summary", CorpusSummary)

    def update_metadata(self, corpus_id, body: CorpusMetadata):
        """Replace a corpus's display name, description and tags
        (``/v1/retrieval/corpora/{corpus_id}/metadata``, ``PUT``).

        Args:
            corpus_id: Corpus identifier.
            body: The new metadata.

        Returns:
            The updated ``CorpusSummary``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "PUT", f"/corpora/{quote(corpus_id, safe='')}/metadata", CorpusSummary, body
        )

    def sample(self, corpus_id, space_id, *, seed="default", limit=12):
        """Sample artifacts from one space (``/v1/retrieval/corpora/{corpus_id}/sample``).

        Args:
            corpus_id: Corpus identifier.
            space_id: Space to sample.
            seed: Seed; the same seed gives the same sample.
            limit: Number of artifacts.

        Returns:
            A ``RetrievalSample``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET",
            f"/corpora/{quote(corpus_id, safe='')}/sample",
            RetrievalSample,
            params={"space_id": space_id, "seed": seed, "limit": limit},
        )

    def snapshots(self, corpus_id, *, after=None, limit=50):
        """List a corpus's snapshots (``/v1/retrieval/corpora/{corpus_id}/snapshots``).

        Args:
            corpus_id: Corpus identifier.
            after: Cursor from the previous page.
            limit: Page size.

        Returns:
            A ``RetrievalSnapshotPage``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET",
            f"/corpora/{quote(corpus_id, safe='')}/snapshots",
            RetrievalSnapshotPage,
            params={"limit": limit, **({"after": after} if after else {})},
        )

    def submit(self, corpus_id, body: RetrievalJobCreate):
        """Start a job that processes a source into a space
        (``/v1/retrieval/corpora/{corpus_id}/jobs``, ``POST``).

        Args:
            corpus_id: Corpus identifier.
            body: Source, space, execution setup and idempotency key.

        Returns:
            The ``RetrievalJobView``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesConflictError: If the idempotency key was used for a different request.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "POST", f"/corpora/{quote(corpus_id, safe='')}/jobs", RetrievalJobView, body
        )

    def import_vectors(self, corpus_id, body: VectorImportCreate):
        """Import precomputed vectors (``/v1/retrieval/corpora/{corpus_id}/imports``).

        Args:
            corpus_id: Corpus identifier.
            body: Vectors, provenance and idempotency key.

        Returns:
            The ``RetrievalJobView`` of the import.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "POST", f"/corpora/{quote(corpus_id, safe='')}/imports", RetrievalJobView, body
        )

    def submit_prepared(self, corpus_id, body: PreparedImportCreate):
        """Submit prepared inputs for processing (``/v1/retrieval/corpora/{corpus_id}/prepared-
        inputs``).

        Args:
            corpus_id: Corpus identifier.
            body: Prepared members and job settings.

        Returns:
            The ``RetrievalJobView``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "POST", f"/corpora/{quote(corpus_id, safe='')}/prepared-inputs", RetrievalJobView, body
        )

    def job(self, corpus_id, job_id):
        """Get one job (``/v1/retrieval/corpora/{corpus_id}/jobs/{job_id}``).

        Args:
            corpus_id: Corpus identifier.
            job_id: Job identifier.

        Returns:
            The ``RetrievalJobView``.

        Raises:
            ServicesNotFoundError: If the corpus or job does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET",
            f"/corpora/{quote(corpus_id, safe='')}/jobs/" + quote(job_id, safe=""),
            RetrievalJobView,
        )

    def action(self, corpus_id, job_id, body: RetrievalJobAction):
        """Pause, resume or cancel a job
        (``/v1/retrieval/corpora/{corpus_id}/jobs/{job_id}/actions``).

        Args:
            corpus_id: Corpus identifier.
            job_id: Job identifier.
            body: The action.

        Returns:
            The updated ``RetrievalJobView``.

        Raises:
            ServicesNotFoundError: If the corpus or job does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "POST",
            f"/corpora/{quote(corpus_id, safe='')}/jobs/" + quote(job_id, safe="") + "/actions",
            RetrievalJobView,
            body,
        )

    def search(self, body: RetrievalSearch):
        """Search a corpus (``/v1/retrieval/search``, ``POST``).

        Args:
            body: Named queries, corpus, profile, filters and limit.

        Returns:
            The fused ``RetrievalResult``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request("POST", "/search", RetrievalResult, body)

    def artifact(self, corpus_id, artifact_id, *, require_current=False):
        """Get one artifact with its vector
        (``/v1/retrieval/corpora/{corpus_id}/artifacts/{artifact_id}``).

        Args:
            corpus_id: Corpus identifier.
            artifact_id: Artifact identifier.
            require_current: Fail unless the artifact is current.

        Returns:
            The ``RetrievalArtifact``.

        Raises:
            ServicesNotFoundError: If the corpus or artifact does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "GET",
            f"/corpora/{quote(corpus_id, safe='')}/artifacts/{quote(artifact_id, safe='')}",
            RetrievalArtifact,
            params={"require_current": "true"} if require_current else None,
        )

    def snapshot(self, corpus_id, body: SnapshotCreate):
        """Pin the corpus state for a profile (``/v1/retrieval/corpora/{corpus_id}/snapshots``,
        ``POST``).

        Args:
            corpus_id: Corpus identifier.
            body: Profile to snapshot.

        Returns:
            The ``SnapshotView``.

        Raises:
            ServicesNotFoundError: If the corpus does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._request(
            "POST", f"/corpora/{quote(corpus_id, safe='')}/snapshots", SnapshotView, body
        )
