# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable GKB models, protocols, and versioned HTTP client."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import quote, urlparse

import httpx
from pydantic import Field, field_validator, model_validator

from ._base import ServiceAreaClient
from ._models import (
    MAX_PUBLIC_TEXT_LENGTH,
    WireModel,
    bounded_gkb_json,
    json_payload,
    path_identifier,
    utc_datetime,
)
from .artifacts import ArtifactDraft, KnowledgeArtifact, validate_artifact_id
from .errors import ServicesProtocolError


class ArtifactQuery(WireModel):
    """Filter for GKB artifacts: lexical text, project, bounding box, valid-time and creation-time
    ranges, sort order and result limit (default 20, at most 500).
    """

    ranking: Literal["lexical"] = "lexical"
    text: str | None = Field(default=None, max_length=16_384)
    project_id: str | None = Field(default=None, max_length=128)
    bbox: tuple[float, float, float, float] | None = None
    when_from: datetime | None = None
    when_to: datetime | None = None
    created_from: datetime | None = None
    created_to: datetime | None = None
    sort: (
        Literal[
            "auto",
            "project_created_desc",
            "relevance",
            "created_desc",
            "created_asc",
        ]
        | None
    ) = None
    limit: int = Field(default=20, ge=1, le=500)

    @field_validator("when_from", "when_to", "created_from", "created_to")
    @classmethod
    def _utc_bounds(cls, value: datetime | None, info) -> datetime | None:
        return utc_datetime(value, field_name=info.field_name)

    @field_validator("project_id")
    @classmethod
    def _safe_project_id(cls, value: str | None) -> str | None:
        return path_identifier(value, field_name="project id") if value is not None else None

    @model_validator(mode="after")
    def _valid_range(self) -> ArtifactQuery:
        if self.when_from and self.when_to and self.when_to < self.when_from:
            raise ValueError("when_to must not precede when_from")
        if self.created_from and self.created_to and self.created_to < self.created_from:
            raise ValueError("created_to must not precede created_from")
        if self.bbox is not None:
            west, south, east, north = self.bbox
            if not (-180 <= west <= 180 and -180 <= east <= 180):
                raise ValueError("bbox longitude must be between -180 and 180")
            if not (-90 <= south <= 90 and -90 <= north <= 90):
                raise ValueError("bbox latitude must be between -90 and 90")
            if east < west or north < south:
                raise ValueError("bbox maximums must not precede minimums")
        return self


class KnowledgeHit(WireModel):
    """An artifact returned by a query, with its canonical Markdown, front matter, score and matched
    sections.
    """

    artifact_id: str
    artifact_uri: str
    markdown: str = Field(max_length=MAX_PUBLIC_TEXT_LENGTH)
    metadata: dict[str, Any]
    score: float = 0.0
    access_path: str = "canonical"
    matched_sections: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    relations: tuple[dict[str, Any], ...] = ()

    @field_validator("artifact_id")
    @classmethod
    def _safe_artifact_id(cls, value: str) -> str:
        return validate_artifact_id(value)

    @field_validator("artifact_uri")
    @classmethod
    def _opaque_uri(cls, value: str) -> str:
        return validate_artifact_uri(value)

    @field_validator("metadata")
    @classmethod
    def _bounded_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return bounded_gkb_json(value)


class ArtifactQueryResponse(WireModel):
    """Hits of a GKB query and the access path that served them."""

    access_path: str
    hits: tuple[KnowledgeHit, ...] = ()


class GkbProjectInfo(WireModel):
    """A project with its artifact count and latest activity."""

    project_id: str
    artifact_count: int = Field(default=0, ge=0)
    latest_activity: datetime | None = None

    @field_validator("project_id")
    @classmethod
    def _safe_project(cls, value: str) -> str:
        return path_identifier(value, field_name="project id")


class GkbProjectList(WireModel):
    """Projects returned by ``GET /v1/gkb/projects``."""

    items: tuple[GkbProjectInfo, ...] = ()


class GkbSearchRequest(ArtifactQuery):
    """An artifact query plus a ``cursor`` to continue a paged search."""

    cursor: str | None = Field(default=None, max_length=256)


class GkbSearchResponse(WireModel):
    """A page of search hits with the cursor for the next page and the total match count."""

    access_path: str
    hits: tuple[KnowledgeHit, ...] = ()
    next_cursor: str | None = None
    total: int = Field(default=0, ge=0)


class GkbSearchPageResponse(GkbSearchResponse):
    """A search page that also carries the previous cursor and whether the result is complete."""

    previous_cursor: str | None = None
    complete: bool = True


class GkbBrowseRequest(ArtifactQuery):
    """A bounded lexical navigation query, independent of canonical retrieval."""

    ranking: Literal["lexical"] = "lexical"
    artifact_id: str | None = Field(default=None, max_length=255)
    limit: int = Field(default=50, ge=1, le=100)
    cursor: str | None = Field(default=None, max_length=2048)
    created_before: datetime | None = None

    @field_validator("created_before")
    @classmethod
    def _exclusive_time(cls, value):
        return utc_datetime(value, field_name="created_before")

    @model_validator(mode="after")
    def _exclusive_range(self):
        if self.created_from and self.created_before and self.created_before <= self.created_from:
            raise ValueError("created_before must follow created_from")
        return self

    @field_validator("artifact_id")
    @classmethod
    def _safe_artifact(cls, value):
        return validate_artifact_id(value) if value is not None else None


class GkbBrowseBounds(WireModel):
    """Bounding boxes of an artifact's geometry; two boxes when it crosses the antimeridian."""

    boxes: tuple[tuple[float, float, float, float], ...] = Field(max_length=2)
    crosses_antimeridian: bool = False

    @field_validator("boxes")
    @classmethod
    def _valid_boxes(cls, value):
        for west, south, east, north in value:
            if not all(math.isfinite(item) for item in (west, south, east, north)):
                raise ValueError("bounds must be finite")
            if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
                raise ValueError("bounds must be ordered WGS84 extents")
        return value


class GkbMapRequest(GkbBrowseRequest):
    """Browse request limited to the boxes of a map viewport (one or two)."""

    viewport_boxes: tuple[tuple[float, float, float, float], ...] = Field(
        min_length=1, max_length=2
    )

    @field_validator("viewport_boxes")
    @classmethod
    def _viewport(cls, value):
        return GkbBrowseBounds(boxes=value).boxes


class GkbTimelineRequest(GkbBrowseRequest):
    """Browse request that also sets the time range and number of buckets (default 100, at most 200)
    of
    a timeline overview.
    """

    range_from: datetime | None = None
    range_before: datetime | None = None
    bucket_count: int = Field(default=100, ge=1, le=200)

    @field_validator("range_from", "range_before")
    @classmethod
    def _utc_range(cls, value, info):
        return utc_datetime(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _range(self):
        if self.cursor:
            raise ValueError("timeline overview does not accept a cursor")
        if self.range_from and self.range_before and self.range_before <= self.range_from:
            raise ValueError("range_before must follow range_from")
        return self


class GkbTimelineBucket(WireModel):
    """Number of matching artifacts in one time bucket."""

    start: datetime
    end: datetime
    count: int = Field(ge=0)


class GkbBrowseRow(WireModel):
    """Compact, length-bounded summary of one artifact, with ``*_truncated`` flags for shortened
    text.
    """

    artifact_id: str = Field(max_length=255)
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    schema_version: str = Field(max_length=32)
    project_id: str = Field(max_length=128)
    document_type: str = Field(max_length=128)
    kind: str = Field(max_length=128)
    visibility: str = Field(max_length=32)
    title: str = Field(max_length=256)
    summary: str = Field(max_length=512)
    producer_truncated: bool = False
    source_version_truncated: bool = False
    title_truncated: bool = False
    summary_truncated: bool = False
    producer: str = Field(max_length=128)
    source_version: str | None = Field(default=None, max_length=128)
    agent: str | None = Field(default=None, max_length=128)
    run: str | None = Field(default=None, max_length=128)
    confidence: float = Field(ge=0, le=1)
    review_state: str | None = Field(default=None, max_length=32)
    created_at: datetime
    committed_at: datetime | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    geometry_bounds: GkbBrowseBounds | None = None
    evidence_count: int = Field(default=0, ge=0)
    outgoing_relation_count: int = Field(default=0, ge=0)
    tags: tuple[str, ...] = Field(default=(), max_length=3)
    tag_count: int = Field(default=0, ge=0)
    places: tuple[str, ...] = Field(default=(), max_length=3)
    place_count: int = Field(default=0, ge=0)
    relevance: float = Field(default=0, allow_inf_nan=False)

    @field_validator("artifact_id")
    @classmethod
    def _safe_artifact(cls, value):
        return validate_artifact_id(value)

    @field_validator("project_id")
    @classmethod
    def _safe_project(cls, value):
        return path_identifier(value, field_name="project id")

    @field_validator("tags", "places")
    @classmethod
    def _bounded_previews(cls, value):
        if any(len(item) > 128 for item in value):
            raise ValueError("browse previews exceed the text limit")
        return value


class GkbBrowseFreshness(WireModel):
    """How current a browse result is: committed and indexed counts and whether the index has caught
    up.
    """

    committed: int | None = Field(default=None, ge=0)
    indexed: int | None = Field(default=None, ge=0)
    snapshot: str
    complete: bool = False


class GkbBrowsePage(WireModel):
    """A page of browse rows with cursors, the access path (database projection or filesystem
    fallback), freshness and warnings.
    """

    rows: tuple[GkbBrowseRow, ...] = Field(default=(), max_length=100)
    next_cursor: str | None = None
    previous_cursor: str | None = None
    access_path: Literal["postgres_projection", "filesystem_fallback"]
    freshness: GkbBrowseFreshness
    warnings: tuple[str, ...] = ()


class GkbTimelineOverview(WireModel):
    """Time buckets of the matching artifacts, with the matching count and the full time range."""

    matching_count: int = Field(ge=0)
    full_from: datetime | None = None
    full_before: datetime | None = None
    buckets: tuple[GkbTimelineBucket, ...] = Field(default=(), max_length=200)
    access_path: Literal["postgres_projection"] = "postgres_projection"
    freshness: GkbBrowseFreshness
    warnings: tuple[str, ...] = ()


class GkbProjectSummary(WireModel):
    """A project's artifact and indexed counts and latest activity."""

    project_id: str = Field(max_length=128)
    artifact_count: int | None = Field(default=None, ge=0)
    indexed_count: int | None = Field(default=None, ge=0)
    latest_activity: datetime | None = None

    @field_validator("project_id")
    @classmethod
    def _safe_project(cls, value):
        return path_identifier(value, field_name="project id")


class GkbProjectSummaries(WireModel):
    """A page of project summaries; ``complete`` is false when the list may be partial."""

    items: tuple[GkbProjectSummary, ...] = Field(default=(), max_length=200)
    next_cursor: str | None = None
    complete: bool = False
    access_path: Literal["postgres_projection", "filesystem_fallback"]


class GkbRelationshipRequest(WireModel):
    """Request for the explicit relations of up to 100 artifacts, optionally within one project."""

    artifact_ids: tuple[str, ...] = Field(max_length=100)
    project_id: str | None = Field(default=None, max_length=128)

    @field_validator("artifact_ids")
    @classmethod
    def _safe_ids(cls, value):
        return tuple(validate_artifact_id(item) for item in value)

    @field_validator("project_id")
    @classmethod
    def _safe_project(cls, value):
        return path_identifier(value, field_name="project id") if value else None


class GkbRelationship(WireModel):
    """A typed relation between two artifacts, with its confidence."""

    source_artifact_id: str = Field(max_length=255)
    target_artifact_id: str = Field(max_length=255)
    relation_type: str = Field(max_length=128)
    confidence: float = Field(ge=0, le=1)

    @field_validator("source_artifact_id", "target_artifact_id")
    @classmethod
    def _safe_artifact(cls, value):
        return validate_artifact_id(value)


class GkbRelationships(WireModel):
    """Relations found for a request; ``complete`` is false when the list may be partial."""

    items: tuple[GkbRelationship, ...] = Field(default=(), max_length=500)
    complete: bool = False


class GkbVisualizationNode(WireModel):
    """A node of a project graph: an artifact with its label, kind, geometry and time."""

    id: str
    label: str = Field(max_length=512)
    kind: str = Field(default="artifact", max_length=128)
    project_id: str | None = None
    geometry: dict[str, Any] | None = None
    occurred_at: datetime | None = None


class GkbVisualizationEdge(WireModel):
    """A relation between two nodes of a project graph."""

    source: str
    target: str
    relation: str = Field(default="related", max_length=128)


class GkbVisualizationResponse(WireModel):
    """Nodes and edges of a project graph."""

    nodes: tuple[GkbVisualizationNode, ...] = ()
    edges: tuple[GkbVisualizationEdge, ...] = ()


class GkbActivityItem(WireModel):
    """A recently published artifact."""

    artifact_id: str
    artifact_uri: str
    project_id: str
    subject: str = Field(default="Untitled artifact", max_length=512)
    created_at: datetime
    content_hash: str


class GkbActivityResponse(WireModel):
    """Recent artifacts of a project."""

    items: tuple[GkbActivityItem, ...] = ()


class ContributionReceipt(WireModel):
    """Receipt for a published artifact: its ID, URI and content hash, whether it was committed,
    whether it was a duplicate replay, and the event sequence.
    """

    artifact_id: str
    artifact_uri: str
    content_hash: str
    durability: str = "committed"
    projection_state: str = "pending"
    event_sequence: int = Field(default=0, ge=0)
    duplicate: bool = False
    warnings: tuple[str, ...] = ()
    projections: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("artifact_id")
    @classmethod
    def _safe_artifact_id(cls, value: str) -> str:
        return validate_artifact_id(value)

    @field_validator("artifact_uri")
    @classmethod
    def _opaque_uri(cls, value: str) -> str:
        return validate_artifact_uri(value)

    @field_validator("content_hash")
    @classmethod
    def _valid_hash(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("content_hash must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def _committed(self) -> ContributionReceipt:
        if self.durability != "committed":
            raise ValueError("a successful receipt must be committed")
        return self


class ExtensionValidation(WireModel):
    """Validation status of one extension namespace of an artifact."""

    namespace: str
    status: str
    message: str = ""


class ArtifactValidation(WireModel):
    """Result of validating Markdown: ``valid``, the errors, and for valid input the artifact ID,
    content hash and metadata.
    """

    valid: bool
    errors: tuple[str, ...] = ()
    artifact_id: str | None = None
    content_hash: str | None = None
    metadata: dict[str, Any] | None = None
    extension_validation: tuple[ExtensionValidation, ...] = ()

    @field_validator("metadata")
    @classmethod
    def _bounded_metadata(cls, value):
        return bounded_gkb_json(value) if value is not None else None

    @model_validator(mode="after")
    def _consistent(self) -> ArtifactValidation:
        if self.valid and (not self.artifact_id or not self.content_hash or self.metadata is None):
            raise ValueError("valid artifact responses require identity and metadata")
        return self


class GkbArtifactResponse(WireModel):
    """A stored artifact's canonical Markdown, content hash, schema version and metadata."""

    artifact_id: str
    artifact_uri: str
    markdown: str = Field(max_length=MAX_PUBLIC_TEXT_LENGTH)
    content_hash: str
    schema_version: str
    metadata: dict[str, Any]

    @field_validator("artifact_id")
    @classmethod
    def _safe_artifact_id(cls, value: str) -> str:
        return validate_artifact_id(value)

    @field_validator("artifact_uri")
    @classmethod
    def _opaque_uri(cls, value: str) -> str:
        return validate_artifact_uri(value)

    @field_validator("metadata")
    @classmethod
    def _bounded_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return bounded_gkb_json(value)


class ExtensionSchemaDescription(WireModel):
    """An installed extension schema: namespace, version and SHA-256."""

    namespace: str = Field(max_length=256)
    version: str = Field(max_length=128)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExtensionSchemaList(WireModel):
    """Installed extension schemas."""

    items: tuple[ExtensionSchemaDescription, ...] = ()


@runtime_checkable
class KnowledgeSink(Protocol):
    """Protocol for objects that accept artifacts, such as ``GkbClient`` and the fakes."""

    def contribute(
        self,
        draft: ArtifactDraft,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionReceipt:
        """Publish a draft; see ``GkbClient.contribute``."""
        ...

    def contribute_artifact(
        self,
        artifact: KnowledgeArtifact,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionReceipt:
        """Publish a validated artifact; see ``GkbClient.contribute_artifact``."""
        ...

    def get(self, artifact_id: str) -> KnowledgeArtifact | None:
        """Read one artifact, or ``None``; see ``GkbClient.get``."""
        ...


@runtime_checkable
class KnowledgeReader(Protocol):
    """Protocol for objects that read artifacts, such as ``GkbClient`` and the fakes."""

    def query(self, query: ArtifactQuery) -> ArtifactQueryResponse:
        """Run an artifact query; see ``GkbClient.query``."""
        ...

    def search(self, query: ArtifactQuery) -> list[KnowledgeHit]:
        """Return the hits of an artifact query; see ``GkbClient.search``."""
        ...

    def get(self, artifact_id: str) -> KnowledgeArtifact | None:
        """Read one artifact, or ``None``; see ``GkbClient.get``."""
        ...


class GkbClient(ServiceAreaClient):
    """Publish and read canonical artifacts through the ``/v1/gkb`` API."""

    def validate(self, artifact: KnowledgeArtifact | str) -> ArtifactValidation:
        """Validate artifact Markdown without storing it (``POST /v1/gkb/artifacts/validate``).

        Args:
            artifact: A ``KnowledgeArtifact`` or Markdown text.

        Returns:
            The ``ArtifactValidation``; invalid Markdown is reported in it, not raised.

        Raises:
            TypeError: If ``artifact`` is neither a ``KnowledgeArtifact`` nor a string.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        markdown = artifact.markdown if isinstance(artifact, KnowledgeArtifact) else artifact
        if not isinstance(markdown, str):
            raise TypeError("artifact must be a KnowledgeArtifact or Markdown string")
        result = self._transport.request_json(
            "POST",
            "/v1/gkb/artifacts/validate",
            ArtifactValidation,
            operation="GKB artifact validation",
            json={"markdown": markdown},
        )
        assert isinstance(result, ArtifactValidation)
        return result

    def contribute(
        self,
        draft: ArtifactDraft,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionReceipt:
        """Render a draft and publish it (``POST /v1/gkb/artifacts``).

        Args:
            draft: The draft to publish.
            idempotency_key: Replay key; defaults to one derived from the content hash.

        Returns:
            The ``ContributionReceipt``.

        Raises:
            ValueError: If the draft is invalid or the key is malformed.
            ServicesConflictError: If the key was used for different content.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.contribute_artifact(
            KnowledgeArtifact.from_draft(draft),
            idempotency_key=idempotency_key,
        )

    def contribute_artifact(
        self,
        artifact: KnowledgeArtifact,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionReceipt:
        """Publish a validated artifact (``POST /v1/gkb/artifacts``).

        Args:
            artifact: The artifact to publish.
            idempotency_key: Replay key (1-256 visible ASCII characters); defaults to one derived
                from the content hash, so republishing identical content is a safe replay.

        Returns:
            The ``ContributionReceipt``.

        Raises:
            TypeError: If ``artifact`` is not a ``KnowledgeArtifact``.
            ValueError: If the key is malformed.
            ServicesConflictError: If the key was used for different content.
            ServicesProtocolError: If the receipt names a different artifact ID or content hash.
            ServicesClientError: On other transport or HTTP failures.
        """
        if not isinstance(artifact, KnowledgeArtifact):
            raise TypeError("artifact must be a KnowledgeArtifact")
        key = idempotency_key_for(artifact, supplied=idempotency_key)
        result = self._transport.request_json(
            "POST",
            "/v1/gkb/artifacts",
            ContributionReceipt,
            operation="GKB artifact contribution",
            headers={"Idempotency-Key": key},
            json={"markdown": artifact.markdown},
        )
        assert isinstance(result, ContributionReceipt)
        if result.artifact_id != artifact.artifact_id:
            raise ServicesProtocolError(
                "GeoNeMo Services GKB receipt returned a different artifact_id",
                operation="GKB artifact contribution",
            )
        if result.content_hash != artifact.content_hash:
            raise ServicesProtocolError(
                "GeoNeMo Services GKB receipt returned a different content_hash",
                operation="GKB artifact contribution",
            )
        return result

    def get(self, artifact_id: str) -> KnowledgeArtifact | None:
        """Read one artifact (``GET /v1/gkb/artifacts/{artifact_id}``).

        Args:
            artifact_id: Artifact identifier.

        Returns:
            The ``KnowledgeArtifact``, or ``None`` if it does not exist.

        Raises:
            UnsafeArtifactIdentifierError: If ``artifact_id`` is not a safe identifier.
            ServicesProtocolError: If the response is not valid canonical Markdown for that ID.
            ServicesClientError: On other transport or HTTP failures.
        """
        validated_id = validate_artifact_id(artifact_id)
        response = self._transport.request(
            "GET",
            f"/v1/gkb/artifacts/{quote(validated_id, safe='')}",
            operation="GKB artifact read",
            allow_not_found=True,
        )
        if response.status_code == 404:
            return None
        try:
            body = GkbArtifactResponse.model_validate(response.json())
        except (TypeError, ValueError):
            raise ServicesProtocolError(
                "GeoNeMo Services GKB read returned an invalid response",
                status_code=response.status_code,
                operation="GKB artifact read",
            ) from None
        markdown = body.markdown
        try:
            artifact = KnowledgeArtifact.parse(markdown)
        except (TypeError, ValueError):
            raise ServicesProtocolError(
                "GeoNeMo Services GKB read returned invalid canonical Markdown",
                status_code=response.status_code,
                operation="GKB artifact read",
            ) from None
        if artifact.artifact_id != validated_id:
            raise ServicesProtocolError(
                "GeoNeMo Services GKB read returned a different artifact_id",
                status_code=response.status_code,
                operation="GKB artifact read",
            )
        if (
            artifact.content_hash != body.content_hash
            or artifact.metadata != body.metadata
            or artifact.schema_version != body.schema_version
        ):
            raise ServicesProtocolError(
                "GKB read canonical content disagrees with response metadata",
                operation="GKB artifact read",
            )
        return artifact

    def query(self, query: ArtifactQuery) -> ArtifactQueryResponse:
        """Query artifacts (``POST /v1/gkb/query``).

        Args:
            query: The query.

        Returns:
            An ``ArtifactQueryResponse``; every hit is checked to be valid canonical Markdown for
            its ID.

        Raises:
            TypeError: If ``query`` is not an ``ArtifactQuery``.
            ServicesProtocolError: If a hit is invalid or mismatched.
            ServicesClientError: On other transport or HTTP failures.
        """
        if not isinstance(query, ArtifactQuery):
            raise TypeError("query must be an ArtifactQuery")
        result = self._transport.request_json(
            "POST",
            "/v1/gkb/query",
            ArtifactQueryResponse,
            operation="GKB query",
            json=json_payload(query),
        )
        assert isinstance(result, ArtifactQueryResponse)
        for hit in result.hits:
            try:
                artifact = KnowledgeArtifact.parse(hit.markdown)
            except (TypeError, ValueError):
                raise ServicesProtocolError(
                    "GeoNeMo Services GKB query returned invalid canonical Markdown",
                    operation="GKB query",
                ) from None
            if artifact.artifact_id != hit.artifact_id:
                raise ServicesProtocolError(
                    "GeoNeMo Services GKB query returned mismatched artifact identity",
                    operation="GKB query",
                )
        return result

    def search(self, query: ArtifactQuery) -> list[KnowledgeHit]:
        """Query artifacts and return only the hits (``POST /v1/gkb/query``).

        Args:
            query: The query.

        Returns:
            The list of ``KnowledgeHit``.

        Raises:
            TypeError: If ``query`` is not an ``ArtifactQuery``.
            ServicesProtocolError: If a hit is invalid or mismatched.
            ServicesClientError: On other transport or HTTP failures.
        """
        return list(self.query(query).hits)

    def catalog_page(self, query: GkbBrowseRequest) -> GkbBrowsePage:
        """Browse compact artifact rows (``POST /v1/gkb/catalog-page``).

        Args:
            query: Filters, page size and cursor.

        Returns:
            A ``GkbBrowsePage``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._transport.request_json(
            "POST",
            "/v1/gkb/catalog-page",
            GkbBrowsePage,
            operation="GKB compact catalog",
            json=json_payload(query),
        )

    def map_page(self, query: GkbMapRequest) -> GkbBrowsePage:
        """Browse compact rows inside a map viewport (``POST /v1/gkb/map-page``).

        Args:
            query: Filters, viewport boxes, page size and cursor.

        Returns:
            A ``GkbBrowsePage``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._transport.request_json(
            "POST",
            "/v1/gkb/map-page",
            GkbBrowsePage,
            operation="GKB viewport browse",
            json=json_payload(query),
        )

    def timeline_overview(self, query: GkbTimelineRequest) -> GkbTimelineOverview:
        """Count matching artifacts per time bucket (``POST /v1/gkb/timeline-overview``).

        Args:
            query: Filters, time range and bucket count.

        Returns:
            A ``GkbTimelineOverview``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._transport.request_json(
            "POST",
            "/v1/gkb/timeline-overview",
            GkbTimelineOverview,
            operation="GKB timeline overview",
            json=json_payload(query),
        )

    def project_summaries(self) -> GkbProjectSummaries:
        """Summarize every project (``GET /v1/gkb/project-summaries``).

        Returns:
            The ``GkbProjectSummaries``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._transport.request_json(
            "GET",
            "/v1/gkb/project-summaries",
            GkbProjectSummaries,
            operation="GKB project summaries",
        )

    def relationships(self, query: GkbRelationshipRequest) -> GkbRelationships:
        """Read the explicit relations of some artifacts (``POST /v1/gkb/relationships``).

        Args:
            query: Artifact IDs and optional project.

        Returns:
            The ``GkbRelationships``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._transport.request_json(
            "POST",
            "/v1/gkb/relationships",
            GkbRelationships,
            operation="GKB explicit relationships",
            json=json_payload(query),
        )

    def list_projects(self) -> list[GkbProjectInfo]:
        """List projects (``GET /v1/gkb/projects``).

        Returns:
            The ``GkbProjectInfo`` entries.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "GET",
            "/v1/gkb/projects",
            GkbProjectList,
            operation="GKB project listing",
        )
        assert isinstance(result, GkbProjectList)
        return list(result.items)

    def structured_search(self, query: GkbSearchRequest) -> GkbSearchResponse:
        """Search artifacts with a structured query (``POST /v1/gkb/search``).

        Args:
            query: Search filters, limit and cursor.

        Returns:
            A ``GkbSearchResponse``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "POST",
            "/v1/gkb/search",
            GkbSearchResponse,
            operation="GKB structured search",
            json=json_payload(query),
        )
        assert isinstance(result, GkbSearchResponse)
        return result

    def structured_search_page(self, query: GkbSearchRequest) -> GkbSearchPageResponse:
        """Search artifacts with paging cursors in both directions (``POST /v1/gkb/search-page``).

        Args:
            query: Search filters, limit and cursor.

        Returns:
            A ``GkbSearchPageResponse``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "POST",
            "/v1/gkb/search-page",
            GkbSearchPageResponse,
            operation="GKB paged structured search",
            json=json_payload(query),
        )
        assert isinstance(result, GkbSearchPageResponse)
        return result

    def visualization(self, project_id: str) -> GkbVisualizationResponse:
        """Get a project's artifact graph (``GET /v1/gkb/projects/{project_id}/visualization``).

        Args:
            project_id: Project identifier.

        Returns:
            The ``GkbVisualizationResponse``.

        Raises:
            ValueError: If ``project_id`` is not a safe identifier.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        project = path_identifier(project_id, field_name="project id")
        result = self._transport.request_json(
            "GET",
            f"/v1/gkb/projects/{quote(project, safe='')}/visualization",
            GkbVisualizationResponse,
            operation="GKB visualization",
        )
        assert isinstance(result, GkbVisualizationResponse)
        return result

    def activity(self, project_id: str) -> GkbActivityResponse:
        """List a project's recent artifacts (``GET /v1/gkb/projects/{project_id}/activity``).

        Args:
            project_id: Project identifier.

        Returns:
            The ``GkbActivityResponse``.

        Raises:
            ValueError: If ``project_id`` is not a safe identifier.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        project = path_identifier(project_id, field_name="project id")
        result = self._transport.request_json(
            "GET",
            f"/v1/gkb/projects/{quote(project, safe='')}/activity",
            GkbActivityResponse,
            operation="GKB activity",
        )
        assert isinstance(result, GkbActivityResponse)
        return result


def idempotency_key_for(
    artifact: KnowledgeArtifact,
    *,
    supplied: str | None = None,
) -> str:
    """Return a valid replay key, defaulting to canonical content identity."""

    key = supplied if supplied is not None else f"gkb-artifact:{artifact.content_hash}"
    return validate_idempotency_key(key)


def validate_idempotency_key(key: str) -> str:
    """Validate an HTTP idempotency key without logging or normalizing it."""

    if (
        not isinstance(key, str)
        or not key
        or key != key.strip()
        or len(key) > 256
        or any(ord(character) < 33 or ord(character) > 126 for character in key)
    ):
        raise ValueError("idempotency_key must contain 1-256 visible ASCII characters")
    return key


def public_artifact_uri(artifact_id: str) -> str:
    """Return the opaque ``gkb://artifact/{artifact_id}`` URI of an artifact.

    Raises:
        UnsafeArtifactIdentifierError: If ``artifact_id`` is not a safe identifier.
    """
    return f"gkb://artifact/{quote(validate_artifact_id(artifact_id), safe='')}"


def validate_artifact_uri(value: str) -> str:
    """Return ``value`` if it is a canonical ``gkb://artifact/...`` URI.

    Raises:
        ValueError: If it is not.
    """
    parsed = urlparse(value)
    if parsed.scheme != "gkb" or parsed.netloc != "artifact" or parsed.query or parsed.fragment:
        raise ValueError("artifact_uri must be an opaque gkb://artifact identifier")
    artifact_id = parsed.path.removeprefix("/")
    validate_artifact_id(artifact_id)
    if value != public_artifact_uri(artifact_id):
        raise ValueError("artifact_uri must use the canonical opaque form")
    return value


def _artifact_markdown(response: httpx.Response) -> str:
    content_type = response.headers.get("content-type", "").partition(";")[0].strip()
    if content_type in {"application/json", "application/problem+json"}:
        try:
            payload = response.json()
        except ValueError:
            raise ServicesProtocolError(
                "GeoNeMo Services GKB read returned invalid JSON",
                status_code=response.status_code,
                operation="GKB artifact read",
            ) from None
        markdown = payload.get("markdown") if isinstance(payload, dict) else None
        if not isinstance(markdown, str):
            raise ServicesProtocolError(
                "GeoNeMo Services GKB read response is missing markdown",
                status_code=response.status_code,
                operation="GKB artifact read",
            )
        return markdown
    return response.text


__all__ = [
    "ArtifactQuery",
    "ArtifactQueryResponse",
    "ArtifactValidation",
    "ContributionReceipt",
    "ExtensionSchemaDescription",
    "ExtensionSchemaList",
    "ExtensionValidation",
    "GkbArtifactResponse",
    "GkbClient",
    "KnowledgeHit",
    "KnowledgeReader",
    "KnowledgeSink",
    "idempotency_key_for",
    "public_artifact_uri",
    "validate_artifact_uri",
    "validate_idempotency_key",
]
