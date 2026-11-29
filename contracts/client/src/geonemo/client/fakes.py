# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic in-memory clients for credential-free consumer tests."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ._models import json_payload
from .artifacts import ArtifactDraft, KnowledgeArtifact
from .catalog import (
    CatalogBrowseRequest,
    CatalogBrowseResponse,
    CatalogCollectionStats,
    CatalogFacetRequest,
    CatalogFacetResponse,
    CatalogHit,
    CatalogIngestReceipt,
    CatalogIngestRequest,
    CatalogRecord,
    CatalogRecordBatchRequest,
    CatalogRecordBatchResponse,
    CatalogSearchPageResponse,
    CatalogSearchRequest,
    CatalogSearchResponse,
    CollectionInfo,
    FacetValue,
    MetadataFieldList,
    MetadataFieldSummary,
    public_catalog_locator,
    public_catalog_metadata,
)
from .discovery import DiscoveryDocument, ServiceCapability, ServiceEndpoints
from .errors import ServicesConflictError, ServicesNotFoundError, ServicesProtocolError
from .gkb import (
    ArtifactQuery,
    ArtifactQueryResponse,
    ArtifactValidation,
    ContributionReceipt,
    GkbActivityItem,
    GkbActivityResponse,
    GkbProjectInfo,
    GkbSearchPageResponse,
    GkbSearchRequest,
    GkbSearchResponse,
    GkbVisualizationNode,
    GkbVisualizationResponse,
    KnowledgeHit,
    idempotency_key_for,
    public_artifact_uri,
    validate_idempotency_key,
)
from .media import (
    DEFAULT_MAX_MEDIA_BYTES,
    MediaContent,
    MediaDownload,
    MediaHistogram,
    MediaInspection,
    MediaPixel,
    ProductManifest,
    ProductManifestPage,
    _asset,
    _georeferenced_window_parameters,
    _max_bytes,
    _validate_expected_download,
)
from .status import (
    HealthResponse,
    Incident,
    IncidentPage,
    IncidentQuery,
    ProbeState,
    ServiceHistory,
    ServiceHistoryDetail,
    ServiceStatus,
    StatusHistoryQuery,
    StatusObservation,
    StatusSummary,
)
from .transport import validate_project_id


class FakeGkbClient:
    """In-memory canonical GKB with real identity and idempotency semantics."""

    def __init__(self, artifacts: Iterable[KnowledgeArtifact] = ()) -> None:
        self._artifacts: dict[str, KnowledgeArtifact] = {}
        self._idempotency: dict[str, tuple[str, str]] = {}
        self._sequence = 0
        for artifact in artifacts:
            self._store_seed(artifact)

    def validate(self, artifact: KnowledgeArtifact | str) -> ArtifactValidation:
        """Validate Markdown like ``GkbClient.validate``; invalid input is reported in the result,
        not
        raised.
        """
        try:
            parsed = (
                artifact
                if isinstance(artifact, KnowledgeArtifact)
                else KnowledgeArtifact.parse(artifact)
            )
        except (TypeError, ValueError) as exc:
            return ArtifactValidation(valid=False, errors=(str(exc),))
        return ArtifactValidation(
            valid=True,
            artifact_id=parsed.artifact_id,
            content_hash=parsed.content_hash,
            metadata=dict(parsed.metadata),
        )

    def contribute(
        self,
        draft: ArtifactDraft,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionReceipt:
        """Render and store a draft like ``GkbClient.contribute``."""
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
        """Store an artifact with the real identity and idempotency rules.

        A replay with the same key and content returns a receipt with ``duplicate=True``.

        Raises:
            TypeError: If ``artifact`` is not a ``KnowledgeArtifact``.
            ServicesConflictError: If the key or artifact ID was used for different content.
        """
        if not isinstance(artifact, KnowledgeArtifact):
            raise TypeError("artifact must be a KnowledgeArtifact")
        key = idempotency_key_for(artifact, supplied=idempotency_key)
        reservation = self._idempotency.get(key)
        identity = (artifact.artifact_id, artifact.content_hash)
        if reservation is not None:
            if reservation != identity:
                raise ServicesConflictError(
                    "Fake GKB idempotency key conflicts with an earlier artifact",
                    status_code=409,
                    operation="GKB artifact contribution",
                )
            return self._receipt(artifact, duplicate=True)
        existing = self._artifacts.get(artifact.artifact_id)
        if existing is not None and existing.content_hash != artifact.content_hash:
            raise ServicesConflictError(
                "Fake GKB artifact identity conflicts with different canonical bytes",
                status_code=409,
                operation="GKB artifact contribution",
            )
        duplicate = existing is not None
        if not duplicate:
            self._artifacts[artifact.artifact_id] = artifact
            self._sequence += 1
        self._idempotency[key] = identity
        return self._receipt(artifact, duplicate=duplicate)

    def get(self, artifact_id: str) -> KnowledgeArtifact | None:
        """Return the stored artifact, or ``None``."""
        return self._artifacts.get(artifact_id)

    def query(self, query: ArtifactQuery) -> ArtifactQueryResponse:
        """Filter stored artifacts by text, project, bounding box and time ranges like
        ``GkbClient.query``.

        Raises:
            TypeError: If ``query`` is not an ``ArtifactQuery``.
        """
        if not isinstance(query, ArtifactQuery):
            raise TypeError("query must be an ArtifactQuery")
        hits: list[KnowledgeHit] = []
        needle = (query.text or "").casefold()
        for artifact in self._artifacts.values():
            metadata = artifact.metadata
            if query.project_id and metadata.get("project_id") != query.project_id:
                continue
            if needle and needle not in artifact.markdown.casefold():
                continue
            created = _metadata_datetime(metadata.get("created_at"))
            if query.created_from and (created is None or created < query.created_from):
                continue
            if query.created_to and (created is None or created > query.created_to):
                continue
            valid_time = metadata.get("valid_time") or {}
            valid_from = _metadata_datetime(valid_time.get("from"))
            valid_to = _metadata_datetime(valid_time.get("to"))
            if query.when_from and valid_to and valid_to < query.when_from:
                continue
            if query.when_to and valid_from and valid_from > query.when_to:
                continue
            if query.bbox and not _geometry_intersects(metadata.get("geometry"), query.bbox):
                continue
            hits.append(
                KnowledgeHit(
                    artifact_id=artifact.artifact_id,
                    artifact_uri=public_artifact_uri(artifact.artifact_id),
                    markdown=artifact.markdown,
                    metadata=dict(metadata),
                    score=1.0 if needle else 0.0,
                    access_path="fake_canonical",
                )
            )

        def created_timestamp(hit: KnowledgeHit) -> float:
            created_at = _metadata_datetime(hit.metadata.get("created_at"))
            return (created_at or datetime.min.replace(tzinfo=UTC)).timestamp()

        if query.sort == "created_asc":
            hits.sort(key=lambda hit: (str(hit.metadata.get("created_at") or ""), hit.artifact_id))
        elif query.sort == "project_created_desc":
            hits.sort(
                key=lambda hit: (
                    str(hit.metadata.get("project_id") or ""),
                    -created_timestamp(hit),
                    hit.artifact_id,
                )
            )
        elif query.sort in {None, "auto"}:
            hits.sort(
                key=lambda hit: (
                    0 if hit.metadata.get("document_type") == "summary" else 1,
                    -created_timestamp(hit),
                    hit.artifact_id,
                )
            )
        else:
            hits.sort(
                key=lambda hit: (
                    -hit.score,
                    -created_timestamp(hit),
                    hit.artifact_id,
                )
            )
        return ArtifactQueryResponse(
            access_path="fake_canonical",
            hits=tuple(hits[: query.limit]),
        )

    def search(self, query: ArtifactQuery) -> list[KnowledgeHit]:
        """Return the hits of ``query``."""
        return list(self.query(query).hits)

    def list_projects(self) -> list[GkbProjectInfo]:
        """List projects with their artifact counts and latest activity."""
        grouped: dict[str, list[KnowledgeArtifact]] = {}
        for artifact in self._artifacts.values():
            project_id = str(artifact.metadata.get("project_id") or "default")
            grouped.setdefault(project_id, []).append(artifact)
        return [
            GkbProjectInfo(
                project_id=project_id,
                artifact_count=len(artifacts),
                latest_activity=max(
                    (
                        created
                        for item in artifacts
                        if (created := _metadata_datetime(item.metadata.get("created_at")))
                        is not None
                    ),
                    default=None,
                ),
            )
            for project_id, artifacts in sorted(grouped.items())
        ]

    def structured_search(self, query: GkbSearchRequest) -> GkbSearchResponse:
        """Search with a numeric offset cursor, like ``GkbClient.structured_search``."""
        page = self.structured_search_page(query)
        return GkbSearchResponse(
            access_path=page.access_path,
            hits=page.hits,
            next_cursor=page.next_cursor,
            total=page.total,
        )

    def structured_search_page(self, query: GkbSearchRequest) -> GkbSearchPageResponse:
        """Search with a numeric offset cursor, like ``GkbClient.structured_search_page``."""
        offset = int(query.cursor or 0)
        values = query.model_dump(exclude={"cursor", "limit"})
        result = self.query(ArtifactQuery(**values, limit=500))
        page = result.hits[offset : offset + query.limit]
        next_offset = offset + len(page)
        return GkbSearchPageResponse(
            access_path=result.access_path,
            hits=page,
            next_cursor=str(next_offset) if next_offset < len(result.hits) else None,
            previous_cursor=str(max(0, offset - query.limit)) if offset else None,
            complete=True,
            total=len(result.hits),
        )

    def visualization(self, project_id: str) -> GkbVisualizationResponse:
        """Return a project graph with one node per stored artifact and no edges."""
        hits = self.query(ArtifactQuery(project_id=project_id, limit=500)).hits
        return GkbVisualizationResponse(
            nodes=tuple(
                GkbVisualizationNode(
                    id=hit.artifact_id,
                    label=str(hit.metadata.get("subject") or hit.artifact_id),
                    kind=str(hit.metadata.get("document_type") or "artifact"),
                    project_id=project_id,
                    geometry=hit.metadata.get("geometry"),
                    occurred_at=hit.metadata.get("created_at"),
                )
                for hit in hits
            )
        )

    def activity(self, project_id: str) -> GkbActivityResponse:
        """List a project's artifacts, newest first."""
        items = []
        for artifact in self._artifacts.values():
            if str(artifact.metadata.get("project_id") or "default") != project_id:
                continue
            created = _metadata_datetime(artifact.metadata.get("created_at"))
            if created is None:
                continue
            items.append(
                GkbActivityItem(
                    artifact_id=artifact.artifact_id,
                    artifact_uri=public_artifact_uri(artifact.artifact_id),
                    project_id=project_id,
                    subject=str(artifact.metadata.get("subject") or "Untitled artifact"),
                    created_at=created,
                    content_hash=artifact.content_hash,
                )
            )
        items.sort(key=lambda item: item.created_at, reverse=True)
        return GkbActivityResponse(items=tuple(items))

    def close(self) -> None:
        """Do nothing; there is nothing to release."""
        return None

    def _store_seed(self, artifact: KnowledgeArtifact) -> None:
        existing = self._artifacts.get(artifact.artifact_id)
        if existing is not None and existing.content_hash != artifact.content_hash:
            raise ValueError("seed artifacts contain conflicting identities")
        self._artifacts[artifact.artifact_id] = artifact
        self._sequence += 1

    def _receipt(
        self,
        artifact: KnowledgeArtifact,
        *,
        duplicate: bool,
    ) -> ContributionReceipt:
        return ContributionReceipt(
            artifact_id=artifact.artifact_id,
            artifact_uri=f"gkb://artifact/{artifact.artifact_id}",
            content_hash=artifact.content_hash,
            event_sequence=self._sequence,
            duplicate=duplicate,
            projections={"artifact-search": {"status": "pending"}},
        )


class FakeCatalogClient:
    """In-memory authoritative catalog fake; similarity uses shared retrieval."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, CatalogRecord]] = {}
        self._collection_metadata: dict[str, dict[str, Any]] = {}
        self._idempotency: dict[str, tuple[str, CatalogIngestReceipt]] = {}

    def add_collection(self, name: str, **metadata: Any) -> None:
        """Create a collection if needed and set its metadata."""
        self._records.setdefault(name, {})
        self._collection_metadata[name] = dict(metadata)

    def add_record(
        self,
        record: CatalogRecord,
    ) -> None:
        """Add a record, creating its collection if needed.

        Raises:
            ValueError: If a different record with the same ID already exists.
        """
        self.add_collection(
            record.collection,
            **self._collection_metadata.get(record.collection, {}),
        )
        existing = self._records[record.collection].get(record.id)
        if existing is not None and existing != record:
            raise ServicesConflictError("Fake catalog record identity conflicts")
        self._records[record.collection][record.id] = record

    def list_collections(self) -> list[CollectionInfo]:
        """List collections sorted by name."""
        result: list[CollectionInfo] = []
        for name in sorted(self._records):
            result.append(
                CollectionInfo(
                    name=name,
                    record_count=len(self._records[name]),
                    metadata=dict(self._collection_metadata.get(name, {})),
                )
            )
        return result

    def search(self, request: CatalogSearchRequest) -> CatalogSearchResponse:
        """Search a collection like ``CatalogClient.search``."""
        page = self.search_page(request)
        return CatalogSearchResponse(items=page.items, next_cursor=page.next_cursor)

    def search_page(self, request: CatalogSearchRequest) -> CatalogSearchPageResponse:
        """Search a collection like ``CatalogClient.search_page``."""
        records = self._records.get(request.collection, {})
        needle = (request.text or "").strip().casefold()
        hits: list[CatalogHit] = []
        for record in records.values():
            if not _metadata_matches(record.metadata, request.filters):
                continue
            if needle and needle not in _record_text(record).casefold():
                continue
            if request.bbox and not _geometry_intersects(record.geometry, request.bbox):
                continue
            if request.when_from and (
                record.acquired_at is None or record.acquired_at < request.when_from
            ):
                continue
            if request.when_to and (
                record.acquired_at is None or record.acquired_at > request.when_to
            ):
                continue
            hits.append(
                CatalogHit(
                    id=record.id,
                    collection=record.collection,
                    score=1.0 if needle else None,
                    source_uri=record.source_uri,
                    text=record.text,
                    metadata=dict(record.metadata),
                    geometry=record.geometry,
                )
            )
        offset = int(request.cursor or 0)
        page = hits[offset : offset + request.limit]
        ordered = [
            hit.model_copy(update={"rank": rank}) for rank, hit in enumerate(page, start=offset + 1)
        ]
        next_offset = offset + len(page)
        return CatalogSearchPageResponse(
            items=tuple(ordered),
            next_cursor=str(next_offset) if next_offset < len(hits) else None,
            total=len(hits),
        )

    def scan(self, request):
        """Read one page of a full scan like ``CatalogClient.scan``, in record ID order.

        Raises:
            ServicesNotFoundError: If the collection does not exist.
        """
        from .catalog_scan import CatalogScanResponse

        if request.collection not in self._records:
            raise ServicesNotFoundError(f"Fake catalog has no collection {request.collection!r}")
        records = sorted(
            (
                record
                for record in self._records[request.collection].values()
                if _metadata_matches(record.metadata, request.filters)
                and (request.cursor is None or record.id > request.cursor)
            ),
            key=lambda record: record.id,
        )
        page = records[: request.limit]
        return CatalogScanResponse(
            items=page,
            next_cursor=page[-1].id if len(records) > request.limit else None,
        )

    def browse(self, request: CatalogBrowseRequest) -> CatalogBrowseResponse:
        """List a collection's records like ``CatalogClient.browse``."""
        records = [
            record
            for record in self._records.get(request.collection, {}).values()
            if _metadata_matches(record.metadata, request.filters)
            and (not request.text or request.text.casefold() in _record_text(record).casefold())
        ]

        def sort_value(record: CatalogRecord) -> Any:
            if request.sort_by == "source_id":
                return record.id
            if request.sort_by in {"acquired_start", "updated_at"}:
                return str(record.acquired_at or "")
            return _nested_value(record.metadata, request.sort_by)

        populated = [record for record in records if sort_value(record) is not None]
        missing = [record for record in records if sort_value(record) is None]
        populated.sort(
            key=lambda record: (sort_value(record), record.id),
            reverse=request.sort_order == "desc",
        )
        missing.sort(key=lambda record: record.id)
        records = populated + missing
        offset = int(request.cursor or 0)
        page = records[offset : offset + request.limit]
        next_offset = offset + len(page)
        return CatalogBrowseResponse(
            items=tuple(page),
            next_cursor=str(next_offset) if next_offset < len(records) else None,
            total=len(records),
        )

    def get_record(self, collection: str, record_id: str) -> CatalogRecord | None:
        """Return the record, or ``None``."""
        return self._records.get(collection, {}).get(record_id)

    def collection_stats(self, collection: str) -> CatalogCollectionStats:
        """Count a collection's records and find its acquisition time range."""
        records = list(self._records.get(collection, {}).values())
        acquired = [record.acquired_at for record in records if record.acquired_at is not None]
        return CatalogCollectionStats(
            collection=collection,
            record_count=len(records),
            acquired_min=min(acquired) if acquired else None,
            acquired_max=max(acquired) if acquired else None,
        )

    def metadata_fields(self, collection: str) -> MetadataFieldList:
        """Summarize the metadata fields of a collection's records."""
        states: dict[str, dict[str, Any]] = {}
        for record in self._records.get(collection, {}).values():
            for name, value in record.metadata.items():
                state = states.setdefault(name, {"types": set(), "values": [], "count": 0})
                state["types"].add(type(value).__name__)
                state["count"] += 1
                if (
                    isinstance(value, (str, int, float, bool))
                    and len(state["values"]) < 10
                    and value not in state["values"]
                ):
                    state["values"].append(value)
        total = len(self._records.get(collection, {}))
        return MetadataFieldList(
            items=tuple(
                MetadataFieldSummary(
                    name=name,
                    value_types=tuple(sorted(state["types"])),
                    populated=state["count"],
                    sample_values=tuple(state["values"]),
                )
                for name, state in sorted(states.items())
            ),
            sampled_records=total,
            total_records=total,
        )

    def get_records(
        self,
        request: CatalogRecordBatchRequest,
    ) -> CatalogRecordBatchResponse:
        """Return the records found and the IDs that were missing."""
        records = self._records.get(request.collection, {})
        items = tuple(records[record_id] for record_id in request.ids if record_id in records)
        missing = tuple(record_id for record_id in request.ids if record_id not in records)
        return CatalogRecordBatchResponse(items=items, missing_ids=missing)

    def facets(self, request: CatalogFacetRequest) -> CatalogFacetResponse:
        """Count metadata values like ``CatalogClient.facets``."""
        records = [
            record
            for record in self._records.get(request.collection, {}).values()
            if _metadata_matches(record.metadata, request.filters)
        ]
        facets: dict[str, tuple[FacetValue, ...]] = {}
        coverage: dict[str, float] = {}
        for field in request.fields:
            counts: dict[str | int | float | bool, int] = {}
            present = 0
            for record in records:
                value = _nested_value(record.metadata, field)
                if value is None:
                    continue
                present += 1
                values = value if isinstance(value, list) else [value]
                for item in values:
                    if isinstance(item, (str, int, float, bool)):
                        counts[item] = counts.get(item, 0) + 1
            facets[field] = tuple(
                FacetValue(value=value, count=count)
                for value, count in sorted(
                    counts.items(),
                    key=lambda item: (-item[1], str(item[0])),
                )[: request.limit]
            )
            coverage[field] = present / len(records) if records else 0.0
        return CatalogFacetResponse(
            matched=len(records),
            facets=facets,
            coverage=coverage,
        )

    def ingest(
        self,
        request: CatalogIngestRequest,
        *,
        idempotency_key: str | None = None,
    ) -> CatalogIngestReceipt:
        """Store records with the real idempotency rules.

        Args:
            request: Collection and records.
            idempotency_key: Replay key; defaults to a hash of the request.

        Returns:
            The receipt; a replay returns ``duplicate=True``.

        Raises:
            ValueError: If the key is malformed.
            ServicesConflictError: If the key was used for a different request.
        """
        payload = json_payload(request)
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        key = validate_idempotency_key(idempotency_key or f"catalog-ingest:{fingerprint}")
        reserved = self._idempotency.get(key)
        if reserved is not None:
            reserved_fingerprint, receipt = reserved
            if reserved_fingerprint != fingerprint:
                raise ServicesConflictError(
                    "Fake catalog idempotency key conflicts with an earlier request",
                    status_code=409,
                )
            return receipt.model_copy(update={"duplicate": True})
        self.add_collection(request.collection)
        persisted = 0
        for draft in request.records:
            record = CatalogRecord(
                id=draft.id,
                collection=request.collection,
                source_uri=public_catalog_locator(
                    request.collection,
                    draft.id,
                    draft.source_uri,
                ),
                text=draft.text,
                metadata=public_catalog_metadata(dict(draft.metadata)),
                geometry=draft.geometry,
                acquired_at=draft.acquired_at,
            )
            existing = self._records[request.collection].get(draft.id)
            if existing is not None and existing != record:
                raise ServicesConflictError(
                    "Fake catalog record identity conflicts with different content",
                    status_code=409,
                )
            if existing is None:
                persisted += 1
            self._records[request.collection][draft.id] = record
        receipt = CatalogIngestReceipt(
            accepted=len(request.records),
            persisted=persisted,
            record_ids=tuple(record.id for record in request.records),
        )
        self._idempotency[key] = (fingerprint, receipt)
        return receipt

    def close(self) -> None:
        """Do nothing; there is nothing to release."""
        return None


class FakeStatusClient:
    """Configurable read-only fake for health dashboards and consumer checks."""

    def __init__(
        self,
        *,
        status: ProbeState = ProbeState.READY,
        service_id: str = "geonemo-services",
        services: Iterable[ServiceStatus] = (),
        observations: Iterable[StatusObservation] = (),
        incidents: Iterable[Incident] = (),
        now: datetime | None = None,
    ) -> None:
        observed_at = now or datetime.now(UTC)
        self._live = HealthResponse(
            status=status,
            service_id=service_id,
            observed_at=observed_at,
            live=True,
        )
        self._ready = HealthResponse(
            status=status,
            service_id=service_id,
            observed_at=observed_at,
            ready=status is ProbeState.READY,
        )
        self._summary = StatusSummary(
            status=status,
            generated_at=observed_at,
            services=tuple(services),
            last_cycle_at=observed_at,
        )
        self._observations = tuple(observations)
        self._incidents = tuple(incidents)

    def liveness(self) -> HealthResponse:
        """Return the configured liveness response."""
        return self._live

    def readiness(self) -> HealthResponse:
        """Return the configured readiness response; ``ready`` is true only when the fake's status
        is
        ``ready``.
        """
        return self._ready

    def summary(self, *, window: str = "24h") -> StatusSummary:
        """Return the configured summary with ``window`` set to the requested one."""
        return self._summary.model_copy(update={"window": window})

    def history(
        self,
        service_id: str,
        query: StatusHistoryQuery | None = None,
    ) -> ServiceHistory:
        """Return the configured observations of a service, filtered and paged like
        ``StatusClient.history``.
        """
        detail = self.history_detail(service_id, query)
        return ServiceHistory(
            service_id=detail.service_id,
            items=detail.items,
            limit=detail.limit,
            offset=detail.offset,
            total=detail.total,
        )

    def history_detail(
        self,
        service_id: str,
        query: StatusHistoryQuery | None = None,
    ) -> ServiceHistoryDetail:
        """Return observations of a service with coverage and timeline, like
        ``StatusClient.history_detail``.
        """
        selected = query or StatusHistoryQuery()
        items = [
            item
            for item in self._observations
            if item.service_id == service_id
            and _in_time_range(item.observed_at, selected.from_time, selected.to_time)
        ]
        items.sort(key=lambda item: item.observed_at, reverse=True)
        window_end = selected.to_time or max(
            (item.observed_at for item in self._observations),
            default=self._summary.generated_at,
        )
        window_start = selected.from_time or window_end - timedelta(hours=24)
        matching = [
            item
            for item in self._observations
            if item.service_id == service_id
            and _in_time_range(item.observed_at, window_start, window_end)
        ]
        proportions = {state.value: 0.0 for state in ProbeState}
        if matching:
            portion = 1 / len(matching)
            for item in matching:
                proportions[item.state.value] += portion
        else:
            proportions[ProbeState.UNKNOWN.value] = 1.0
        ready = proportions[ProbeState.READY.value]
        observed = (
            1 - proportions[ProbeState.UNKNOWN.value] - proportions[ProbeState.DISABLED.value]
        )
        return ServiceHistoryDetail(
            service_id=service_id,
            items=tuple(items[selected.offset : selected.offset + selected.limit]),
            window_start=window_start,
            window_end=window_end,
            coverage=observed,
            availability=ready / observed if observed else None,
            proportions=proportions,
            timeline=(),
            limit=selected.limit,
            offset=selected.offset,
            total=len(items),
        )

    def incidents(self, query: IncidentQuery | None = None) -> IncidentPage:
        """Return the configured incidents, filtered and paged like ``StatusClient.incidents``."""
        selected = query or IncidentQuery()
        items = [
            item
            for item in self._incidents
            if (selected.service_id is None or item.service_id == selected.service_id)
            and (selected.status is None or item.status == selected.status)
            and _in_time_range(item.opened_at, selected.from_time, selected.to_time)
        ]
        items.sort(key=lambda item: item.opened_at, reverse=True)
        return IncidentPage(
            items=tuple(items[selected.offset : selected.offset + selected.limit]),
            limit=selected.limit,
            offset=selected.offset,
            total=len(items),
        )

    def close(self) -> None:
        """Do nothing; there is nothing to release."""
        return None


class FakeMediaClient:
    """In-memory catalog-media fake with the production client's bounded shape."""

    def __init__(self) -> None:
        self._inspections: dict[tuple[str, str, str | None], MediaInspection] = {}
        self._previews: dict[tuple[str, str, str | None], MediaContent] = {}
        self._downloads: dict[tuple[str, str, str | None], MediaContent] = {}
        self._georeferenced_windows: dict[
            tuple[str, str, str | None, int, int, int, int, int, int, str | None],
            MediaContent,
        ] = {}
        self._tiles: dict[tuple[str, str, str | None, int, int, int], MediaContent] = {}
        self._pixels: dict[tuple[str, str, str | None, int, int], MediaPixel] = {}
        self._histograms: dict[tuple[str, str, str | None], MediaHistogram] = {}
        self._product_manifests: dict[tuple[str, str], ProductManifest] = {}
        self._product_files: dict[tuple[str, str, str], bytes] = {}

    def add_product_manifest(
        self,
        manifest: ProductManifest,
        *,
        files: dict[str, bytes],
    ) -> None:
        """Register a complete product inventory and its immutable file bytes."""

        if set(files) != {item.id for item in manifest.files}:
            raise ValueError("fake product bytes must match every manifest file ID")
        for item in manifest.files:
            body = files[item.id]
            if len(body) != item.byte_size or hashlib.sha256(body).hexdigest() != item.sha256:
                raise ValueError("fake product bytes do not match manifest size or SHA-256")
        key = (manifest.collection, manifest.record_id)
        self._product_manifests[key] = manifest
        for asset_id, body in files.items():
            self._product_files[(*key, asset_id)] = body

    def product_manifest_page(
        self,
        collection: str,
        record_id: str,
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> ProductManifestPage:
        """Return one page of a registered product manifest.

        Raises:
            ValueError: If ``limit`` is not 1 to 500 or ``cursor`` is invalid.
            ServicesNotFoundError: If no manifest was registered for the record.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        manifest = self._get(self._product_manifests, (collection, record_id), "product manifest")
        try:
            offset = 0 if cursor is None else int(cursor)
        except (TypeError, ValueError) as exc:
            raise ValueError("cursor is invalid") from exc
        if not 0 <= offset < len(manifest.files):
            raise ValueError("cursor is invalid")
        selected = manifest.files[offset : offset + limit]
        next_offset = offset + len(selected)
        return ProductManifestPage(
            **manifest.model_dump(exclude={"files"}),
            files=selected,
            next_cursor=str(next_offset) if next_offset < len(manifest.files) else None,
        )

    def product_manifest(
        self,
        collection: str,
        record_id: str,
        *,
        page_size: int = 500,
    ) -> ProductManifest:
        """Return a registered product manifest.

        Raises:
            ValueError: If ``page_size`` is not 1 to 500.
            ServicesNotFoundError: If no manifest was registered for the record.
        """
        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or not 1 <= page_size <= 500
        ):
            raise ValueError("page_size must be between 1 and 500")
        return self._get(self._product_manifests, (collection, record_id), "product manifest")

    def add_record(
        self,
        inspection: MediaInspection,
        *,
        preview: MediaContent | None = None,
        download: MediaContent | None = None,
        histogram: MediaHistogram | None = None,
        asset: str | None = None,
    ) -> None:
        """Register a record's inspection and, optionally, its preview, download and histogram for
        one
        asset.
        """
        selected_asset = _asset(asset)
        key = (inspection.collection, inspection.record_id, selected_asset)
        if selected_asset is not None:
            inspection = inspection.model_copy(update={"selected_asset_id": selected_asset})
        self._inspections[key] = inspection
        if preview is not None:
            self._previews[key] = self._with_asset(preview, selected_asset)
        if download is not None:
            self._downloads[key] = self._with_asset(download, selected_asset)
        if histogram is not None:
            self._histograms[key] = histogram

    def add_tile(
        self,
        collection: str,
        record_id: str,
        *,
        z: int,
        x: int,
        y: int,
        content: MediaContent,
        asset: str | None = None,
    ) -> None:
        """Register the tile ``(z, x, y)`` of a record."""
        selected_asset = _asset(asset)
        self._tiles[(collection, record_id, selected_asset, z, x, y)] = self._with_asset(
            content, selected_asset
        )

    def add_pixel(
        self,
        collection: str,
        record_id: str,
        pixel: MediaPixel,
        *,
        asset: str | None = None,
    ) -> None:
        """Register the pixel value at ``(pixel.x, pixel.y)`` of a record."""
        self._pixels[(collection, record_id, _asset(asset), pixel.x, pixel.y)] = pixel

    def add_georeferenced_window(
        self,
        collection: str,
        record_id: str,
        *,
        x: int,
        y: int,
        width: int,
        height: int,
        output_width: int | None = None,
        output_height: int | None = None,
        bands: tuple[int, ...] | None = None,
        content: MediaContent,
        asset: str | None = None,
    ) -> None:
        """Register the content returned for one georeferenced window request.

        Raises:
            ValueError: If ``content`` does not declare a georeferencing method.
        """
        selected_asset = _asset(asset)
        if content.georeferencing_method not in {
            "affine_crs",
            "embedded_gcps",
            "safe_annotation_gcps",
        }:
            raise ValueError(
                "georeferenced window content must declare a supported georeferencing method"
            )
        rendered_width, rendered_height, selected_bands = _georeferenced_window_parameters(
            x=x,
            y=y,
            width=width,
            height=height,
            output_width=output_width,
            output_height=output_height,
            bands=bands,
        )
        self._georeferenced_windows[
            (
                collection,
                record_id,
                selected_asset,
                x,
                y,
                width,
                height,
                rendered_width,
                rendered_height,
                selected_bands,
            )
        ] = self._with_asset(content, selected_asset)

    def inspect(
        self, collection: str, record_id: str, *, asset: str | None = None
    ) -> MediaInspection:
        """Return the registered inspection.

        Raises:
            ServicesNotFoundError: If nothing was registered for the request.
        """
        return self._get(
            self._inspections,
            (collection, record_id, _asset(asset)),
            "media inspection",
        )

    def preview(
        self,
        collection: str,
        record_id: str,
        *,
        max_width: int = 1024,
        max_height: int = 1024,
        bands: tuple[int, ...] | None = None,
        stretch: str = "percentile",
        max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
        asset: str | None = None,
    ) -> MediaContent:
        """Return the registered preview; size and band arguments are ignored.

        Raises:
            ServicesNotFoundError: If nothing was registered for the request, or
                ServicesProtocolError if it is larger than ``max_bytes``.
        """
        del max_width, max_height, bands, stretch
        content = self._get(self._previews, (collection, record_id, _asset(asset)), "media preview")
        return self._bounded(content, max_bytes=max_bytes, operation="media preview")

    def tile(
        self,
        collection: str,
        record_id: str,
        *,
        z: int,
        x: int,
        y: int,
        bands: tuple[int, ...] | None = None,
        stretch: str = "percentile",
        max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
        asset: str | None = None,
    ) -> MediaContent:
        """Return the registered tile; band and stretch arguments are ignored.

        Raises:
            ServicesNotFoundError: If nothing was registered for the request.
        """
        del bands, stretch
        content = self._get(
            self._tiles,
            (collection, record_id, _asset(asset), z, x, y),
            "media tile",
        )
        return self._bounded(content, max_bytes=max_bytes, operation="media tile")

    def pixel(
        self,
        collection: str,
        record_id: str,
        *,
        x: int,
        y: int,
        asset: str | None = None,
    ) -> MediaPixel:
        """Return the registered pixel.

        Raises:
            ServicesNotFoundError: If nothing was registered for the request.
        """
        return self._get(
            self._pixels,
            (collection, record_id, _asset(asset), x, y),
            "media pixel",
        )

    def histogram(
        self,
        collection: str,
        record_id: str,
        *,
        bins: int = 64,
        bands: tuple[int, ...] | None = None,
        asset: str | None = None,
    ) -> MediaHistogram:
        """Return the registered histogram; ``bands`` is ignored.

        Raises:
            ServicesNotFoundError: If nothing was registered for the request.
        """
        del bands
        result = self._get(
            self._histograms,
            (collection, record_id, _asset(asset)),
            "media histogram",
        )
        if result.bins != bins:
            raise ServicesNotFoundError(
                "Fake media histogram does not contain the requested bin count",
                status_code=404,
                operation="media histogram",
            )
        return result

    def download(
        self,
        collection: str,
        record_id: str,
        *,
        byte_range: tuple[int, int | None] | None = None,
        max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
        asset: str | None = None,
    ) -> MediaContent:
        """Return the registered download, or the requested byte range of it.

        Raises:
            ServicesNotFoundError: If nothing was registered for the request.
            ServicesProtocolError: If the result is larger than ``max_bytes``.
        """
        content = self._get(
            self._downloads, (collection, record_id, _asset(asset)), "media download"
        )
        if byte_range is not None:
            start, end = byte_range
            stop = content.byte_size if end is None else end + 1
            body = content.content[start:stop]
            content = MediaContent(
                content=body,
                media_type=content.media_type,
                sha256=hashlib.sha256(body).hexdigest(),
                byte_size=len(body),
                content_range=f"bytes {start}-{start + len(body) - 1}/{content.byte_size}",
                filename=content.filename,
                media_role=content.media_role,
                asset_id=content.asset_id,
            )
        return self._bounded(content, max_bytes=max_bytes, operation="media download")

    def download_to(
        self,
        collection: str,
        record_id: str,
        destination: str | os.PathLike[str],
        *,
        asset: str,
        expected_byte_size: int,
        expected_sha256: str,
        expected_inventory_sha256: str | None = None,
        expected_safe_relative_path: str | None = None,
        resume: bool = True,
        chunk_size: int = 1024 * 1024,
        range_size: int = 64 * 1024 * 1024,
    ) -> MediaDownload:
        """Write a registered product file to ``destination``, like ``MediaClient.download_to``.

        Raises:
            ServicesNotFoundError: If the product or file was not registered.
            ServicesProtocolError: If the expected size, SHA-256, inventory hash or
                path does not match the registered manifest.
        """
        selected_asset = _asset(asset)
        assert selected_asset is not None
        _validate_expected_download(
            expected_byte_size=expected_byte_size,
            expected_sha256=expected_sha256,
            expected_inventory_sha256=expected_inventory_sha256,
            expected_safe_relative_path=expected_safe_relative_path,
            chunk_size=chunk_size,
            range_size=range_size,
        )
        manifest = self.product_manifest(collection, record_id)
        product_file = next((item for item in manifest.files if item.id == selected_asset), None)
        if product_file is None:
            raise ServicesNotFoundError(
                "Fake media download is unavailable", status_code=404, operation="media download"
            )
        if (
            expected_byte_size != product_file.byte_size
            or expected_sha256 != product_file.sha256
            or expected_inventory_sha256 not in {None, manifest.inventory_sha256}
            or expected_safe_relative_path not in {None, product_file.safe_relative_path}
        ):
            raise ServicesProtocolError(
                "Fake media download expectations do not match the product manifest",
                operation="media download",
            )
        body = self._product_files[(collection, record_id, selected_asset)]
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.part")
        resumed_from = partial.stat().st_size if resume and partial.is_file() else 0
        if resumed_from > len(body) or (
            resumed_from and body[:resumed_from] != partial.read_bytes()
        ):
            partial.unlink(missing_ok=True)
            resumed_from = 0
        partial.write_bytes(body)
        os.replace(partial, target)
        return MediaDownload(
            path=target,
            asset_id=selected_asset,
            byte_size=len(body),
            sha256=expected_sha256,
            inventory_sha256=expected_inventory_sha256,
            safe_relative_path=expected_safe_relative_path,
            resumed_from=resumed_from,
        )

    def georeferenced_window(
        self,
        collection: str,
        record_id: str,
        *,
        x: int,
        y: int,
        width: int,
        height: int,
        output_width: int | None = None,
        output_height: int | None = None,
        bands: tuple[int, ...] | None = None,
        max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
        asset: str | None = None,
    ) -> MediaContent:
        """Return the content registered for this window with ``add_georeferenced_window``.

        Raises:
            ServicesNotFoundError: If nothing was registered for the request.
        """
        rendered_width, rendered_height, selected_bands = _georeferenced_window_parameters(
            x=x,
            y=y,
            width=width,
            height=height,
            output_width=output_width,
            output_height=output_height,
            bands=bands,
        )
        content = self._get(
            self._georeferenced_windows,
            (
                collection,
                record_id,
                _asset(asset),
                x,
                y,
                width,
                height,
                rendered_width,
                rendered_height,
                selected_bands,
            ),
            "media georeferenced window",
        )
        return self._bounded(
            content,
            max_bytes=_max_bytes(max_bytes),
            operation="media georeferenced window",
        )

    def close(self) -> None:
        """Do nothing; there is nothing to release."""
        return None

    @staticmethod
    def _get(values: dict, key: tuple, operation: str):
        try:
            return values[key]
        except KeyError:
            raise ServicesNotFoundError(
                f"Fake {operation} is unavailable",
                status_code=404,
                operation=operation,
            ) from None

    @staticmethod
    def _bounded(content: MediaContent, *, max_bytes: int, operation: str) -> MediaContent:
        if content.byte_size > max_bytes:
            raise ServicesProtocolError(
                f"Fake {operation} exceeded the caller byte limit",
                operation=operation,
            )
        return content

    @staticmethod
    def _with_asset(content: MediaContent, asset: str | None) -> MediaContent:
        if asset is None or content.asset_id == asset:
            return content
        if content.asset_id is not None:
            raise ValueError("media content asset_id does not match registered asset")
        return content.model_copy(update={"asset_id": asset})


class FakeGeoNeMoClient:
    """Aggregate offline fake mirroring the production client shape."""

    def __init__(
        self,
        *,
        project_id: str = "default",
        gkb: FakeGkbClient | None = None,
        catalog: FakeCatalogClient | None = None,
        media: FakeMediaClient | None = None,
        status: FakeStatusClient | None = None,
        discovery: DiscoveryDocument | None = None,
    ) -> None:
        self.project_id = validate_project_id(project_id)
        self.gkb = gkb or FakeGkbClient()
        self.catalog = catalog or FakeCatalogClient()
        self.media = media or FakeMediaClient()
        self.status = status or FakeStatusClient()
        self._discovery = discovery or DiscoveryDocument(
            server_version="0.1.0",
            trusted_network=True,
            endpoints=ServiceEndpoints(),
            capabilities=tuple(
                ServiceCapability(
                    name=name,
                    routes=(
                        (
                            "/v1/media/records/{collection}/{record_id}/inspect",
                            "/v1/media/records/{collection}/{record_id}/preview",
                            "/v1/media/records/{collection}/{record_id}/tiles/{z}/{x}/{y}",
                            "/v1/media/records/{collection}/{record_id}/pixel",
                            "/v1/media/records/{collection}/{record_id}/histogram",
                            "/v1/media/records/{collection}/{record_id}/download",
                            "/v1/media/records/{collection}/{record_id}/georeferenced-window",
                        )
                        if name == "media"
                        else ()
                    ),
                )
                for name in ("gkb", "catalog", "vector", "media", "telemetry", "status")
            ),
        )

    def discover(self) -> DiscoveryDocument:
        """Return the configured discovery document."""
        return self._discovery

    def close(self) -> None:
        """Close every fake area client."""
        self.gkb.close()
        self.catalog.close()
        self.media.close()
        self.status.close()

    def __enter__(self) -> FakeGeoNeMoClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


FakeServicesClient = FakeGeoNeMoClient
# The old class name, kept for one release (decision P3). Under the old module path,
# `geonemo_services_client.fakes`, the compatibility package gives the full class (P36).
FakeGeoNemoServicesClient = FakeGeoNeMoClient


def _metadata_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else None


def _geometry_intersects(
    geometry: Any,
    bbox: tuple[float, float, float, float],
) -> bool:
    if geometry is None:
        return False
    coordinates = geometry.get("coordinates") if isinstance(geometry, dict) else None
    points: list[tuple[float, float]] = []

    def collect(value: Any) -> None:
        if (
            isinstance(value, list)
            and len(value) >= 2
            and isinstance(value[0], (int, float))
            and isinstance(value[1], (int, float))
        ):
            points.append((float(value[0]), float(value[1])))
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(coordinates)
    if not points:
        return False
    west, south, east, north = bbox
    geometry_west = min(point[0] for point in points)
    geometry_east = max(point[0] for point in points)
    geometry_south = min(point[1] for point in points)
    geometry_north = max(point[1] for point in points)
    return not (
        geometry_east < west
        or geometry_west > east
        or geometry_north < south
        or geometry_south > north
    )


def _nested_value(metadata: dict[str, Any], field: str) -> Any:
    value: Any = metadata
    for part in field.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _metadata_matches(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
    for key, condition in filters.items():
        value = _nested_value(metadata, key)
        if not isinstance(condition, dict):
            if value != condition:
                return False
            continue
        if "exists" in condition and (value is not None) != condition["exists"]:
            return False
        if (
            "contains" in condition
            and str(condition["contains"]).casefold() not in str(value).casefold()
        ):
            return False
        if "one_of" in condition and value not in condition["one_of"]:
            return False
        for operator, expected in condition.items():
            if operator in {"exists", "contains", "one_of"}:
                continue
            if value is None:
                return False
            if operator == "gte" and value < expected:
                return False
            if operator == "lte" and value > expected:
                return False
            if operator == "gt" and value <= expected:
                return False
            if operator == "lt" and value >= expected:
                return False
    return True


def _record_text(record: CatalogRecord) -> str:
    return " ".join(
        (
            record.id,
            record.source_uri or "",
            record.text or "",
            json.dumps(record.metadata, sort_keys=True, default=str),
        )
    )


def _in_time_range(
    value: datetime,
    from_time: datetime | None,
    to_time: datetime | None,
) -> bool:
    return (from_time is None or value >= from_time) and (to_time is None or value <= to_time)


__all__ = [
    "FakeCatalogClient",
    "FakeGeoNeMoClient",
    "FakeGkbClient",
    "FakeMediaClient",
    "FakeServicesClient",
    "FakeStatusClient",
]
