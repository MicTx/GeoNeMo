# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative catalog discovery and ingest; similarity uses shared retrieval."""

from __future__ import annotations

import hashlib
import json
from base64 import urlsafe_b64decode, urlsafe_b64encode
from typing import Annotated, Any

from fastapi import APIRouter, Header, HTTPException, Path, Query, Request
from starlette.responses import JSONResponse, StreamingResponse

from geonemo.client.catalog import (
    CatalogBrowseRequest,
    CatalogBrowseResponse,
    CatalogCollectionStats,
    CatalogDirectoryIngestRequest,
    CatalogFacetRequest,
    CatalogFacetResponse,
    CatalogHit,
    CatalogIngestReceipt,
    CatalogIngestRequest,
    CatalogRecord,
    CatalogRecordBatchRequest,
    CatalogRecordBatchResponse,
    CatalogRecordDraft,
    CatalogSearchPageResponse,
    CatalogSearchRequest,
    CatalogSearchResponse,
    CollectionInfo,
    CollectionList,
    FacetValue,
    MetadataFieldList,
    MetadataFieldSummary,
    public_catalog_locator,
    public_catalog_metadata,
)
from geonemo.client.catalog_scan import CatalogScanRequest, CatalogScanResponse
from geonemo.core.access.context import current_principal
from geonemo.core.api.deps import RuntimeDep
from geonemo.core.api.streaming import sse_response
from geonemo.core.idempotency import IdempotencyConflictError
from geonemo.core.record_ids import record_path_candidates

from ..collection_metadata import (
    INTERNAL_COLLECTION_FIELDS,
    MEDIA_ASSETS_FIELD,
    SEARCH_TEXT_FIELD,
    flatten_scalar_metadata,
    normalized_collection_metadata,
    validate_public_collection,
)
from ..directory_ingest import (
    UnsafeIngestDirectoryError,
    catalog_draft,
    discover_media,
    resolve_ingest_directory,
)
from ..spatial_catalog.base import SpatialQuery, SpatialRecord

catalog_router = APIRouter(prefix="/v1/catalog", tags=["catalog"])
_COLLECTION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_METADATA_SCAN_LIMIT = 100_000


def _decode_cursor(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        decoded = urlsafe_b64decode(value + "=" * (-len(value) % 4)).decode("ascii")
        offset = int(decoded)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="invalid catalog cursor") from exc
    if offset < 0:
        raise HTTPException(status_code=422, detail="invalid catalog cursor")
    return offset


def _encode_cursor(value: Any) -> str | None:
    if value is None:
        return None
    return urlsafe_b64encode(str(value).encode("ascii")).decode("ascii").rstrip("=")


def _public_collection(collection):
    try:
        validate_public_collection(collection)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _catalog_component(runtime: Any, collection: str) -> Any:
    _public_collection(collection)
    try:
        return runtime.catalog_for_collection(collection)
    except Exception as exc:  # noqa: BLE001 - capability boundary
        runtime.error_reporter.capture(exc, component="catalog-api", operation="resolve-catalog")
        raise HTTPException(status_code=503, detail="catalog is unavailable") from exc


def _report(runtime: Any, exc: BaseException, operation: str) -> None:
    runtime.error_reporter.capture(exc, component="catalog-api", operation=operation)


def _bbox_polygon(
    bbox: tuple[float, float, float, float] | None,
) -> dict[str, Any] | None:
    if bbox is None:
        return None
    west, south, east, north = bbox
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south],
            ]
        ],
    }


def _public_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    return public_catalog_metadata(
        {
            key: value
            for key, value in payload.items()
            if key not in INTERNAL_COLLECTION_FIELDS
            and key
            not in {
                "source_id",
                "collection",
                "source_uri",
                "source_locator",
                "text",
                "geometry",
                "geo_footprint",
                "acquired_at",
            }
        }
    )


def _record(hit: Any, collection: str) -> CatalogRecord:
    payload = dict(hit.payload)
    acquired = payload.get("acquired_at") or payload.get("acquired_start")
    return CatalogRecord(
        id=str(hit.id),
        collection=collection,
        source_uri=public_catalog_locator(
            collection,
            str(hit.id),
            payload.get("source_uri")
            or payload.get("source_locator")
            or payload.get("path")
            or payload.get("raster"),
        ),
        text=payload.get("text"),
        metadata=_public_metadata(payload),
        geometry=payload.get("geometry") or payload.get("geo_footprint"),
        acquired_at=acquired,
    )


def _catalog_hit(
    hit: Any,
    collection: str,
    *,
    rank: int,
    score: float | None = None,
) -> CatalogHit:
    record = _record(hit, collection)
    return CatalogHit(
        id=record.id,
        collection=collection,
        score=score,
        rank=rank,
        source_uri=record.source_uri,
        text=record.text,
        metadata=record.metadata,
        geometry=record.geometry,
    )


_LAYER_COLLECTION_PAGES = 64
_COLLECTION_PAGE = 64


@catalog_router.get(
    "/collections",
    operation_id="listCatalogCollections",
    response_model=CollectionList,
    response_model_exclude_none=True,
    summary="List catalog collections",
)
def list_collections(
    runtime: RuntimeDep,
    after: Annotated[
        str | None,
        Query(
            max_length=256,
            description="List the collections whose names sort after this one: "
            "the previous page's next_after.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        Query(ge=1, le=_COLLECTION_PAGE, description="Page size; 64 when omitted."),
    ] = None,
) -> CollectionList:
    """Lists the collections the caller can browse, by name, 64 at a time, with record counts for
    those that hold catalog records. Collections that only hold layers are included.

    A request that passes `after` or `limit` gets `next_after` when more collections follow; pass
    it as `after` for the next page. A request with neither gets the first 64 and no `next_after`.
    """
    paged = after is not None or limit is not None
    after, limit = after or "", limit or _COLLECTION_PAGE
    names = {
        name
        for name in runtime.catalog_collections() | {runtime.settings.catalog_collection}
        if name > after
    }
    # The catalog returns names in byte order, one more than the page. When it holds more
    # than it returned, its last name bounds the page: every catalog name up to there is
    # known, so the page stops there.
    bound = None
    counts = {}
    try:
        if runtime.spatial_catalog is not None:
            counts = runtime.spatial_catalog.collection_counts(limit=limit + 1, after=after)
            if len(counts) > limit:
                bound = max(counts)
            names.update(counts)
    except Exception as exc:
        _report(runtime, exc, "list-authoritative-collections")
    # Layer-only collections have no catalog records. They are listed without
    # resolving a catalog handle, which would add them to the runtime's
    # bounded catalog cache and crowd out real imagery collections.
    layer_only = set()
    layers = getattr(runtime, "layer_service", None)
    storage = getattr(layers, "storage", None)
    principal = current_principal.get()
    if storage is not None and principal is not None:
        try:
            # A workload's grant filters each registry page, so an authorized
            # collection may follow many unauthorized rows. Follow continuations
            # until the registry is exhausted or the bounded page budget is spent.
            # Every page request scans the registry from its start and compares names
            # here: the registry's own order may differ from the byte order this
            # listing pages in, and its continuation is a raw registry key, which may
            # name a collection outside the caller's grant, so neither is used to page.
            cursor = ""
            for _ in range(_LAYER_COLLECTION_PAGES):
                page, cursor = storage.collections(principal, after=cursor, limit=100)
                layer_only.update(
                    item.id for item in page if item.id > after and item.id not in names
                )
                if cursor is None:
                    break
        except Exception as exc:
            _report(runtime, exc, "list-layer-collections")
    listed = sorted(name for name in names | layer_only if bound is None or name <= bound)
    more = len(listed) > limit
    items = []
    for name in listed[:limit]:
        if name in layer_only:
            items.append(CollectionInfo(name=name, record_count=0, status="ready"))
            continue
        try:
            count = counts[name] if name in counts else _catalog_component(runtime, name).count()
            items.append(CollectionInfo(name=name, record_count=count, status="ready"))
        except Exception:
            items.append(CollectionInfo(name=name, record_count=0, status="degraded"))
    # The continuation is always a name this response lists, or the catalog's bound.
    next_after = None
    if paged and more:
        next_after = items[-1].name
    elif paged and bound is not None:
        next_after = bound
    return CollectionList(items=tuple(items), next_after=next_after)


@catalog_router.post(
    "/search-page",
    operation_id="searchCatalogPage",
    response_model=CatalogSearchPageResponse,
    summary="Search catalog records with total",
)
@catalog_router.post(
    "/search",
    operation_id="searchCatalog",
    response_model=CatalogSearchResponse,
    summary="Search catalog records",
)
def search_catalog(
    request: CatalogSearchRequest,
    runtime: RuntimeDep,
    http_request: Request = None,
) -> CatalogSearchPageResponse:
    """Searches one collection by text, bounding box, acquisition time range and exact filters, best
    match first. Results come in pages of `limit`; pass `next_cursor` back as `cursor` for the next
    page. The `/search-page` form also returns `total`. Returns 422 for an invalid query and 503
    when the catalog is unavailable.
    """
    catalog = _catalog_component(runtime, request.collection)
    offset = _decode_cursor(request.cursor) or 0
    filename = request.exact_filename
    query = SpatialQuery(
        text=request.text if filename is None else None,
        aoi=_bbox_polygon(request.bbox),
        acquired_start=request.when_from,
        acquired_end=request.when_to,
        facets={key: str(value) for key, value in request.filters.items() if key != "filename"},
        filename=filename,
        limit=500,
    )
    try:
        records = catalog.query_records(query)
    except (TypeError, ValueError) as exc:
        _report(runtime, exc, "catalog-search-validation")
        raise HTTPException(status_code=422, detail="invalid catalog search") from exc
    except Exception as exc:  # noqa: BLE001
        _report(runtime, exc, "catalog-search")
        raise HTTPException(status_code=503, detail="catalog is unavailable") from exc
    total = len(records)
    page = records[offset : offset + request.limit]
    next_offset = offset + len(page)
    result = CatalogSearchPageResponse(
        items=tuple(
            _catalog_hit(hit, request.collection, rank=index)
            for index, hit in enumerate(page, start=offset + 1)
        ),
        next_cursor=_encode_cursor(next_offset) if next_offset < total else None,
        total=total,
    )
    if http_request is not None and http_request.url.path.endswith("/search"):
        return JSONResponse(result.model_dump(mode="json", exclude={"total"}))
    return result


@catalog_router.post(
    "/records",
    operation_id="browseCatalogRecords",
    response_model=CatalogBrowseResponse,
    summary="Browse catalog records",
)
def browse_records(
    request: CatalogBrowseRequest,
    runtime: RuntimeDep,
) -> CatalogBrowseResponse:
    """Pages through a collection's records in sorted order, filtered by metadata and an optional
    text match. Returns `total` and a `next_cursor` for the next page. Returns 422 for an invalid
    request.
    """
    catalog = _catalog_component(runtime, request.collection)
    try:
        offset = _decode_cursor(request.cursor)
        filters = dict(request.filters)
        if request.text and request.text.strip():
            filters[SEARCH_TEXT_FIELD] = {"contains": request.text.strip().casefold()}
        rows, next_offset = catalog.scroll(
            limit=request.limit,
            offset=offset,
            flt=filters,
            order_by=request.sort_by,
            descending=request.sort_order == "desc",
        )
        total = catalog.count(filters)
    except HTTPException:
        raise
    except (TypeError, ValueError) as exc:
        _report(runtime, exc, "catalog-browse-validation")
        raise HTTPException(status_code=422, detail="invalid catalog browse request") from exc
    except Exception as exc:  # noqa: BLE001
        _report(runtime, exc, "catalog-browse")
        raise HTTPException(status_code=503, detail="catalog is unavailable") from exc
    return CatalogBrowseResponse(
        items=tuple(_record(row, request.collection) for row in rows),
        next_cursor=_encode_cursor(next_offset),
        total=total,
    )


@catalog_router.post(
    "/scan",
    response_model=CatalogScanResponse,
    operation_id="scanCatalogRecords",
    summary="Scan catalog records",
)
def scan_records(request: CatalogScanRequest, runtime: RuntimeDep, http_request: Request):
    """Walks a collection in stable record-ID order with a keyset cursor, for complete enumeration
    rather than ranking. A retried durable agent task (`x-geonemo-task-id`) receives the page it was
    first given. Returns 422 for an invalid scan.
    """
    from geonemo.core.durable_calls import page_identity, replay_page

    # A durable agent task's retry gets the page it was issued first.
    identity = page_identity(
        runtime,
        "catalog-page",
        http_request.headers.get("x-geonemo-task-id", ""),
        request.model_dump(mode="json"),
    )

    def retrieve():
        catalog = _catalog_component(runtime, request.collection)
        rows = catalog.workflow_records(
            after_id=request.cursor,
            limit=request.limit,
            filters=request.filters,
        )
        ids = [str(row.id) for row in rows]
        if ids != sorted(set(ids)) or any(
            request.cursor is not None and i <= request.cursor for i in ids
        ):
            raise ValueError("catalog keyset did not advance")
        return CatalogScanResponse(
            items=[_record(row, request.collection) for row in rows],
            next_cursor=ids[-1] if len(rows) == request.limit else None,
        )

    try:
        if identity is not None:
            page = replay_page(runtime, identity, lambda: retrieve().model_dump(mode="json"))
            return CatalogScanResponse.model_validate(page)
        return retrieve()
    except ValueError as exc:
        raise HTTPException(422, "invalid catalog scan") from exc
    except Exception as exc:  # noqa: BLE001 - service diagnostics stay private
        _report(runtime, exc, "catalog-scan")
        raise HTTPException(503, "catalog scan is unavailable") from exc


@catalog_router.get(
    "/collections/{collection}/records/{record_id}",
    operation_id="getCatalogRecord",
    response_model=CatalogRecord,
    summary="Get catalog record",
)
def get_record(
    runtime: RuntimeDep,
    collection: str = Path(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
    record_id: str = Path(min_length=1, max_length=5500),
) -> CatalogRecord:
    """Returns one record by ID. Returns 404 when it is missing, 409 when the ID token matches more
    than one record and 422 when the token is invalid.
    """
    try:
        candidates = record_path_candidates(record_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="invalid record ID token") from exc
    catalog = _catalog_component(runtime, collection)
    try:
        rows = catalog.get_records(list(candidates))
    except Exception as exc:  # noqa: BLE001
        _report(runtime, exc, "catalog-record")
        raise HTTPException(status_code=503, detail="catalog is unavailable") from exc
    if not rows:
        raise HTTPException(status_code=404, detail="catalog record not found")
    if len(rows) > 1:
        raise HTTPException(status_code=409, detail="record ID token is ambiguous")
    return _record(rows[0], collection)


@catalog_router.get(
    "/collections/{collection}/metadata-fields",
    operation_id="listCatalogMetadataFields",
    response_model=MetadataFieldList,
    summary="List catalog metadata fields",
)
def metadata_fields(
    runtime: RuntimeDep,
    collection: str = Path(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
) -> MetadataFieldList:
    """Describes the metadata fields found in a collection, derived from a bounded scan of its
    records, for building filters.
    """
    catalog = _catalog_component(runtime, collection)
    try:
        total = catalog.count()
        rows = []
        offset = None
        while len(rows) < min(total, _METADATA_SCAN_LIMIT):
            page, offset = catalog.scroll(
                limit=min(500, _METADATA_SCAN_LIMIT - len(rows)),
                offset=offset,
            )
            rows.extend(page)
            if offset is None or not page:
                break
    except Exception as exc:  # noqa: BLE001
        _report(runtime, exc, "catalog-metadata-fields")
        raise HTTPException(status_code=503, detail="catalog is unavailable") from exc
    fields: dict[str, dict[str, Any]] = {}
    for row in rows:
        for name, value in flatten_scalar_metadata(_public_metadata(dict(row.payload))).items():
            if not name or len(name) > 256:
                continue
            state = fields.setdefault(
                name,
                {"types": set(), "values": [], "count": 0, "minimum": None, "maximum": None},
            )
            state["count"] += 1
            values = value if isinstance(value, list) else [value]
            for item in values:
                state["types"].add(type(item).__name__)
                if (
                    isinstance(item, (str, int, float, bool))
                    and len(state["values"]) < 20
                    and item not in state["values"]
                ):
                    state["values"].append(item)
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    state["minimum"] = (
                        item if state["minimum"] is None else min(state["minimum"], item)
                    )
                    state["maximum"] = (
                        item if state["maximum"] is None else max(state["maximum"], item)
                    )
    return MetadataFieldList(
        items=tuple(
            MetadataFieldSummary(
                name=name,
                value_types=tuple(sorted(state["types"])),
                populated=state["count"],
                sample_values=tuple(state["values"]),
            )
            for name, state in sorted(fields.items())
        ),
        sampled_records=len(rows),
        total_records=total,
        truncated=len(rows) < total,
    )


@catalog_router.get(
    "/collections/{collection}/stats",
    operation_id="getCatalogCollectionStats",
    response_model=CatalogCollectionStats,
    summary="Get catalog collection stats",
)
def collection_stats(
    runtime: RuntimeDep,
    collection: str = Path(min_length=1, max_length=128, pattern=_COLLECTION_PATTERN),
) -> CatalogCollectionStats:
    """Returns a collection's record count, spatial bounds and acquisition time range."""
    catalog = _catalog_component(runtime, collection)
    try:
        summary = catalog.statistics()
    except Exception as exc:  # noqa: BLE001
        _report(runtime, exc, "catalog-statistics")
        raise HTTPException(status_code=503, detail="catalog statistics are unavailable") from exc
    return CatalogCollectionStats(
        collection=collection,
        record_count=summary["record_count"],
        bounds=summary["bounds"],
        acquired_min=summary["acquired_min"],
        acquired_max=summary["acquired_max"],
    )


@catalog_router.post(
    "/records/batch",
    operation_id="getCatalogRecords",
    response_model=CatalogRecordBatchResponse,
    summary="Get catalog records by ID",
)
def get_records(
    request: CatalogRecordBatchRequest,
    runtime: RuntimeDep,
) -> CatalogRecordBatchResponse:
    """Fetches records by ID in one call. Returns the records found and, in `missing_ids`, the IDs
    that were not found.
    """
    catalog = _catalog_component(runtime, request.collection)
    try:
        hits = catalog.get_records(list(request.ids))
    except Exception as exc:  # noqa: BLE001
        _report(runtime, exc, "catalog-records")
        raise HTTPException(status_code=503, detail="catalog is unavailable") from exc
    found = {str(hit.id): hit for hit in hits}
    return CatalogRecordBatchResponse(
        items=tuple(
            _record(found[record_id], request.collection)
            for record_id in request.ids
            if record_id in found
        ),
        missing_ids=tuple(record_id for record_id in request.ids if record_id not in found),
    )


@catalog_router.post(
    "/facets",
    operation_id="facetCatalog",
    response_model=CatalogFacetResponse,
    summary="Count catalog facets",
)
def catalog_facets(
    request: CatalogFacetRequest,
    runtime: RuntimeDep,
) -> CatalogFacetResponse:
    """Counts the values of the requested fields among records that match the filters, and reports
    how much of the matched set each field covers. Use it to build filter choices.
    """
    catalog = _catalog_component(runtime, request.collection)
    try:
        matched = catalog.count(request.filters)
        facets: dict[str, tuple[FacetValue, ...]] = {}
        coverage: dict[str, float] = {}
        for field in request.fields:
            values = catalog.facet(field, flt=request.filters, limit=request.limit)
            facets[field] = tuple(FacetValue(value=item.value, count=item.count) for item in values)
            covered = sum(item.count for item in values)
            coverage[field] = min(1.0, covered / matched) if matched else 0.0
    except (TypeError, ValueError) as exc:
        _report(runtime, exc, "catalog-facets-validation")
        raise HTTPException(status_code=422, detail="invalid catalog facet request") from exc
    except Exception as exc:  # noqa: BLE001
        _report(runtime, exc, "catalog-facets")
        raise HTTPException(status_code=503, detail="catalog is unavailable") from exc
    return CatalogFacetResponse(matched=matched, facets=facets, coverage=coverage)


def _ingest(
    request: CatalogIngestRequest,
    runtime: Any,
) -> dict[str, Any]:
    catalog = _catalog_component(runtime, request.collection)
    records = []
    for record in request.records:
        payload = {
            **{
                key: value
                for key, value in record.metadata.items()
                if key not in INTERNAL_COLLECTION_FIELDS and key != "vector_status"
            },
            "source_id": record.id,
            "collection": request.collection,
            "source_uri": record.source_uri,
            "source_locator": record.source_uri,
            "text": record.text,
            "geometry": record.geometry,
            "geo_footprint": record.geometry,
            "acquired_at": record.acquired_at.isoformat() if record.acquired_at else None,
        }
        if record.media is not None:
            payload[MEDIA_ASSETS_FIELD] = record.media.model_dump(mode="json", exclude_none=True)
        payload = {key: value for key, value in payload.items() if value is not None}
        payload.update(normalized_collection_metadata(payload))
        records.append(
            SpatialRecord(
                source_id=record.id,
                collection=request.collection,
                payload=payload,
                footprint=record.geometry,
                geometry_basis="explicit" if record.geometry else "missing",
                source_locator=record.source_uri,
                acquired_start=record.acquired_at,
                acquired_end=record.acquired_at,
            )
        )
    try:
        persisted = catalog.upsert_many(records)
    except (TypeError, ValueError) as exc:
        _report(runtime, exc, "catalog-ingest-validation")
        raise HTTPException(422, "invalid catalog ingest request") from exc
    except Exception as exc:
        _report(runtime, exc, "catalog-ingest")
        raise HTTPException(503, "catalog ingest is unavailable") from exc
    return {
        "accepted": len(records),
        "persisted": persisted,
        "duplicate": False,
        "record_ids": [record.id for record in request.records],
        "warnings": [],
    }


@catalog_router.post(
    "/ingest",
    operation_id="ingestCatalogRecords",
    response_model=CatalogIngestReceipt,
    summary="Upsert catalog records",
)
def ingest_records(
    request: CatalogIngestRequest,
    runtime: RuntimeDep,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> CatalogIngestReceipt:
    """Inserts or updates catalog records in a collection. The `Idempotency-Key` header is required
    (400 when missing or invalid). Repeating a key with the same body returns the original receipt
    with `duplicate` set, and with a different body returns 409.
    """
    if not idempotency_key:
        raise HTTPException(status_code=400, detail="Idempotency-Key header is required")
    if runtime.catalog_idempotency is None:
        raise HTTPException(status_code=503, detail="catalog idempotency is unavailable")
    payload = request.model_dump(mode="json", exclude_none=True)
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    try:
        response, duplicate = runtime.catalog_idempotency.execute(
            key=idempotency_key,
            fingerprint=fingerprint,
            operation=lambda: _ingest(request, runtime),
        )
    except IdempotencyConflictError as exc:
        _report(runtime, exc, "catalog-ingest-conflict")
        raise HTTPException(
            status_code=409,
            detail="catalog ingest conflicts with existing state",
        ) from exc
    except ValueError as exc:
        _report(runtime, exc, "catalog-idempotency-validation")
        raise HTTPException(status_code=400, detail="invalid Idempotency-Key header") from exc
    response["duplicate"] = duplicate
    return CatalogIngestReceipt.model_validate(response)


@catalog_router.post(
    "/ingest-directory",
    summary="Ingest a media directory",
    operation_id="ingestCatalogDirectory",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
def ingest_directory(request: CatalogDirectoryIngestRequest, runtime: RuntimeDep):
    """Stream bounded ingestion from a directory under a configured media root."""

    try:
        directory, root = resolve_ingest_directory(request.path, runtime.settings)
        media = discover_media(
            directory,
            root,
            limit=runtime.settings.max_ingest_directory_files,
        )
    except (OSError, UnsafeIngestDirectoryError) as exc:
        _report(runtime, exc, "directory-ingest-validation")
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    collection = runtime.settings.catalog_collection

    def events():
        catalog = _catalog_component(runtime, collection)
        ids = [item.record_id for item in media]
        existing: set[str] = set()
        if not request.replace_existing:
            for start in range(0, len(ids), 500):
                existing.update(
                    str(getattr(item, "source_id", getattr(item, "id", "")))
                    for item in catalog.get_records(ids[start : start + 500])
                )
        stats: dict[str, Any] = {
            "discovered": len(media),
            "upserted": 0,
            "skipped": 0,
            "skipped_existing": len(existing),
            "errors": 0,
            "collection": collection,
        }
        processed = len(existing)
        candidates = [item for item in media if item.record_id not in existing]
        if processed:
            yield {
                "type": "progress",
                "current": processed,
                "total": len(media),
                "pct": processed / len(media) * 100 if media else 0,
            }
        for start in range(0, len(candidates), request.batch_size):
            batch = candidates[start : start + request.batch_size]
            drafts: list[CatalogRecordDraft] = []
            for item in batch:
                try:
                    drafts.append(catalog_draft(item, runtime.settings))
                except (OSError, ValueError):
                    stats["skipped"] += 1
                    stats["errors"] += 1
            if drafts:
                receipt = CatalogIngestReceipt.model_validate(
                    _ingest(
                        CatalogIngestRequest(collection=collection, records=tuple(drafts)),
                        runtime,
                    )
                )
                stats["upserted"] += receipt.persisted
            processed += len(batch)
            yield {
                "type": "progress",
                "current": processed,
                "total": len(media),
                "pct": processed / len(media) * 100 if media else 0,
            }
        yield {"type": "done", "stats": stats}

    def report(exc: BaseException) -> str:
        runtime.error_reporter.capture(
            exc,
            component="catalog-api",
            operation="directory-ingest",
        )
        return "Directory ingest failed. Check correlated service telemetry for details."

    return sse_response(events, report=report)
