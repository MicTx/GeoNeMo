# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed geospatial catalog, vector-search, and ingest client contracts."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import datetime
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from pydantic import ConfigDict, Field, field_validator, model_validator

from ._base import ServiceAreaClient
from ._models import (
    MAX_PUBLIC_TEXT_LENGTH,
    WireModel,
    bounded_encoded_json,
    bounded_json,
    json_payload,
    path_identifier,
    utc_datetime,
)
from .errors import ServicesProtocolError
from .gkb import validate_idempotency_key
from .media import (
    MEDIA_CONTRACT_VERSION,
    complete_product_checks,
    validate_media_contract_version,
)


def _record_path_id(record_id: str) -> str:
    raw = record_id.encode("utf-8")
    if not raw or len(raw) > 4096:
        raise ValueError("record ID must contain 1-4096 UTF-8 bytes")
    return "b64." + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _validate_catalog_value(
    model: WireModel,
    *,
    exclude: set[str] | None = None,
) -> None:
    for field_name in ("metadata", "geometry", "filters"):
        value = getattr(model, field_name, None)
        if value is not None:
            bounded_json(value, field_name=f"catalog {field_name}")
    bounded_json(
        model.model_dump(mode="json", exclude=exclude),
        field_name="catalog payload",
    )


def _validate_filters(filters: dict[str, Any]) -> None:
    allowed = {"exists", "gte", "lte", "gt", "lt", "contains", "one_of"}
    for field_name, condition in filters.items():
        if not field_name or len(field_name) > 256 or "\x00" in field_name:
            raise ValueError("catalog filter fields must contain 1-256 safe characters")
        if not isinstance(condition, dict):
            continue
        operators = set(condition)
        if not operators or not operators <= allowed:
            raise ValueError("catalog filter contains an unsupported operator")
        if "exists" in operators and (
            len(operators) != 1 or not isinstance(condition["exists"], bool)
        ):
            raise ValueError("catalog exists filter must contain one boolean value")
        if "exists" not in operators and any(
            isinstance(value, dict) or value is None
            for operator, value in condition.items()
            if operator != "one_of"
        ):
            raise ValueError("catalog range filters require scalar values")
        if "contains" in operators and not isinstance(condition["contains"], str):
            raise ValueError("catalog contains filters require text")
        if "one_of" in operators and (
            len(operators) != 1
            or not isinstance(condition["one_of"], list)
            or not 1 <= len(condition["one_of"]) <= 100
            or any(
                isinstance(value, (dict, list)) or value is None for value in condition["one_of"]
            )
        ):
            raise ValueError("catalog one_of filters require 1-100 scalar values")


def public_catalog_locator(collection: str, record_id: str, candidate: str | None) -> str:
    """Return a credential-free remote URI or an opaque service-owned locator."""

    if candidate:
        parsed = urlsplit(candidate)
        if (
            parsed.scheme.lower() in {"http", "https", "s3", "gs", "az"}
            and parsed.hostname
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
        ):
            return candidate
    return f"catalog://{quote(collection, safe='')}/{quote(record_id, safe='')}"


def public_catalog_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    """Remove storage implementation fields from a catalog response payload."""

    private_fields = {
        "absolute_path",
        "collection",
        "file_path",
        "local_path",
        "path",
        "raster",
        "source_id",
        "source_locator",
        "source_path",
        "source_uri",
    }
    private = object()

    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: cleaned
                for key, item in value.items()
                if key not in private_fields and (cleaned := sanitize(item)) is not private
            }
        if isinstance(value, (list, tuple)):
            return [cleaned for item in value if (cleaned := sanitize(item)) is not private]
        if isinstance(value, str):
            parsed = urlsplit(value)
            if value.startswith(("/", "\\\\")) or parsed.scheme.lower() == "file":
                return private
            if parsed.scheme.lower() in {"http", "https"} and (
                parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
            ):
                return private
        return value

    cleaned = sanitize(payload)
    return cleaned if isinstance(cleaned, dict) else {}


class CollectionInfo(WireModel):
    """A catalog collection with its record count and status."""

    name: str
    record_count: int = Field(default=0, ge=0)
    status: str = "ready"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _safe_name(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")


class CollectionList(WireModel):
    """Collections returned by ``GET /v1/catalog/collections``."""

    items: tuple[CollectionInfo, ...] = ()
    # Set when the request paged (``after`` or ``limit``) and more collections follow.
    next_after: str | None = None


class CatalogRecord(WireModel):
    """A catalog record: its ID, collection, text, metadata, geometry and acquisition time.

    Storage details are not exposed; ``source_uri`` is a remote URI or an opaque ``catalog://``
    locator.
    """

    id: str
    collection: str
    source_uri: str | None = None
    text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    geometry: dict[str, Any] | None = None
    acquired_at: datetime | None = None

    @field_validator("collection")
    @classmethod
    def _safe_collection(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")

    @field_validator("acquired_at")
    @classmethod
    def _utc_acquired_at(cls, value: datetime | None) -> datetime | None:
        return utc_datetime(value, field_name="acquired_at")


class CatalogMediaAssetDraft(WireModel):
    """A zero-copy media asset stored relative to its SAFE product root."""

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    id: str = Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    label: str = Field(min_length=1, max_length=256)
    roles: tuple[Literal["preview", "inspection", "download"], ...] = Field(
        min_length=1, max_length=3
    )
    relative_path: str = Field(min_length=1, max_length=4096)
    media_type: str = Field(min_length=1, max_length=255)
    byte_size: int = Field(ge=0)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    semantic_role: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_-]*$",
    )
    polarization: str | None = Field(default=None, max_length=32)
    spectral_band: str | None = Field(default=None, max_length=32)
    resolution_m: float | None = Field(default=None, gt=0)
    georeferencing_required: bool = False
    georeferencing_annotation_path: str | None = Field(default=None, max_length=4096)

    @model_validator(mode="after")
    def _safe_asset(self) -> CatalogMediaAssetDraft:
        if "\\" in self.relative_path or any(
            ord(character) < 32 or ord(character) == 127 for character in self.relative_path
        ):
            raise ValueError("media asset relative_path must be a safe relative POSIX path")
        path = self.relative_path
        parts = path.split("/")
        if path.startswith("/") or not all(parts) or any(part in {".", ".."} for part in parts):
            raise ValueError("media asset relative_path must be a safe relative POSIX path")
        if len(set(self.roles)) != len(self.roles):
            raise ValueError("media asset roles must be unique")
        if self.byte_size == 0 and {"preview", "inspection"}.intersection(self.roles):
            raise ValueError("inspectable media assets must not be empty")
        if self.georeferencing_annotation_path is not None:
            annotation = self.georeferencing_annotation_path
            annotation_parts = annotation.split("/")
            if (
                annotation.startswith("/")
                or "\\" in annotation
                or not all(annotation_parts)
                or any(part in {".", ".."} for part in annotation_parts)
                or any(ord(character) < 32 or ord(character) == 127 for character in annotation)
            ):
                raise ValueError(
                    "media georeferencing annotation must be a safe relative POSIX path"
                )
        if self.georeferencing_required != (self.georeferencing_annotation_path is not None):
            raise ValueError(
                "media georeferencing_required must match the presence of an annotation"
            )
        return self


class CatalogMediaManifestDraft(WireModel):
    """Private zero-copy mapping from a catalog product to existing image files."""

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    contract_version: str = MEDIA_CONTRACT_VERSION
    product_root: str = Field(min_length=1, max_length=4096)
    assets: tuple[CatalogMediaAssetDraft, ...] = Field(min_length=1, max_length=4096)
    preview_asset_id: str | None = Field(default=None, max_length=256)
    default_inspection_asset_id: str | None = Field(default=None, min_length=1, max_length=256)
    canonical_safe_name: str | None = Field(default=None, min_length=6, max_length=1024)
    product_type: str | None = Field(default=None, min_length=1, max_length=128)
    completeness: Literal["complete-safe"] | None = None
    inventory_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    tree_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    total_byte_size: int | None = Field(default=None, ge=0)

    @field_validator("contract_version")
    @classmethod
    def _compatible_contract_version(cls, value: str) -> str:
        return validate_media_contract_version(value)

    @model_validator(mode="after")
    def _consistent_manifest(self) -> CatalogMediaManifestDraft:
        if "\\" in self.product_root or any(
            ord(character) < 32 or ord(character) == 127 for character in self.product_root
        ):
            raise ValueError("media product_root must be a safe root-relative POSIX path")
        root = self.product_root
        parts = root.split("/")
        if root.startswith("/") or not all(parts) or any(part in {".", ".."} for part in parts):
            raise ValueError("media product_root must be a safe root-relative POSIX path")
        by_id = {asset.id: asset for asset in self.assets}
        if len(by_id) != len(self.assets):
            raise ValueError("media asset IDs must be unique")
        if self.default_inspection_asset_id is not None:
            default = by_id.get(self.default_inspection_asset_id)
            if default is None or "inspection" not in default.roles:
                raise ValueError("default_inspection_asset_id must reference an inspection asset")
        if self.preview_asset_id is not None:
            preview = by_id.get(self.preview_asset_id)
            if preview is None or "preview" not in preview.roles:
                raise ValueError("preview_asset_id must reference a preview asset")
        if self.preview_asset_id is None and self.default_inspection_asset_id is None:
            raise ValueError("media manifest must select a preview or inspection asset")
        product_fields = (
            self.canonical_safe_name,
            self.product_type,
            self.completeness,
            self.inventory_sha256,
            self.tree_sha256,
            self.total_byte_size,
        )
        if any(value is not None for value in product_fields) and not all(
            value is not None for value in product_fields
        ):
            raise ValueError("product media provenance fields must be declared together")
        if self.completeness is not None:
            complete_product_checks(self.completeness).check_manifest(self)
        return self


class CatalogRecordDraft(WireModel):
    """A record to ingest, optionally with a media manifest."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(max_length=4096)
    source_uri: str | None = Field(default=None, max_length=8_192)
    text: str | None = Field(default=None, max_length=MAX_PUBLIC_TEXT_LENGTH)
    metadata: dict[str, Any] = Field(default_factory=dict)
    geometry: dict[str, Any] | None = None
    acquired_at: datetime | None = None
    media: CatalogMediaManifestDraft | None = None

    @field_validator("acquired_at")
    @classmethod
    def _utc_acquired_at(cls, value: datetime | None) -> datetime | None:
        return utc_datetime(value, field_name="acquired_at")

    @model_validator(mode="after")
    def _postgres_safe(self) -> CatalogRecordDraft:
        _validate_catalog_value(self)
        return self


class CatalogSearchRequest(WireModel):
    """Search of one collection by text, metadata filters, bounding box and time range.

    Filter conditions use ``exists``, ``gte``, ``lte``, ``gt``, ``lt``, ``contains`` or ``one_of``.
    A ``filename`` filter, or text that is a full ``.SAFE`` name, selects exactly that product.
    """

    model_config = ConfigDict(extra="forbid")
    collection: str
    text: str | None = Field(default=None, max_length=16_384)
    filters: dict[str, Any] = Field(default_factory=dict, max_length=256)
    bbox: tuple[float, float, float, float] | None = None
    when_from: datetime | None = None
    when_to: datetime | None = None
    cursor: str | None = Field(default=None, max_length=256)
    limit: int = Field(default=20, ge=1, le=500)

    @field_validator("collection")
    @classmethod
    def _safe_collection(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")

    @field_validator("when_from", "when_to")
    @classmethod
    def _utc_bounds(cls, value: datetime | None, info) -> datetime | None:
        return utc_datetime(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _valid_range(self) -> CatalogSearchRequest:
        _validate_bbox_and_time(self.bbox, self.when_from, self.when_to)
        _validate_filters(self.filters)
        _validate_catalog_value(self)
        _ = self.exact_filename
        return self

    @property
    def exact_filename(self) -> str | None:
        """Resolve an explicit filename or a complete SAFE name, never a neighbor."""
        text = self.text.strip() if self.text else None
        inferred = (
            text if text and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.SAFE", text) else None
        )
        if "filename" not in self.filters:
            return inferred
        filename = self.filters["filename"]
        if (
            not isinstance(filename, str)
            or not filename.strip()
            or len(filename) > 1000
            or any(character in filename for character in ("/", "\\", "\x00"))
        ):
            raise ValueError(
                "filename filter must be one nonempty filename, not a path or operator"
            )
        if text and text != filename:
            raise ValueError("exact filename lookup cannot include a different text query")
        return filename


class CatalogHit(WireModel):
    """A search result: a record's ID, collection, score, rank and content."""

    id: str
    collection: str
    score: float | None = None
    rank: int | None = Field(default=None, ge=1)
    source_uri: str | None = None
    text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    geometry: dict[str, Any] | None = None


class CatalogSearchResponse(WireModel):
    """Search hits and the cursor for the next page."""

    items: tuple[CatalogHit, ...] = ()
    next_cursor: str | None = None


class CatalogSearchPageResponse(CatalogSearchResponse):
    """Search hits with the total match count."""

    total: int = Field(default=0, ge=0)


class CatalogBrowseRequest(WireModel):
    """Ordered, paged listing of a collection's records, optionally filtered; ``sort_by`` is a
    metadata
    field path.
    """

    collection: str
    text: str | None = Field(default=None, max_length=1_000)
    filters: dict[str, Any] = Field(default_factory=dict, max_length=256)
    cursor: str | None = Field(default=None, max_length=256)
    limit: int = Field(default=100, ge=1, le=500)
    sort_by: str = "source_id"
    sort_order: Literal["asc", "desc"] = "asc"

    @field_validator("collection")
    @classmethod
    def _safe_collection(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")

    @field_validator("sort_by")
    @classmethod
    def _safe_sort_field(cls, value: str) -> str:
        if (
            not value
            or len(value) > 256
            or "\x00" in value
            or any(not part for part in value.split("."))
        ):
            raise ValueError("sort field must be a safe dotted metadata name")
        return value

    @model_validator(mode="after")
    def _bounded(self) -> CatalogBrowseRequest:
        _validate_filters(self.filters)
        _validate_catalog_value(self)
        return self


class CatalogBrowseResponse(WireModel):
    """A page of records with the cursor for the next page and the total count."""

    items: tuple[CatalogRecord, ...] = ()
    next_cursor: str | None = None
    total: int = Field(default=0, ge=0)


class MetadataFieldSummary(WireModel):
    """A metadata field: its value types, how many records populate it and sample values."""

    name: str = Field(min_length=1, max_length=256)
    value_types: tuple[str, ...] = ()
    populated: int = Field(default=0, ge=0)
    sample_values: tuple[Any, ...] = Field(default=(), max_length=20)


class MetadataFieldList(WireModel):
    """Metadata fields found in a collection; ``truncated`` is true when only a sample of records
    was
    inspected.
    """

    items: tuple[MetadataFieldSummary, ...] = ()
    sampled_records: int = Field(default=0, ge=0)
    total_records: int = Field(default=0, ge=0)
    truncated: bool = False


class CatalogCollectionStats(WireModel):
    """A collection's record count, spatial bounds and acquisition time range."""

    collection: str
    record_count: int = Field(default=0, ge=0)
    bounds: tuple[float, float, float, float] | None = None
    acquired_min: datetime | None = None
    acquired_max: datetime | None = None

    @field_validator("collection")
    @classmethod
    def _safe_collection(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")


class CatalogRecordBatchRequest(WireModel):
    """Request for up to 500 records of a collection by ID."""

    collection: str
    ids: tuple[str, ...] = Field(min_length=1, max_length=500)

    @field_validator("collection")
    @classmethod
    def _safe_collection(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")

    @model_validator(mode="after")
    def _postgres_safe(self) -> CatalogRecordBatchRequest:
        _validate_catalog_value(self)
        return self


class CatalogRecordBatchResponse(WireModel):
    """Records found for a batch request and the IDs that were not found."""

    items: tuple[CatalogRecord, ...] = ()
    missing_ids: tuple[str, ...] = ()


class FacetValue(WireModel):
    """A facet value and the number of records that have it."""

    value: str | int | float | bool
    count: int = Field(ge=0)


class CatalogFacetRequest(WireModel):
    """Request for value counts of up to 64 metadata fields, optionally filtered."""

    collection: str
    fields: tuple[str, ...] = Field(min_length=1, max_length=64)
    filters: dict[str, Any] = Field(default_factory=dict, max_length=256)
    limit: int = Field(default=50, ge=1, le=500)

    @field_validator("collection")
    @classmethod
    def _safe_collection(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")

    @model_validator(mode="after")
    def _postgres_safe(self) -> CatalogFacetRequest:
        _validate_filters(self.filters)
        _validate_catalog_value(self)
        return self


class CatalogFacetResponse(WireModel):
    """Facet value counts per field, the number of matching records and the share of records covered
    per field.
    """

    matched: int = Field(ge=0)
    facets: dict[str, tuple[FacetValue, ...]] = Field(default_factory=dict)
    coverage: dict[str, float] = Field(default_factory=dict)


class CatalogIngestRequest(WireModel):
    """Request to ingest 1 to 500 records into a collection; record IDs must be unique within the
    batch.
    """

    model_config = ConfigDict(extra="forbid")
    collection: str
    records: tuple[CatalogRecordDraft, ...] = Field(min_length=1, max_length=500)

    @field_validator("collection")
    @classmethod
    def _safe_collection(cls, value: str) -> str:
        return path_identifier(value, field_name="collection")

    @model_validator(mode="after")
    def _consistent_vectors(self) -> CatalogIngestRequest:
        ids = [record.id for record in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError("ingest request record IDs must be unique")
        bounded_encoded_json(
            self.model_dump(mode="json"),
            field_name="catalog ingest batch",
        )
        return self


class CatalogIngestReceipt(WireModel):
    """Result of an ingest: how many records were accepted and persisted, and whether it replayed an
    earlier request.
    """

    accepted: int = Field(ge=0)
    persisted: int = Field(ge=0)
    duplicate: bool = False
    record_ids: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _valid_counts(self) -> CatalogIngestReceipt:
        if self.persisted > self.accepted:
            raise ValueError("persisted must not exceed accepted")
        return self


class CatalogDirectoryIngestRequest(WireModel):
    """Request to ingest a directory the server can read, in batches (default 16, at most 64)."""

    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=4_096)
    batch_size: int = Field(default=16, ge=1, le=64)
    replace_existing: bool = False


class CatalogClient(ServiceAreaClient):
    """Use catalog and vector capabilities without storage implementation access."""

    def list_collections(self) -> list[CollectionInfo]:
        """List every collection (``GET /v1/catalog/collections``), following its pages.

        Returns:
            The ``CollectionInfo`` entries.

        Raises:
            ServicesProtocolError: If a page's continuation does not advance.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        items: list[CollectionInfo] = []
        after: str | None = None
        while True:
            page = self.list_collections_page(after=after)
            items.extend(page.items)
            if page.next_after is None:
                return items
            if after is not None and page.next_after <= after:
                # Each continuation sorts after the last; one that does not would loop.
                raise ServicesProtocolError(
                    "catalog collection listing did not advance",
                    operation="catalog collection listing",
                )
            after = page.next_after

    def list_collections_page(self, *, after: str | None = None, limit: int = 64) -> CollectionList:
        """List one page of collections by name (``GET /v1/catalog/collections``).

        Args:
            after: The previous page's ``next_after``; omit for the first page.
            limit: Page size, 1 to 64.

        Returns:
            A ``CollectionList``; its ``next_after`` is set when more collections follow.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "GET",
            "/v1/catalog/collections",
            CollectionList,
            params={"limit": limit, **({"after": after} if after else {})},
            operation="catalog collection listing",
        )
        assert isinstance(result, CollectionList)
        return result

    def search(self, request: CatalogSearchRequest) -> CatalogSearchResponse:
        """Search a collection (``POST /v1/catalog/search``).

        Args:
            request: Search criteria and limit.

        Returns:
            A ``CatalogSearchResponse``.

        Raises:
            ServicesNotFoundError: If the collection does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "POST",
            "/v1/catalog/search",
            CatalogSearchResponse,
            operation="catalog search",
            json=json_payload(request),
        )
        assert isinstance(result, CatalogSearchResponse)
        return result

    def scan(self, request):
        """Read one page of a full scan of a collection (``POST /v1/catalog/scan``).

        Args:
            request: A ``CatalogScanRequest`` with the collection, cursor, limit and exact filters.

        Returns:
            A ``CatalogScanResponse``; pass its ``next_cursor`` to continue.

        Raises:
            ServicesNotFoundError: If the collection does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        from .catalog_scan import CatalogScanResponse

        return self._transport.request_json(
            "POST",
            "/v1/catalog/scan",
            CatalogScanResponse,
            operation="catalog scan",
            json=request.model_dump(mode="json"),
        )

    def search_page(self, request: CatalogSearchRequest) -> CatalogSearchPageResponse:
        """Search a collection and also get the total match count (``POST /v1/catalog/search-
        page``).

        Args:
            request: Search criteria, limit and cursor.

        Returns:
            A ``CatalogSearchPageResponse``.

        Raises:
            ServicesNotFoundError: If the collection does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "POST",
            "/v1/catalog/search-page",
            CatalogSearchPageResponse,
            operation="catalog paged search",
            json=json_payload(request),
        )
        assert isinstance(result, CatalogSearchPageResponse)
        return result

    def browse(self, request: CatalogBrowseRequest) -> CatalogBrowseResponse:
        """List a collection's records in order (``POST /v1/catalog/records``).

        Args:
            request: Collection, filters, sort, limit and cursor.

        Returns:
            A ``CatalogBrowseResponse``.

        Raises:
            ServicesNotFoundError: If the collection does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "POST",
            "/v1/catalog/records",
            CatalogBrowseResponse,
            operation="catalog browse",
            json=json_payload(request),
        )
        assert isinstance(result, CatalogBrowseResponse)
        return result

    def get_record(self, collection: str, record_id: str) -> CatalogRecord | None:
        """Read one record (``GET /v1/catalog/collections/{collection}/records/{record_id}``).

        Args:
            collection: Collection name.
            record_id: Record ID; any text up to 4096 bytes.

        Returns:
            The ``CatalogRecord``, or ``None`` if it does not exist.

        Raises:
            ValueError: If ``collection`` or ``record_id`` is invalid.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        safe_collection = path_identifier(collection, field_name="collection")
        response = self._transport.request(
            "GET",
            f"/v1/catalog/collections/{quote(safe_collection, safe='')}/records/"
            f"{_record_path_id(record_id)}",
            operation="catalog record read",
            allow_not_found=True,
        )
        if response.status_code == 404:
            return None
        return CatalogRecord.model_validate(response.json())

    def collection_stats(self, collection: str) -> CatalogCollectionStats:
        """Get a collection's record count, bounds and time range (``GET
        /v1/catalog/collections/{collection}/stats``).

        Args:
            collection: Collection name.

        Returns:
            The ``CatalogCollectionStats``.

        Raises:
            ValueError: If ``collection`` is invalid.
            ServicesNotFoundError: If the collection does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        safe_collection = path_identifier(collection, field_name="collection")
        result = self._transport.request_json(
            "GET",
            f"/v1/catalog/collections/{quote(safe_collection, safe='')}/stats",
            CatalogCollectionStats,
            operation="catalog collection statistics",
        )
        assert isinstance(result, CatalogCollectionStats)
        return result

    def metadata_fields(self, collection: str) -> MetadataFieldList:
        """List a collection's metadata fields (``GET /v1/catalog/collections/{collection}/metadata-
        fields``).

        Args:
            collection: Collection name.

        Returns:
            The ``MetadataFieldList``.

        Raises:
            ValueError: If ``collection`` is invalid.
            ServicesNotFoundError: If the collection does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        safe_collection = path_identifier(collection, field_name="collection")
        result = self._transport.request_json(
            "GET",
            f"/v1/catalog/collections/{quote(safe_collection, safe='')}/metadata-fields",
            MetadataFieldList,
            operation="catalog metadata fields",
        )
        assert isinstance(result, MetadataFieldList)
        return result

    def get_records(
        self,
        request: CatalogRecordBatchRequest,
    ) -> CatalogRecordBatchResponse:
        """Read several records by ID (``POST /v1/catalog/records/batch``).

        Args:
            request: Collection and up to 500 record IDs.

        Returns:
            The found records and the IDs that were missing.

        Raises:
            ServicesNotFoundError: If the collection does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "POST",
            "/v1/catalog/records/batch",
            CatalogRecordBatchResponse,
            operation="catalog record batch read",
            json=json_payload(request),
        )
        assert isinstance(result, CatalogRecordBatchResponse)
        return result

    def facets(self, request: CatalogFacetRequest) -> CatalogFacetResponse:
        """Count the values of metadata fields (``POST /v1/catalog/facets``).

        Args:
            request: Collection, fields, filters and limit.

        Returns:
            A ``CatalogFacetResponse``.

        Raises:
            ServicesNotFoundError: If the collection does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "POST",
            "/v1/catalog/facets",
            CatalogFacetResponse,
            operation="catalog facets",
            json=json_payload(request),
        )
        assert isinstance(result, CatalogFacetResponse)
        return result

    def ingest(
        self,
        request: CatalogIngestRequest,
        *,
        idempotency_key: str | None = None,
    ) -> CatalogIngestReceipt:
        """Ingest records into a collection (``POST /v1/catalog/ingest``).

        Args:
            request: Collection and records.
            idempotency_key: Replay key (1-256 visible ASCII characters); defaults to a hash of the
                request, so repeating an identical ingest is a safe replay.

        Returns:
            The ``CatalogIngestReceipt``.

        Raises:
            ValueError: If the key is malformed.
            ServicesConflictError: If the key was used for a different request.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        payload = json_payload(request)
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        key = validate_idempotency_key(idempotency_key or f"catalog-ingest:{fingerprint}")
        result = self._transport.request_json(
            "POST",
            "/v1/catalog/ingest",
            CatalogIngestReceipt,
            operation="catalog ingest",
            headers={"Idempotency-Key": key},
            json=payload,
        )
        assert isinstance(result, CatalogIngestReceipt)
        return result


def _validate_bbox_and_time(
    bbox: tuple[float, float, float, float] | None,
    when_from: datetime | None,
    when_to: datetime | None,
) -> None:
    if when_from and when_to and when_to < when_from:
        raise ValueError("when_to must not precede when_from")
    if bbox is None:
        return
    west, south, east, north = bbox
    if not (-180 <= west <= 180 and -180 <= east <= 180):
        raise ValueError("bbox longitude must be between -180 and 180")
    if not (-90 <= south <= 90 and -90 <= north <= 90):
        raise ValueError("bbox latitude must be between -90 and 90")
    if east < west or north < south:
        raise ValueError("bbox maximums must not precede minimums")


__all__ = [
    "CatalogClient",
    "CatalogBrowseRequest",
    "CatalogBrowseResponse",
    "CatalogCollectionStats",
    "CatalogDirectoryIngestRequest",
    "CatalogFacetRequest",
    "CatalogFacetResponse",
    "CatalogHit",
    "CatalogIngestReceipt",
    "CatalogIngestRequest",
    "CatalogRecord",
    "CatalogRecordBatchRequest",
    "CatalogRecordBatchResponse",
    "CatalogRecordDraft",
    "CatalogSearchRequest",
    "CatalogSearchPageResponse",
    "CatalogSearchResponse",
    "CollectionInfo",
    "CollectionList",
    "FacetValue",
    "MetadataFieldList",
    "MetadataFieldSummary",
    "public_catalog_locator",
    "public_catalog_metadata",
]
