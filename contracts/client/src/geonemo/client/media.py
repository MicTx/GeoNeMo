# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed, bounded access to catalog-owned media derivatives and source bytes."""

from __future__ import annotations

import base64
import hashlib
import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import ConfigDict, Field, field_validator, model_validator

from ._base import ServiceAreaClient
from ._models import WireModel, path_identifier
from .errors import ServicesProtocolError

DEFAULT_MAX_MEDIA_BYTES = 16 * 1024 * 1024
MAX_MEDIA_BYTES = 64 * 1024 * 1024
MEDIA_CONTRACT_VERSION = "2.0"
PRODUCT_MEDIA_CONTRACT_VERSION = "2.1"
MAX_GEOREFERENCED_SOURCE_PIXELS = 16_000_000
MAX_GEOREFERENCED_OUTPUT_PIXELS = 4_000_000

GeoreferencingMethod = Literal[
    "affine_crs",
    "embedded_gcps",
    "safe_annotation_gcps",
    "unsupported",
]


def validate_media_contract_version(value: str) -> str:
    """Accept additive v2 minor revisions while rejecting other major versions."""
    match = re.fullmatch(r"(\d+)\.(\d+)", value) if isinstance(value, str) else None
    if match is None or int(match.group(1)) != 2:
        raise ValueError("media contract version must be a compatible 2.x version")
    return value


@dataclass(frozen=True)
class CompleteProductChecks:
    """The checks for one kind of complete product, named by a manifest's ``completeness``.

    ``check_manifest(manifest)`` raises ValueError when a catalog media manifest
    (``CatalogMediaManifestDraft``) is not a complete product of this kind.
    ``check_name(name)`` returns a product manifest's canonical product name, or raises
    ValueError.
    """

    check_manifest: Callable[[Any], None]
    check_name: Callable[[str], str]


@cache
def complete_product_checks(completeness: str) -> CompleteProductChecks:
    """The installed checks for complete products of the kind ``completeness``.

    A client area provides them with a ``geonemo.client.complete_products`` entry point
    named after the kind. A kind that no installed area checks is refused.
    """
    for point in entry_points(group="geonemo.client.complete_products", name=completeness):
        return point.load()
    raise ValueError(f"no installed client area checks {completeness} products")


def _record_path_id(record_id: str) -> str:
    if not isinstance(record_id, str):
        raise ValueError("record ID must be a string")
    raw = record_id.encode("utf-8")
    if not raw or len(raw) > 4096:
        raise ValueError("record ID must contain 1-4096 UTF-8 bytes")
    return "b64." + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _record_base_path(collection: str, record_id: str) -> str:
    safe_collection = path_identifier(collection, field_name="collection")
    return f"/v1/media/records/{safe_collection}/{_record_path_id(record_id)}"


def _selected_bands(bands: tuple[int, ...] | None) -> str | None:
    if bands is None:
        return None
    if not 1 <= len(bands) <= 3 or any(
        isinstance(band, bool) or not isinstance(band, int) or band < 1 for band in bands
    ):
        raise ValueError("bands must select one to three positive band numbers")
    return ",".join(str(band) for band in bands)


def _max_bytes(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_MEDIA_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {MAX_MEDIA_BYTES}")
    return value


def _stretch(value: str) -> str:
    if value not in {"percentile", "minmax", "none"}:
        raise ValueError("stretch must be percentile, minmax, or none")
    return value


def _asset(value: str | None) -> str | None:
    if value is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}", value):
        raise ValueError("asset must contain 1-256 safe characters")
    return value


class MediaAsset(WireModel):
    """One image or file of a catalog record that can be previewed or inspected, with its roles,
    media
    type and size.
    """

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    id: str
    label: str
    roles: tuple[Literal["preview", "inspection"], ...]
    media_type: str
    byte_size: int = Field(ge=0)
    polarization: str | None = None
    spectral_band: str | None = None
    resolution_m: float | None = Field(default=None, gt=0)


class ProductFile(WireModel):
    """One immutable file exposed from a catalog-bound source product."""

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
    safe_relative_path: str
    role: str = Field(min_length=1, max_length=64)
    media_type: str = Field(min_length=1, max_length=255)
    byte_size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    polarization: str | None = Field(default=None, max_length=32)
    spectral_band: str | None = Field(default=None, max_length=64)
    resolution_m: float | None = Field(default=None, gt=0)

    @field_validator("safe_relative_path")
    @classmethod
    def _portable_safe_path(cls, value: str) -> str:
        _validate_safe_relative_path(value)
        return value


class _ProductManifestMetadata(WireModel):
    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    contract_version: str
    collection: str
    record_id: str
    canonical_safe_name: str = Field(min_length=1, max_length=1024)
    product_type: str = Field(min_length=1, max_length=128)
    completeness: Literal["complete-safe"]
    inventory_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tree_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    total_byte_size: int = Field(ge=0)
    total_files: int = Field(ge=1, le=4096)

    @field_validator("contract_version")
    @classmethod
    def _compatible_contract_version(cls, value: str) -> str:
        compatible = validate_media_contract_version(value)
        if int(compatible.split(".", 1)[1]) < 1:
            raise ValueError("product manifests require media contract 2.1 or newer")
        return compatible

    @field_validator("canonical_safe_name")
    @classmethod
    def _product_name(cls, value: str) -> str:
        # The kind of complete product this model admits decides who checks its name.
        (completeness,) = get_args(cls.model_fields["completeness"].annotation)
        return complete_product_checks(completeness).check_name(value)


class ProductManifestPage(_ProductManifestMetadata):
    """One deterministic page returned by the product-manifest endpoint."""

    files: tuple[ProductFile, ...] = Field(max_length=500)
    next_cursor: str | None = Field(default=None, min_length=1, max_length=4096)

    @model_validator(mode="after")
    def _unique_page_members(self) -> ProductManifestPage:
        _validate_unique_product_files(self.files)
        return self


class ProductManifest(_ProductManifestMetadata):
    """A complete manifest assembled from all server pages."""

    files: tuple[ProductFile, ...]

    @model_validator(mode="after")
    def _complete_inventory(self) -> ProductManifest:
        _validate_unique_product_files(self.files)
        if len(self.files) != self.total_files:
            raise ValueError("product manifest files do not match total_files")
        if sum(item.byte_size for item in self.files) != self.total_byte_size:
            raise ValueError("product manifest file sizes do not match total_byte_size")
        return self


class MediaDownload(WireModel):
    """Verified result of an atomic streaming download."""

    path: Path
    asset_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
    byte_size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    inventory_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    safe_relative_path: str | None = None
    resumed_from: int = Field(ge=0)

    @field_validator("safe_relative_path")
    @classmethod
    def _portable_result_path(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_safe_relative_path(value)
        return value


class MediaGeoreferencing(WireModel):
    """Whether a record's pixels can be georeferenced, how, and in which CRS."""

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    status: Literal["supported", "unsupported"]
    method: GeoreferencingMethod
    crs: str | None = None
    reason: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _consistent_status(self) -> MediaGeoreferencing:
        supported = self.method != "unsupported"
        if supported != (self.status == "supported"):
            raise ValueError("media georeferencing status does not match its method")
        if supported and self.crs is None:
            raise ValueError("supported media georeferencing must declare a CRS")
        return self


class MediaInspection(WireModel):
    """Raster details of a record: size, bands, data types, nodata and georeferencing."""

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    contract_version: str
    collection: str
    record_id: str
    format: str | None = None
    mode: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    bands: tuple[str, ...]
    band_count: int = Field(ge=1)
    band_names: tuple[str, ...]
    dtypes: tuple[str, ...]
    nodata: int | float | None = None
    crs: str | None = None
    geo_bbox: tuple[float, float, float, float] | None = None
    byte_size: int = Field(ge=0)
    tile_size: int = Field(ge=1)
    max_level: int = Field(ge=0, le=24)
    native_values: bool
    selected_asset_id: str | None = None
    preview_asset_id: str | None = None
    default_inspection_asset_id: str | None = None
    assets: tuple[MediaAsset, ...] = ()
    georeferencing: MediaGeoreferencing = Field(
        default_factory=lambda: MediaGeoreferencing(
            status="unsupported",
            method="unsupported",
            reason="georeferencing was not reported",
        )
    )

    @field_validator("contract_version")
    @classmethod
    def _compatible_contract_version(cls, value: str) -> str:
        return validate_media_contract_version(value)

    @model_validator(mode="after")
    def _consistent_band_metadata(self) -> MediaInspection:
        if not (len(self.bands) == len(self.band_names) == len(self.dtypes) == self.band_count):
            raise ValueError("media band metadata does not match band_count")
        return self


class MediaPixel(WireModel):
    """Pixel values at one position, and its longitude and latitude when georeferenced."""

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    values: tuple[int | float, ...] = Field(min_length=1, max_length=256)
    value: tuple[int | float, ...] = Field(min_length=1, max_length=256)
    nodata: bool
    lonlat: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _consistent_value_alias(self) -> MediaPixel:
        if self.values != self.value:
            raise ValueError("media pixel value alias does not match values")
        for number in (*self.values, *(self.lonlat or ())):
            if not math.isfinite(float(number)):
                raise ValueError("media pixel values must be finite")
        return self


class MediaHistogramBand(WireModel):
    """Statistics and histogram of one band."""

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    band: int = Field(ge=1)
    min: float
    max: float
    mean: float
    stddev: float = Field(ge=0)
    counts: tuple[int, ...] = Field(min_length=2, max_length=256)
    edges: tuple[float, ...] = Field(min_length=3, max_length=257)

    @model_validator(mode="after")
    def _valid_histogram(self) -> MediaHistogramBand:
        if len(self.edges) != len(self.counts) + 1:
            raise ValueError("histogram edges must contain one more value than counts")
        values = (self.min, self.max, self.mean, self.stddev, *self.edges)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("histogram values must be finite")
        if self.max < self.min or any(count < 0 for count in self.counts):
            raise ValueError("histogram bounds and counts must be non-negative and ordered")
        return self


class MediaHistogram(WireModel):
    """Per-band histograms of a record."""

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)

    sampled: bool
    sample_size: int = Field(ge=0)
    value_kind: Literal["native"]
    bands: tuple[MediaHistogramBand, ...]
    bins: int = Field(ge=2, le=256)
    channels: tuple[str, ...]
    channel_names: tuple[str, ...]
    values: tuple[tuple[int, ...], ...]

    @model_validator(mode="after")
    def _consistent_histogram(self) -> MediaHistogram:
        size = len(self.bands)
        if not (len(self.channels) == len(self.channel_names) == len(self.values) == size):
            raise ValueError("histogram channel metadata does not match bands")
        if any(len(counts) != self.bins for counts in self.values):
            raise ValueError("histogram values do not match bins")
        if tuple(band.counts for band in self.bands) != self.values:
            raise ValueError("histogram values do not match native band counts")
        return self


class MediaContent(WireModel):
    """Bytes returned by a media call, with their media type, size and SHA-256."""

    content: bytes
    media_type: str = Field(min_length=1, max_length=255)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_size: int = Field(ge=0)
    content_range: str | None = Field(default=None, max_length=128)
    filename: str | None = Field(default=None, max_length=255)
    media_role: Literal["source", "companion", "manifest"] | None = None
    asset_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
    georeferencing_method: GeoreferencingMethod | None = None

    @model_validator(mode="after")
    def _consistent_content(self) -> MediaContent:
        if len(self.content) != self.byte_size:
            raise ValueError("media byte_size does not match content")
        if hashlib.sha256(self.content).hexdigest() != self.sha256:
            raise ValueError("media sha256 does not match content")
        return self


class MediaClient(ServiceAreaClient):
    """Read only media selected by an authoritative catalog collection and record ID."""

    def inspect(
        self, collection: str, record_id: str, *, asset: str | None = None
    ) -> MediaInspection:
        """Inspect a record's raster (``GET /v1/media/records/{collection}/{record_id}/inspect``).

        Args:
            collection: Catalog collection.
            record_id: Record ID within the collection.
            asset: Asset ID to inspect; defaults to the record's primary asset.

        Returns:
            The ``MediaInspection``.

        Raises:
            ServicesNotFoundError: If the record or asset does not exist.
            ServicesClientError: On other transport or HTTP failures.
        """
        selected_asset = _asset(asset)
        result = self._transport.request_json(
            "GET",
            f"{_record_base_path(collection, record_id)}/inspect",
            MediaInspection,
            params={"asset": selected_asset} if selected_asset is not None else None,
            operation="catalog media inspection",
        )
        assert isinstance(result, MediaInspection)
        return result

    def product_manifest_page(
        self,
        collection: str,
        record_id: str,
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> ProductManifestPage:
        """Return one deterministic page of an immutable product inventory."""

        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        if cursor is not None and (
            not isinstance(cursor, str) or not cursor or len(cursor.encode("utf-8")) > 4096
        ):
            raise ValueError("cursor must contain 1-4096 UTF-8 bytes")
        params: dict[str, int | str] = {"limit": limit}
        if cursor is not None:
            params["cursor"] = cursor
        result = self._transport.request_json(
            "GET",
            f"{_record_base_path(collection, record_id)}/product-manifest",
            ProductManifestPage,
            params=params,
            operation="catalog product manifest",
        )
        assert isinstance(result, ProductManifestPage)
        return result

    def product_manifest(
        self,
        collection: str,
        record_id: str,
        *,
        page_size: int = 500,
    ) -> ProductManifest:
        """Retrieve and validate every page of a product inventory."""

        first = self.product_manifest_page(collection, record_id, limit=page_size)
        pages = [first]
        seen_cursors: set[str] = set()
        cursor = first.next_cursor
        page_requests = 1
        while cursor is not None:
            if sum(len(page.files) for page in pages) >= first.total_files:
                raise ServicesProtocolError(
                    "GeoNeMo Services catalog product manifest has an unexpected cursor",
                    operation="catalog product manifest",
                )
            if cursor in seen_cursors:
                raise ServicesProtocolError(
                    "GeoNeMo Services catalog product manifest repeated a cursor",
                    operation="catalog product manifest",
                )
            seen_cursors.add(cursor)
            page = self.product_manifest_page(collection, record_id, limit=page_size, cursor=cursor)
            page_requests += 1
            if not page.files or page_requests > first.total_files + 1:
                raise ServicesProtocolError(
                    "GeoNeMo Services catalog product manifest pagination made no progress",
                    operation="catalog product manifest",
                )
            if _manifest_identity(page) != _manifest_identity(first):
                raise ServicesProtocolError(
                    "GeoNeMo Services catalog product manifest changed between pages",
                    operation="catalog product manifest",
                )
            pages.append(page)
            cursor = page.next_cursor

        files = tuple(item for page in pages for item in page.files)
        if tuple(sorted(files, key=_product_file_order)) != files:
            raise ServicesProtocolError(
                "GeoNeMo Services catalog product manifest files are not deterministically ordered",
                operation="catalog product manifest",
            )
        try:
            return ProductManifest(
                **first.model_dump(exclude={"files", "next_cursor"}),
                files=files,
            )
        except ValueError:
            raise ServicesProtocolError(
                "GeoNeMo Services catalog product manifest pages are inconsistent",
                operation="catalog product manifest",
            ) from None

    def preview(
        self,
        collection: str,
        record_id: str,
        *,
        max_width: int = 1024,
        max_height: int = 1024,
        bands: tuple[int, ...] | None = None,
        stretch: Literal["percentile", "minmax", "none"] = "percentile",
        max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
        asset: str | None = None,
    ) -> MediaContent:
        """Render a bounded preview image (``GET
        /v1/media/records/{collection}/{record_id}/preview``).

        Args:
            collection: Catalog collection.
            record_id: Record ID within the collection.
            max_width: Maximum width in pixels, 32 to 2048.
            max_height: Maximum height in pixels, 32 to 2048.
            bands: One to three 1-based band numbers; default is the service's choice.
            stretch: Contrast stretch: ``percentile``, ``minmax`` or ``none``.
            max_bytes: Largest response accepted.
            asset: Asset ID; defaults to the record's primary asset.

        Returns:
            The image as ``MediaContent``.

        Raises:
            ValueError: If an argument is out of range.
            ServicesNotFoundError: If the record or asset does not exist.
            ServicesProtocolError: If the response exceeds ``max_bytes`` or fails validation.
            ServicesClientError: On other transport or HTTP failures.
        """
        if not 32 <= max_width <= 2048 or not 32 <= max_height <= 2048:
            raise ValueError("preview dimensions must be between 32 and 2048 pixels")
        selected = _selected_bands(bands)
        params = {
            "max_width": max_width,
            "max_height": max_height,
            "stretch": _stretch(stretch),
        }
        if selected is not None:
            params["bands"] = selected
        if (selected_asset := _asset(asset)) is not None:
            params["asset"] = selected_asset
        response = self._transport.request(
            "GET",
            f"{_record_base_path(collection, record_id)}/preview",
            params=params,
            operation="catalog media preview",
        )
        return _media_content(response, operation="catalog media preview", max_bytes=max_bytes)

    def tile(
        self,
        collection: str,
        record_id: str,
        *,
        z: int,
        x: int,
        y: int,
        bands: tuple[int, ...] | None = None,
        stretch: Literal["percentile", "minmax", "none"] = "percentile",
        max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
        asset: str | None = None,
    ) -> MediaContent:
        """Render one map tile (``GET
        /v1/media/records/{collection}/{record_id}/tiles/{z}/{x}/{y}``).

        Args:
            collection: Catalog collection.
            record_id: Record ID within the collection.
            z: Tile level, 0 to 24.
            x: Tile column.
            y: Tile row.
            bands: One to three 1-based band numbers.
            stretch: Contrast stretch: ``percentile``, ``minmax`` or ``none``.
            max_bytes: Largest response accepted.
            asset: Asset ID; defaults to the record's primary asset.

        Returns:
            The tile image as ``MediaContent``.

        Raises:
            ValueError: If a coordinate or band selection is invalid.
            ServicesNotFoundError: If the record, asset or tile does not exist.
            ServicesProtocolError: If the response exceeds ``max_bytes`` or fails validation.
            ServicesClientError: On other transport or HTTP failures.
        """
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (z, x, y)
        ):
            raise ValueError("tile coordinates must be non-negative integers")
        if z > 24:
            raise ValueError("tile level must not exceed 24")
        selected = _selected_bands(bands)
        params = {"stretch": _stretch(stretch)}
        if selected is not None:
            params["bands"] = selected
        if (selected_asset := _asset(asset)) is not None:
            params["asset"] = selected_asset
        response = self._transport.request(
            "GET",
            f"{_record_base_path(collection, record_id)}/tiles/{z}/{x}/{y}",
            params=params,
            operation="catalog media tile",
        )
        return _media_content(response, operation="catalog media tile", max_bytes=max_bytes)

    def pixel(
        self,
        collection: str,
        record_id: str,
        *,
        x: int,
        y: int,
        asset: str | None = None,
    ) -> MediaPixel:
        """Read the pixel values at one position (``GET
        /v1/media/records/{collection}/{record_id}/pixel``).

        Args:
            collection: Catalog collection.
            record_id: Record ID within the collection.
            x: Column, from 0.
            y: Row, from 0.
            asset: Asset ID; defaults to the record's primary asset.

        Returns:
            The ``MediaPixel``.

        Raises:
            ValueError: If ``x`` or ``y`` is not a non-negative integer.
            ServicesNotFoundError: If the record or asset does not exist.
            ServicesClientError: On other transport or HTTP failures.
        """
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (x, y)
        ):
            raise ValueError("pixel coordinates must be non-negative integers")
        params: dict[str, int | str] = {"x": x, "y": y}
        if (selected_asset := _asset(asset)) is not None:
            params["asset"] = selected_asset
        result = self._transport.request_json(
            "GET",
            f"{_record_base_path(collection, record_id)}/pixel",
            MediaPixel,
            params=params,
            operation="catalog media pixel inspection",
        )
        assert isinstance(result, MediaPixel)
        return result

    def histogram(
        self,
        collection: str,
        record_id: str,
        *,
        bins: int = 64,
        bands: tuple[int, ...] | None = None,
        asset: str | None = None,
    ) -> MediaHistogram:
        """Compute per-band histograms (``GET
        /v1/media/records/{collection}/{record_id}/histogram``).

        Args:
            collection: Catalog collection.
            record_id: Record ID within the collection.
            bins: Number of bins, 2 to 256.
            bands: One to three 1-based band numbers; default is the service's choice.
            asset: Asset ID; defaults to the record's primary asset.

        Returns:
            The ``MediaHistogram``.

        Raises:
            ValueError: If ``bins`` or ``bands`` is out of range.
            ServicesNotFoundError: If the record or asset does not exist.
            ServicesClientError: On other transport or HTTP failures.
        """
        if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 256:
            raise ValueError("bins must be between 2 and 256")
        selected = _selected_bands(bands)
        params: dict[str, int | str] = {"bins": bins}
        if selected is not None:
            params["bands"] = selected
        if (selected_asset := _asset(asset)) is not None:
            params["asset"] = selected_asset
        result = self._transport.request_json(
            "GET",
            f"{_record_base_path(collection, record_id)}/histogram",
            MediaHistogram,
            params=params,
            operation="catalog media histogram",
        )
        assert isinstance(result, MediaHistogram)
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
        """Download a record's source bytes into memory (``GET
        /v1/media/records/{collection}/{record_id}/download``).

        Args:
            collection: Catalog collection.
            record_id: Record ID within the collection.
            byte_range: Optional ``(start, end)`` byte range; ``end`` may be ``None`` for the rest.
            max_bytes: Largest response accepted.
            asset: Asset ID; defaults to the record's primary asset.

        Returns:
            The bytes as ``MediaContent``.

        Raises:
            ValueError: If the range or ``max_bytes`` is invalid.
            ServicesNotFoundError: If the record or asset does not exist.
            ServicesProtocolError: If the response exceeds ``max_bytes`` or fails validation.
            ServicesClientError: On other transport or HTTP failures.
        """
        limit = _max_bytes(max_bytes)
        headers: dict[str, str] = {}
        if byte_range is not None:
            start, end = byte_range
            if (
                isinstance(start, bool)
                or not isinstance(start, int)
                or start < 0
                or (end is not None and (isinstance(end, bool) or not isinstance(end, int)))
                or (end is not None and end < start)
            ):
                raise ValueError("byte_range must contain an ordered non-negative range")
            if end is not None and end - start + 1 > limit:
                raise ValueError("byte_range exceeds max_bytes")
            headers["Range"] = f"bytes={start}-{'' if end is None else end}"
        params = {}
        if (selected_asset := _asset(asset)) is not None:
            params["asset"] = selected_asset
        response = self._transport.request(
            "GET",
            f"{_record_base_path(collection, record_id)}/download",
            headers=headers,
            params=params,
            accepted_statuses=(206,),
            operation="catalog media download",
        )
        return _media_content(response, operation="catalog media download", max_bytes=limit)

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
        """Stream a catalog asset to disk, verify it, and atomically publish it."""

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
        target = Path(destination)
        if not target.name:
            raise ValueError("destination must name a file")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.resolve() != target.parent.absolute():
            raise ValueError("download destination parent must not contain symbolic links")
        partial = target.with_name(f"{target.name}.part")
        if target.is_symlink():
            raise ValueError("download destination must not be a symbolic link")
        if target.exists() and not target.is_file():
            raise ValueError("download destination must be a regular file")
        if partial.is_symlink():
            raise ValueError("download partial path must not be a symbolic link")
        if partial.exists() and not partial.is_file():
            raise ValueError("download partial path must be a regular file")

        if target.is_file() and _file_matches(
            target, byte_size=expected_byte_size, sha256=expected_sha256
        ):
            return MediaDownload(
                path=target,
                asset_id=selected_asset,
                byte_size=expected_byte_size,
                sha256=expected_sha256,
                inventory_sha256=expected_inventory_sha256,
                safe_relative_path=expected_safe_relative_path,
                resumed_from=expected_byte_size,
            )

        if not resume and partial.exists():
            partial.unlink()
        resumed_from = partial.stat().st_size if partial.is_file() else 0
        if resumed_from > expected_byte_size:
            partial.unlink()
            resumed_from = 0
        if resumed_from == expected_byte_size:
            if _file_matches(partial, byte_size=expected_byte_size, sha256=expected_sha256):
                return _promote_verified_download(
                    partial=partial,
                    target=target,
                    asset=selected_asset,
                    expected_byte_size=expected_byte_size,
                    expected_sha256=expected_sha256,
                    expected_inventory_sha256=expected_inventory_sha256,
                    expected_safe_relative_path=expected_safe_relative_path,
                    resumed_from=resumed_from,
                )
            partial.unlink()
            resumed_from = 0

        params = {"asset": selected_asset}
        operation = "catalog media streaming download"
        digest = hashlib.sha256()
        if resumed_from:
            _update_digest_from_file(digest, partial, chunk_size=chunk_size)
        written = resumed_from
        first_request = True
        while first_request or written < expected_byte_size:
            first_request = False
            request_start = written
            request_end = min(expected_byte_size - 1, request_start + range_size - 1)
            headers = (
                {"Range": f"bytes={request_start}-{request_end}"} if expected_byte_size else {}
            )
            with self._transport.stream(
                "GET",
                f"{_record_base_path(collection, record_id)}/download",
                headers=headers,
                params=params,
                accepted_statuses=(200, 206, 416),
                operation=operation,
            ) as response:
                if response.status_code == 416:
                    raise ServicesProtocolError(
                        "GeoNeMo Services rejected a valid resumable download range",
                        status_code=416,
                        operation=operation,
                    )
                append = response.status_code == 206
                if append:
                    expected_range = f"bytes {request_start}-{request_end}/{expected_byte_size}"
                    if response.headers.get("content-range") != expected_range:
                        raise ServicesProtocolError(
                            "GeoNeMo Services returned an invalid resumable content range",
                            status_code=response.status_code,
                            operation=operation,
                        )
                elif request_start:
                    # A legacy origin may ignore Range. Restart safely from its full response.
                    digest = hashlib.sha256()
                    written = 0
                    resumed_from = 0
                _validate_download_headers(
                    response.headers,
                    asset=selected_asset,
                    expected_sha256=expected_sha256,
                    expected_inventory_sha256=expected_inventory_sha256,
                    expected_safe_relative_path=expected_safe_relative_path,
                    status_code=response.status_code,
                    operation=operation,
                )
                mode = "ab" if append else "wb"
                with partial.open(mode) as output:
                    for chunk in response.iter_bytes(chunk_size=chunk_size):
                        written += len(chunk)
                        if written > expected_byte_size:
                            output.close()
                            partial.unlink(missing_ok=True)
                            raise ServicesProtocolError(
                                "GeoNeMo Services streaming download exceeded expected_byte_size",
                                status_code=response.status_code,
                                operation=operation,
                            )
                        output.write(chunk)
                        digest.update(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                if append and written != request_end + 1:
                    raise ServicesProtocolError(
                        "GeoNeMo Services returned a truncated ranged download",
                        status_code=response.status_code,
                        operation=operation,
                    )
                if not append and written != expected_byte_size:
                    raise ServicesProtocolError(
                        "GeoNeMo Services returned a truncated full download",
                        status_code=response.status_code,
                        operation=operation,
                    )

        if written != expected_byte_size or digest.hexdigest() != expected_sha256:
            partial.unlink(missing_ok=True)
            raise ServicesProtocolError(
                "GeoNeMo Services streaming download failed size or SHA-256 verification",
                operation=operation,
            )
        os.replace(partial, target)
        return MediaDownload(
            path=target,
            asset_id=selected_asset,
            byte_size=written,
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
        """Render a rectangular pixel window of a georeferenced record (``GET
        /v1/media/records/{collection}/{record_id}/georeferenced-window``).

        Args:
            collection: Catalog collection.
            record_id: Record ID within the collection.
            x: Left pixel column of the window.
            y: Top pixel row of the window.
            width: Window width in source pixels, 1 to 4096.
            height: Window height in source pixels, 1 to 4096.
            output_width: Rendered width in pixels, 1 to 4096; defaults to ``width``.
            output_height: Rendered height in pixels, 1 to 4096; defaults to ``height``.
            bands: One to three 1-based band numbers.
            max_bytes: Largest response accepted.
            asset: Asset ID; defaults to the record's primary asset.

        Returns:
            The rendered window as ``MediaContent``.

        Raises:
            ValueError: If the window, output size or bands are invalid.
            ServicesNotFoundError: If the record or asset does not exist.
            ServicesProtocolError: If the response exceeds ``max_bytes`` or fails validation.
            ServicesClientError: On other transport or HTTP failures.
        """
        rendered_width, rendered_height, selected = _georeferenced_window_parameters(
            x=x,
            y=y,
            width=width,
            height=height,
            output_width=output_width,
            output_height=output_height,
            bands=bands,
        )
        params: dict[str, int | str] = {
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "output_width": rendered_width,
            "output_height": rendered_height,
        }
        if selected is not None:
            params["bands"] = selected
        if (selected_asset := _asset(asset)) is not None:
            params["asset"] = selected_asset
        response = self._transport.request(
            "GET",
            f"{_record_base_path(collection, record_id)}/georeferenced-window",
            params=params,
            operation="catalog media georeferenced window",
        )
        return _media_content(
            response,
            operation="catalog media georeferenced window",
            max_bytes=max_bytes,
        )


def _validate_unique_product_files(files: tuple[ProductFile, ...]) -> None:
    ids = [item.id for item in files]
    paths = [item.safe_relative_path for item in files]
    if len(ids) != len(set(ids)):
        raise ValueError("product manifest contains duplicate file IDs")
    if len(paths) != len(set(paths)):
        raise ValueError("product manifest contains duplicate SAFE-relative paths")


def _validate_safe_relative_path(value: str) -> None:
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode("utf-8")) > 4096
        or not value.isascii()
        or any(not 32 <= ord(character) <= 126 for character in value)
        or value.startswith("/")
        or "\\" in value
        or "\0" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ValueError("safe_relative_path must be a portable relative product path")


def _product_file_order(item: ProductFile) -> tuple[str, str, str]:
    return (item.safe_relative_path.casefold(), item.safe_relative_path, item.id)


def _manifest_identity(page: ProductManifestPage) -> tuple[Any, ...]:
    return (
        page.contract_version,
        page.collection,
        page.record_id,
        page.canonical_safe_name,
        page.product_type,
        page.completeness,
        page.inventory_sha256,
        page.tree_sha256,
        page.total_byte_size,
        page.total_files,
    )


def _validate_expected_download(
    *,
    expected_byte_size: int,
    expected_sha256: str,
    expected_inventory_sha256: str | None,
    expected_safe_relative_path: str | None,
    chunk_size: int,
    range_size: int,
) -> None:
    if (
        isinstance(expected_byte_size, bool)
        or not isinstance(expected_byte_size, int)
        or expected_byte_size < 0
    ):
        raise ValueError("expected_byte_size must be a non-negative integer")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")
    if expected_inventory_sha256 is not None and (
        not isinstance(expected_inventory_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", expected_inventory_sha256)
    ):
        raise ValueError("expected_inventory_sha256 must be a lowercase SHA-256 digest")
    if expected_safe_relative_path is not None:
        _validate_safe_relative_path(expected_safe_relative_path)
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or not 4096 <= chunk_size <= 16 * 1024 * 1024
    ):
        raise ValueError("chunk_size must be between 4096 and 16777216 bytes")
    if (
        isinstance(range_size, bool)
        or not isinstance(range_size, int)
        or not 1 <= range_size <= 512 * 1024 * 1024
    ):
        raise ValueError("range_size must be between 1 and 536870912 bytes")


def _validate_download_headers(
    headers: Mapping[str, str],
    *,
    asset: str,
    expected_sha256: str,
    expected_inventory_sha256: str | None,
    expected_safe_relative_path: str | None,
    status_code: int,
    operation: str,
) -> None:
    reported = headers.get("x-geonemo-asset-sha256")
    if reported is not None and reported != expected_sha256:
        raise ServicesProtocolError(
            "GeoNeMo Services reported an unexpected asset SHA-256",
            status_code=status_code,
            operation=operation,
        )
    reported_asset = headers.get("x-geonemo-media-asset")
    if reported_asset is not None and reported_asset != asset:
        raise ServicesProtocolError(
            "GeoNeMo Services reported an unexpected media asset",
            status_code=status_code,
            operation=operation,
        )
    etag = headers.get("etag")
    if etag is not None and etag != f'"{expected_sha256}"':
        raise ServicesProtocolError(
            "GeoNeMo Services reported an unexpected asset ETag",
            status_code=status_code,
            operation=operation,
        )
    inventory = headers.get("x-geonemo-safe-inventory-sha256")
    if expected_inventory_sha256 is not None and inventory != expected_inventory_sha256:
        raise ServicesProtocolError(
            "GeoNeMo Services reported an unexpected SAFE inventory SHA-256",
            status_code=status_code,
            operation=operation,
        )
    relative_path = headers.get("x-geonemo-safe-relative-path")
    if expected_safe_relative_path is not None and relative_path != expected_safe_relative_path:
        raise ServicesProtocolError(
            "GeoNeMo Services reported an unexpected SAFE-relative path",
            status_code=status_code,
            operation=operation,
        )


def _update_digest_from_file(digest: Any, path: Path, *, chunk_size: int) -> None:
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)


def _file_matches(path: Path, *, byte_size: int, sha256: str) -> bool:
    if path.stat().st_size != byte_size:
        return False
    digest = hashlib.sha256()
    _update_digest_from_file(digest, path, chunk_size=1024 * 1024)
    return digest.hexdigest() == sha256


def _promote_verified_download(
    *,
    partial: Path,
    target: Path,
    asset: str,
    expected_byte_size: int,
    expected_sha256: str,
    expected_inventory_sha256: str | None,
    expected_safe_relative_path: str | None,
    resumed_from: int,
) -> MediaDownload:
    if not _file_matches(partial, byte_size=expected_byte_size, sha256=expected_sha256):
        partial.unlink(missing_ok=True)
        raise ServicesProtocolError(
            "Existing resumable download failed size or SHA-256 verification",
            operation="catalog media streaming download",
        )
    os.replace(partial, target)
    return MediaDownload(
        path=target,
        asset_id=asset,
        byte_size=expected_byte_size,
        sha256=expected_sha256,
        inventory_sha256=expected_inventory_sha256,
        safe_relative_path=expected_safe_relative_path,
        resumed_from=resumed_from,
    )


def _media_content(response, *, operation: str, max_bytes: int) -> MediaContent:
    limit = _max_bytes(max_bytes)
    body = response.content
    if len(body) > limit:
        raise ServicesProtocolError(
            f"GeoNeMo Services {operation} exceeded the caller byte limit",
            status_code=response.status_code,
            operation=operation,
        )
    media_type = response.headers.get("content-type", "application/octet-stream").split(";", 1)[0]
    disposition = response.headers.get("content-disposition")
    filename = None
    if disposition:
        for item in disposition.split(";")[1:]:
            key, separator, value = item.strip().partition("=")
            if separator and key.casefold() == "filename":
                candidate = value.strip().strip('"').replace("\\", "/").rsplit("/", 1)[-1]
                filename = candidate or None
                break
    return MediaContent(
        content=body,
        media_type=media_type,
        sha256=hashlib.sha256(body).hexdigest(),
        byte_size=len(body),
        content_range=response.headers.get("content-range"),
        filename=filename,
        media_role=response.headers.get("x-geonemo-media-role"),
        asset_id=response.headers.get("x-geonemo-media-asset"),
        georeferencing_method=response.headers.get("x-geonemo-media-georeferencing"),
    )


def _georeferenced_window_parameters(
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    output_width: int | None,
    output_height: int | None,
    bands: tuple[int, ...] | None,
) -> tuple[int, int, str | None]:
    values = (x, y, width, height)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError("window coordinates and dimensions must be integers")
    if x < 0 or y < 0 or not 1 <= width <= 4096 or not 1 <= height <= 4096:
        raise ValueError(
            "window offsets must be non-negative and dimensions between 1 and 4096 pixels"
        )
    if width * height > MAX_GEOREFERENCED_SOURCE_PIXELS:
        raise ValueError("source window must not exceed 16000000 pixels")
    rendered_width = width if output_width is None else output_width
    rendered_height = height if output_height is None else output_height
    if any(
        isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 4096
        for value in (rendered_width, rendered_height)
    ):
        raise ValueError("output dimensions must be between 1 and 4096 pixels")
    if rendered_width * rendered_height > MAX_GEOREFERENCED_OUTPUT_PIXELS:
        raise ValueError("georeferenced output must not exceed 4000000 pixels")
    return rendered_width, rendered_height, _selected_bands(bands)


__all__ = [
    "DEFAULT_MAX_MEDIA_BYTES",
    "MAX_MEDIA_BYTES",
    "MEDIA_CONTRACT_VERSION",
    "PRODUCT_MEDIA_CONTRACT_VERSION",
    "MAX_GEOREFERENCED_OUTPUT_PIXELS",
    "MAX_GEOREFERENCED_SOURCE_PIXELS",
    "MediaClient",
    "MediaContent",
    "MediaDownload",
    "MediaHistogram",
    "MediaHistogramBand",
    "MediaGeoreferencing",
    "MediaInspection",
    "MediaAsset",
    "MediaPixel",
    "ProductFile",
    "ProductManifest",
    "ProductManifestPage",
    "validate_media_contract_version",
]
