# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copernicus Data Space Ecosystem (CDSE) discovery and SAFE inventory.

The CDSE STAC catalogue is useful for discovery, but an Item's ``assets`` mapping is
not an exhaustive manifest of the expanded SAFE product.  Exact expanded-product
inventory therefore comes from the Item's S3 SAFE prefix and ``ListObjectsV2``.

This module deliberately contains no credential loading or filesystem writes.  HTTP
and S3 clients are injected, which keeps tests offline and lets the caller own secret
handling and download policy.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import PurePosixPath
from typing import Any, Protocol
from urllib.parse import urljoin, urlparse

import httpx

CDSE_STAC_SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"
SENTINEL_1_GRD_COLLECTION = "sentinel-1-grd"
SENTINEL_2_L2A_COLLECTION = "sentinel-2-l2a"
CDSE_SENTINEL_COLLECTIONS = (
    SENTINEL_1_GRD_COLLECTION,
    SENTINEL_2_L2A_COLLECTION,
)

_RETRYABLE_HTTP_STATUSES = {408, 425, 429}
_MISSING = object()


class CdseError(RuntimeError):
    """Base class for CDSE adapter failures."""


class CdseRequestError(CdseError):
    """A CDSE request failed after applying the configured retry policy."""


class CdseProtocolError(CdseError):
    """A CDSE response did not have the shape required for safe processing."""


class CdseSafeLocationError(CdseProtocolError):
    """An Item did not identify one unambiguous S3 SAFE prefix."""


class UnsafeCdseKeyError(CdseProtocolError):
    """An S3 listing contained a key unsafe for relative local materialization."""


class IncompleteCdseListingError(CdseProtocolError):
    """An S3 listing could not prove that the full prefix was enumerated."""


class _HttpClient(Protocol):
    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response: ...


class _S3Client(Protocol):
    def list_objects_v2(self, **kwargs: Any) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class CdseStacItem:
    """A discovered STAC Item with the provider payload retained losslessly."""

    item_id: str
    collection: str
    raw: Mapping[str, Any]
    enclosure_links: tuple[Mapping[str, Any], ...]

    @property
    def provider_item_id(self) -> str:
        return self.item_id

    @property
    def provider_collection(self) -> str:
        return self.collection

    @property
    def assets(self) -> Mapping[str, Any]:
        assets = self.raw.get("assets", {})
        return assets if isinstance(assets, Mapping) else {}


@dataclass(frozen=True, slots=True)
class CdseS3SafeLocation:
    """The exact S3 bucket and directory prefix for an expanded SAFE."""

    bucket: str
    prefix: str
    href: str
    source: str


@dataclass(frozen=True, slots=True)
class CdseSafeObject:
    """One file in an expanded SAFE prefix."""

    bucket: str
    key: str
    relative_path: str
    size_bytes: int
    etag: str | None
    last_modified: Any | None
    checksum_algorithms: tuple[str, ...]
    raw: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class CdseSafeInventory:
    """A completely paginated, path-validated expanded SAFE inventory."""

    location: CdseS3SafeLocation
    objects: tuple[CdseSafeObject, ...]
    page_count: int

    @property
    def total_size_bytes(self) -> int:
        return sum(obj.size_bytes for obj in self.objects)


class CdseStacClient:
    """Synchronous, dependency-injected client for the public CDSE STAC search.

    ``search_all`` always runs one independent search per supported collection.
    Pagination follows each advertised ``rel=next`` link: its href, method, body,
    and embedded continuation token are sent exactly as supplied by CDSE.
    """

    def __init__(
        self,
        http_client: _HttpClient,
        *,
        search_url: str = CDSE_STAC_SEARCH_URL,
        timeout_seconds: float = 60.0,
        max_attempts: int = 4,
        backoff_seconds: float = 0.5,
        max_pages: int = 10_000,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least one")
        if max_pages < 1:
            raise ValueError("max_pages must be at least one")
        if timeout_seconds <= 0 or backoff_seconds < 0:
            raise ValueError("timeout_seconds must be positive and backoff_seconds non-negative")
        self._http_client = http_client
        self._search_url = search_url
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff_seconds = backoff_seconds
        self._max_pages = max_pages
        self._sleep = sleep

    def search_all(self, search_body: Mapping[str, Any]) -> tuple[CdseStacItem, ...]:
        """Search S1 GRD and S2 L2A independently and concatenate their Items."""

        items: list[CdseStacItem] = []
        for collection in CDSE_SENTINEL_COLLECTIONS:
            items.extend(self.search_collection(collection, search_body))
        return tuple(items)

    def search_collection(
        self,
        collection: str,
        search_body: Mapping[str, Any],
    ) -> tuple[CdseStacItem, ...]:
        """Run a fully paginated search for one supported CDSE collection."""

        if collection not in CDSE_SENTINEL_COLLECTIONS:
            raise ValueError(f"unsupported CDSE collection: {collection}")
        if not isinstance(search_body, Mapping):
            raise TypeError("search_body must be a mapping")

        first_body = copy.deepcopy(dict(search_body))
        first_body["collections"] = [collection]
        request_method = "POST"
        request_url = self._search_url
        request_body: Any = first_body
        request_headers: Mapping[str, str] | None = None
        seen_next_requests: set[str] = set()
        discovered: list[CdseStacItem] = []

        for _page_number in range(1, self._max_pages + 1):
            response = self._request_with_retry(
                request_method,
                request_url,
                json_body=request_body,
                headers=request_headers,
            )
            page = _response_json_mapping(response)
            raw_features = page.get("features")
            if not isinstance(raw_features, list):
                raise CdseProtocolError("STAC search response is missing a features list")
            for raw_feature in raw_features:
                discovered.append(_parse_stac_item(raw_feature, expected_collection=collection))

            next_link = _single_next_link(page.get("links", []))
            if next_link is None:
                return tuple(discovered)
            request_method, request_url, request_body, request_headers = _next_request(
                next_link,
                current_url=request_url,
            )
            signature = _pagination_signature(request_method, request_url, request_body)
            if signature in seen_next_requests:
                raise CdseProtocolError("STAC pagination repeated the same next request")
            seen_next_requests.add(signature)

        raise CdseProtocolError(f"STAC pagination exceeded the {self._max_pages}-page limit")

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = _MISSING,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        kwargs: dict[str, Any] = {"timeout": self._timeout_seconds}
        if json_body is not _MISSING:
            kwargs["json"] = json_body
        if headers is not None:
            kwargs["headers"] = dict(headers)

        last_transport_error: httpx.TransportError | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._http_client.request(method, url, **kwargs)
            except httpx.TransportError as exc:
                last_transport_error = exc
                if attempt == self._max_attempts:
                    break
                self._sleep(self._retry_delay(attempt, None))
                continue

            if _retryable_http_status(response.status_code):
                if attempt == self._max_attempts:
                    raise CdseRequestError(
                        f"CDSE request failed with retryable status {response.status_code} "
                        f"after {attempt} attempts"
                    )
                self._sleep(self._retry_delay(attempt, response.headers.get("Retry-After")))
                continue
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise CdseRequestError(
                    f"CDSE request failed with status {response.status_code}"
                ) from exc
            return response

        assert last_transport_error is not None
        raise CdseRequestError(
            f"CDSE request failed after {self._max_attempts} transport attempts"
        ) from last_transport_error

    def _retry_delay(self, attempt: int, retry_after: str | None) -> float:
        parsed = _retry_after_seconds(retry_after)
        if parsed is not None:
            return parsed
        return self._backoff_seconds * (2 ** (attempt - 1))


class CdseS3InventoryClient:
    """Build exact expanded SAFE inventories using paginated ``ListObjectsV2``."""

    def __init__(
        self,
        s3_client: _S3Client,
        *,
        max_pages: int = 10_000,
        max_attempts: int = 4,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_pages < 1 or max_attempts < 1:
            raise ValueError("max_pages and max_attempts must be at least one")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must be non-negative")
        self._s3_client = s3_client
        self._max_pages = max_pages
        self._max_attempts = max_attempts
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep

    def inventory_for_item(self, item: CdseStacItem) -> CdseSafeInventory:
        return self.list_safe(resolve_s3_safe_location(item))

    def list_safe(self, location: CdseS3SafeLocation) -> CdseSafeInventory:
        """List every file below ``location``, rejecting ambiguous partial results."""

        _validate_safe_prefix(location.bucket, location.prefix)
        continuation_token: str | None = None
        seen_tokens: set[str] = set()
        seen_paths: dict[str, str] = {}
        objects: list[CdseSafeObject] = []

        for page_count in range(1, self._max_pages + 1):
            request: dict[str, Any] = {
                "Bucket": location.bucket,
                "Prefix": location.prefix,
            }
            if continuation_token is not None:
                request["ContinuationToken"] = continuation_token
            page = self._list_page_with_retry(request)
            _validate_listing_echo(page, location)

            contents = page.get("Contents", [])
            if not isinstance(contents, list):
                raise IncompleteCdseListingError("S3 listing Contents is not a list")
            key_count = page.get("KeyCount")
            if key_count is not None and (
                not _is_non_negative_int(key_count) or key_count != len(contents)
            ):
                raise IncompleteCdseListingError(
                    "S3 listing KeyCount does not match the returned Contents"
                )

            for raw_object in contents:
                parsed = _parse_safe_object(raw_object, location)
                if parsed is None:  # zero-byte directory marker
                    continue
                portable_key = parsed.relative_path.casefold()
                previous = seen_paths.get(portable_key)
                if previous is not None:
                    raise IncompleteCdseListingError(
                        "S3 listing contains duplicate or case-colliding relative paths: "
                        f"{previous!r} and {parsed.relative_path!r}"
                    )
                seen_paths[portable_key] = parsed.relative_path
                objects.append(parsed)

            truncated = page.get("IsTruncated")
            if not isinstance(truncated, bool):
                raise IncompleteCdseListingError("S3 listing omitted boolean IsTruncated")
            if not truncated:
                if not objects:
                    raise IncompleteCdseListingError("S3 SAFE prefix contained no files")
                return CdseSafeInventory(
                    location=location,
                    objects=tuple(objects),
                    page_count=page_count,
                )

            next_token = page.get("NextContinuationToken")
            if not isinstance(next_token, str) or not next_token:
                raise IncompleteCdseListingError(
                    "truncated S3 listing omitted NextContinuationToken"
                )
            if next_token in seen_tokens:
                raise IncompleteCdseListingError("S3 listing repeated a continuation token")
            seen_tokens.add(next_token)
            continuation_token = next_token

        raise IncompleteCdseListingError(f"S3 listing exceeded the {self._max_pages}-page limit")

    def _list_page_with_retry(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._s3_client.list_objects_v2(**dict(request))
            except Exception as exc:  # boto clients expose several unrelated exception classes
                if attempt == self._max_attempts or not _retryable_s3_error(exc):
                    raise CdseRequestError("CDSE S3 listing failed") from exc
                self._sleep(self._backoff_seconds * (2 ** (attempt - 1)))
                continue
            if not isinstance(response, Mapping):
                raise CdseProtocolError("S3 list_objects_v2 response is not a mapping")
            return response
        raise AssertionError("unreachable")


def resolve_s3_safe_location(item: CdseStacItem) -> CdseS3SafeLocation:
    """Resolve one SAFE prefix, preferring an advertised S3 enclosure.

    Older CDSE Items can omit ``rel=enclosure``.  In that case the common SAFE
    prefix is derived from the Item's S3 asset hrefs.  Multiple distinct prefixes
    are rejected rather than guessed.
    """

    enclosure_candidates: list[CdseS3SafeLocation] = []
    for link in item.enclosure_links:
        href = link.get("href") if isinstance(link, Mapping) else None
        if isinstance(href, str) and urlparse(href).scheme.lower() == "s3":
            enclosure_candidates.append(_location_from_s3_href(href, source="enclosure"))
    if enclosure_candidates:
        return _one_location(enclosure_candidates)

    asset_candidates: list[CdseS3SafeLocation] = []
    for asset in item.assets.values():
        if not isinstance(asset, Mapping):
            continue
        hrefs: list[Any] = [asset.get("href")]
        alternates = asset.get("alternate")
        if isinstance(alternates, Mapping):
            hrefs.extend(
                alternate.get("href")
                for alternate in alternates.values()
                if isinstance(alternate, Mapping)
            )
        for href in hrefs:
            if isinstance(href, str) and urlparse(href).scheme.lower() == "s3":
                asset_candidates.append(_location_from_s3_href(href, source="asset"))
    if not asset_candidates:
        raise CdseSafeLocationError(
            f"STAC Item {item.item_id!r} has no S3 SAFE enclosure or asset href"
        )
    return _one_location(asset_candidates)


def _parse_stac_item(raw_item: Any, *, expected_collection: str) -> CdseStacItem:
    if not isinstance(raw_item, Mapping):
        raise CdseProtocolError("STAC features must be objects")
    item_id = raw_item.get("id")
    collection = raw_item.get("collection")
    if not isinstance(item_id, str) or not item_id:
        raise CdseProtocolError("STAC Item is missing a non-empty id")
    if collection != expected_collection:
        raise CdseProtocolError(
            f"STAC Item {item_id!r} belongs to {collection!r}, expected {expected_collection!r}"
        )
    raw_copy = copy.deepcopy(dict(raw_item))
    links = raw_copy.get("links", [])
    if not isinstance(links, list):
        raise CdseProtocolError(f"STAC Item {item_id!r} links is not a list")
    enclosures = tuple(
        link for link in links if isinstance(link, Mapping) and link.get("rel") == "enclosure"
    )
    return CdseStacItem(
        item_id=item_id,
        collection=expected_collection,
        raw=raw_copy,
        enclosure_links=enclosures,
    )


def _response_json_mapping(response: httpx.Response) -> Mapping[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise CdseProtocolError("CDSE returned invalid JSON") from exc
    if not isinstance(payload, Mapping):
        raise CdseProtocolError("CDSE JSON response is not an object")
    return payload


def _single_next_link(raw_links: Any) -> Mapping[str, Any] | None:
    if raw_links is None:
        return None
    if not isinstance(raw_links, list):
        raise CdseProtocolError("STAC response links is not a list")
    next_links = [
        link for link in raw_links if isinstance(link, Mapping) and link.get("rel") == "next"
    ]
    if len(next_links) > 1:
        raise CdseProtocolError("STAC response advertised multiple next links")
    return next_links[0] if next_links else None


def _next_request(
    link: Mapping[str, Any],
    *,
    current_url: str,
) -> tuple[str, str, Any, Mapping[str, str] | None]:
    href = link.get("href")
    if not isinstance(href, str) or not href:
        raise CdseProtocolError("STAC next link is missing href")
    method = link.get("method", "GET")
    if not isinstance(method, str) or not method:
        raise CdseProtocolError("STAC next link method is invalid")
    body = copy.deepcopy(link["body"]) if "body" in link else _MISSING
    raw_headers = link.get("headers")
    headers: Mapping[str, str] | None = None
    if raw_headers is not None:
        if not isinstance(raw_headers, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in raw_headers.items()
        ):
            raise CdseProtocolError("STAC next link headers are invalid")
        headers = dict(raw_headers)
    return method, urljoin(current_url, href), body, headers


def _pagination_signature(method: str, url: str, body: Any) -> str:
    if body is _MISSING:
        encoded_body = "<missing>"
    else:
        try:
            encoded_body = json.dumps(body, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise CdseProtocolError("STAC next link body is not valid JSON") from exc
    return f"{method}\n{url}\n{encoded_body}"


def _retryable_http_status(status_code: int) -> bool:
    return status_code in _RETRYABLE_HTTP_STATUSES or 500 <= status_code <= 599


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            seconds = (retry_at - datetime.now(UTC)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def _location_from_s3_href(href: str, *, source: str) -> CdseS3SafeLocation:
    parsed = urlparse(href)
    if (
        parsed.scheme.lower() != "s3"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        raise CdseSafeLocationError(f"invalid S3 href: {href!r}")
    raw_key = parsed.path.lstrip("/")
    parts = raw_key.split("/")
    safe_index = next(
        (index for index, part in enumerate(parts) if part.upper().endswith(".SAFE")),
        None,
    )
    if safe_index is None:
        raise CdseSafeLocationError(f"S3 href has no SAFE path component: {href!r}")
    prefix = "/".join(parts[: safe_index + 1]) + "/"
    _validate_safe_prefix(parsed.netloc, prefix)
    normalized_href = f"s3://{parsed.netloc}/{prefix}"
    return CdseS3SafeLocation(
        bucket=parsed.netloc,
        prefix=prefix,
        href=normalized_href,
        source=source,
    )


def _one_location(candidates: Sequence[CdseS3SafeLocation]) -> CdseS3SafeLocation:
    unique = {(candidate.bucket, candidate.prefix): candidate for candidate in candidates}
    if len(unique) != 1:
        choices = ", ".join(f"s3://{bucket}/{prefix}" for bucket, prefix in sorted(unique))
        raise CdseSafeLocationError(f"STAC Item identifies multiple SAFE prefixes: {choices}")
    return next(iter(unique.values()))


def _validate_safe_prefix(bucket: str, prefix: str) -> None:
    if not bucket or "/" in bucket or "\\" in bucket or any(ord(char) < 32 for char in bucket):
        raise CdseSafeLocationError("unsafe S3 bucket name")
    if not prefix.endswith(".SAFE/"):
        raise CdseSafeLocationError("S3 inventory prefix must end with .SAFE/")
    _validate_relative_key(prefix[:-1], label="S3 SAFE prefix")


def _validate_listing_echo(
    page: Mapping[str, Any],
    location: CdseS3SafeLocation,
) -> None:
    name = page.get("Name")
    if name is not None and name != location.bucket:
        raise IncompleteCdseListingError("S3 listing echoed a different bucket name")
    prefix = page.get("Prefix")
    if prefix is not None and prefix != location.prefix:
        raise IncompleteCdseListingError("S3 listing echoed a different prefix")


def _parse_safe_object(
    raw_object: Any,
    location: CdseS3SafeLocation,
) -> CdseSafeObject | None:
    if not isinstance(raw_object, Mapping):
        raise IncompleteCdseListingError("S3 Contents entry is not a mapping")
    key = raw_object.get("Key")
    size = raw_object.get("Size")
    if not isinstance(key, str) or not key:
        raise IncompleteCdseListingError("S3 Contents entry is missing Key")
    if not _is_non_negative_int(size):
        raise IncompleteCdseListingError(f"S3 object {key!r} has invalid Size")
    if not key.startswith(location.prefix):
        raise UnsafeCdseKeyError(f"S3 listing returned key outside requested SAFE prefix: {key!r}")
    relative = key[len(location.prefix) :]
    if not relative or relative.endswith("/"):
        if size == 0:
            return None
        raise UnsafeCdseKeyError(f"non-empty S3 directory marker is unsafe: {key!r}")
    _validate_relative_key(relative, label="S3 object key")

    checksum_algorithms = raw_object.get("ChecksumAlgorithm", ())
    if checksum_algorithms is None:
        checksum_algorithms = ()
    if not isinstance(checksum_algorithms, (list, tuple)) or not all(
        isinstance(algorithm, str) for algorithm in checksum_algorithms
    ):
        raise IncompleteCdseListingError(f"S3 object {key!r} has invalid ChecksumAlgorithm")
    etag = raw_object.get("ETag")
    if etag is not None and not isinstance(etag, str):
        raise IncompleteCdseListingError(f"S3 object {key!r} has invalid ETag")
    return CdseSafeObject(
        bucket=location.bucket,
        key=key,
        relative_path=relative,
        size_bytes=size,
        etag=etag,
        last_modified=raw_object.get("LastModified"),
        checksum_algorithms=tuple(checksum_algorithms),
        raw=copy.deepcopy(dict(raw_object)),
    )


def _validate_relative_key(value: str, *, label: str) -> None:
    if (
        not value
        or value.startswith("/")
        or "\\" in value
        or "\x00" in value
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise UnsafeCdseKeyError(f"{label} is not a safe POSIX-relative path: {value!r}")
    raw_parts = value.split("/")
    path = PurePosixPath(value)
    if any(part in {"", ".", ".."} for part in raw_parts) or any(
        part in {".", ".."} for part in path.parts
    ):
        raise UnsafeCdseKeyError(f"{label} contains unsafe path segments: {value!r}")


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _retryable_s3_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, Mapping):
        metadata = response.get("ResponseMetadata")
        if isinstance(metadata, Mapping):
            status = metadata.get("HTTPStatusCode")
            if isinstance(status, int) and (status == 429 or 500 <= status <= 599):
                return True
        error = response.get("Error")
        if isinstance(error, Mapping) and error.get("Code") in {
            "InternalError",
            "RequestTimeout",
            "ServiceUnavailable",
            "SlowDown",
            "Throttling",
        }:
            return True
    return type(exc).__name__ in {
        "ConnectTimeoutError",
        "ConnectionClosedError",
        "EndpointConnectionError",
        "ReadTimeoutError",
    }
