# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local transfer, adoption, verification, and pruning for Sentinel SAFE data."""

from __future__ import annotations

import inspect
import os
import shutil
import stat
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Protocol

from .cdse import _retryable_s3_error
from .state import (
    StateError,
    StateStore,
    asset_identity,
    atomic_publish_directory,
    atomic_write_json,
    canonical_json_sha256,
    fsync_directory,
    product_key,
    read_json,
    revision_key,
    safe_relative_path,
    sha256_file,
)

PRUNE_CONFIRMATION = "COLLECTION_ID"
DEFAULT_HEADROOM_BYTES = 5 * 1024**3
DEFAULT_HEADROOM_FRACTION = 0.05
DEFAULT_HEADROOM_INODES = 1024
MAX_SAFE_FILES = 1_000_000


class SentinelOperationError(RuntimeError):
    """A managed Sentinel operation could not complete safely."""


class CapacityError(SentinelOperationError):
    """The destination lacks the required byte or inode headroom."""


class TransferError(SentinelOperationError):
    """A resumable object transfer failed validation."""


class Fetch(Protocol):
    def __call__(self, item: Any, *, offset: int, validator: str | None) -> Any: ...


@dataclass(frozen=True, slots=True)
class TransferResponse:
    """Provider-neutral response returned by a ``sync`` fetch callback.

    ``body`` may be bytes, a binary stream, an iterable of byte chunks, an
    HTTPX-like response with ``iter_bytes()``, or a boto-style StreamingBody.
    ``start_offset`` must describe the bytes in ``body``; returning zero for a
    resume request deliberately restarts the managed part file.
    """

    body: Any
    start_offset: int
    validator: str | None = None
    total_size: int | None = None


@dataclass(frozen=True, slots=True)
class CapacityStatus:
    required_bytes: int
    free_bytes: int
    required_headroom_bytes: int
    required_inodes: int
    free_inodes: int | None


@dataclass(frozen=True, slots=True)
class _Object:
    raw: Any
    key: str
    relative_path: str
    size_bytes: int
    validator: str | None
    expected_sha256: str | None


@dataclass(frozen=True, slots=True)
class _Product:
    raw: Any
    collection: str
    provider_item_id: str
    asset_key: str
    acquisition_start: str
    acquisition_end: str
    safe_name: str
    inventory_hash: str
    objects: tuple[_Object, ...]
    catalog: dict[str, Any]
    external_path: Path | None
    protected: bool
    group_id: str | None

    @property
    def base_key(self) -> str:
        return product_key(self.collection, self.provider_item_id)

    @property
    def revision_key(self) -> str:
        return revision_key(self.collection, self.provider_item_id, self.inventory_hash)

    @property
    def source_identity(self) -> str:
        return asset_identity(self.collection, self.provider_item_id, self.asset_key)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _operation_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex


def _field(value: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(value, Mapping) and name in value:
            return value[name]
        if hasattr(value, name):
            return getattr(value, name)
    return default


def _sequence(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, Mapping):
        return tuple(value.values())
    if isinstance(value, (str, bytes, bytearray)):
        return ()
    try:
        return tuple(value)
    except TypeError:
        return ()


def _selected_candidates(plan: Any) -> tuple[tuple[Any, str | None], ...]:
    groups = _sequence(_field(plan, "selected_groups", "groups"))
    if groups:
        result: list[tuple[Any, str | None]] = []
        for group in groups:
            raw_group_id = _field(group, "group_id")
            group_id = raw_group_id if isinstance(raw_group_id, str) and raw_group_id else None
            result.extend(
                (item, group_id)
                for item in _sequence(_field(group, "selected_items", "items", "products"))
            )
        return tuple(result)
    direct = _field(plan, "selected_items", "selected_products", "products")
    if direct is not None:
        return tuple((item, None) for item in _sequence(direct))
    if isinstance(plan, (list, tuple)):
        return tuple((item, None) for item in plan)
    return ()


def _raw_stac(item: Any) -> Mapping[str, Any]:
    raw = _field(item, "raw", default=None)
    if isinstance(raw, Mapping) and raw:
        return raw
    properties = _field(item, "properties", default={})
    if isinstance(properties, Mapping) and isinstance(properties.get("stac"), Mapping):
        return properties["stac"]
    return {}


def _safe_name(item: Any, inventory: Any, provider_item_id: str) -> str:
    explicit = _field(
        item,
        "safe_name",
        "native_name",
        "product_name",
        "name",
        "title",
    )
    if isinstance(explicit, str) and explicit:
        return explicit if explicit.casefold().endswith(".safe") else f"{explicit}.SAFE"
    location = _field(inventory, "location")
    prefix = _field(location, "prefix")
    if isinstance(prefix, str):
        for part in reversed(PurePosixPath(prefix.rstrip("/")).parts):
            if part.casefold().endswith(".safe"):
                return part
    return (
        provider_item_id
        if provider_item_id.casefold().endswith(".safe")
        else (f"{provider_item_id}.SAFE")
    )


def _parse_timestamp(value: Any, *, label: str) -> str:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise SentinelOperationError(f"Sentinel Item has an invalid {label}") from exc
    else:
        raise SentinelOperationError(f"Sentinel Item is missing {label}")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _timestamps(item: Any) -> tuple[str, str]:
    raw = _raw_stac(item)
    properties = raw.get("properties") if isinstance(raw.get("properties"), Mapping) else {}
    start = _field(
        item,
        "acquired_at",
        "acquisition_start",
        "datetime",
        "start_datetime",
    )
    start = start or properties.get("datetime") or properties.get("start_datetime")
    end = _field(item, "acquisition_end", "end_datetime")
    end = end or properties.get("end_datetime") or start
    return (
        _parse_timestamp(start, label="acquisition start"),
        _parse_timestamp(end, label="acquisition end"),
    )


def _expected_sha256(value: Any) -> str | None:
    direct = _field(value, "sha256", "checksum_sha256")
    if isinstance(direct, str) and len(direct) == 64:
        return direct.casefold()
    checksums = _field(value, "checksums", default={})
    if isinstance(checksums, Mapping):
        candidate = checksums.get("sha256") or checksums.get("SHA256")
        if isinstance(candidate, str) and len(candidate) == 64:
            return candidate.casefold()
    checksum = _field(value, "checksum")
    algorithm = _field(value, "checksum_algorithm")
    if (
        isinstance(checksum, str)
        and isinstance(algorithm, str)
        and algorithm.casefold().replace("-", "") == "sha256"
        and len(checksum) == 64
    ):
        return checksum.casefold()
    return None


def _normalize_object(value: Any) -> _Object:
    relative = _field(value, "relative_path", "path", "name")
    if not isinstance(relative, str):
        raise SentinelOperationError("Sentinel SAFE object is missing a relative path")
    relative = safe_relative_path(relative).as_posix()
    size = _field(value, "size_bytes", "bytes", "size", "content_length")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise SentinelOperationError(f"Sentinel SAFE object has invalid size: {relative}")
    key = _field(value, "asset_key", "key", default=relative)
    if not isinstance(key, str) or not key:
        key = relative
    validator = _field(value, "validator", "etag", "version_id")
    metadata = _field(value, "metadata", default={})
    if validator is None and isinstance(metadata, Mapping):
        validator = metadata.get("etag") or metadata.get("version_id")
    if validator is not None and not isinstance(validator, str):
        raise SentinelOperationError(f"Sentinel SAFE object has invalid validator: {relative}")
    return _Object(
        raw=value,
        key=key,
        relative_path=relative,
        size_bytes=size,
        validator=validator,
        expected_sha256=_expected_sha256(value),
    )


def _catalog_fields(item: Any) -> dict[str, Any]:
    raw = _raw_stac(item)
    properties = raw.get("properties") if isinstance(raw.get("properties"), Mapping) else {}
    geometry = _field(item, "geometry", "footprint") or raw.get("geometry")
    allowed_property_names = (
        "platform",
        "constellation",
        "instruments",
        "product:type",
        "sar:instrument_mode",
        "sar:polarizations",
        "sat:orbit_state",
        "sat:relative_orbit",
        "eo:cloud_cover",
        "s2:mgrs_tile",
        "s1:datatake_id",
    )
    metadata = {
        name: properties[name]
        for name in allowed_property_names
        if name in properties and isinstance(properties[name], (str, int, float, bool, list, tuple))
    }
    return {"geometry": geometry if isinstance(geometry, Mapping) else None, "metadata": metadata}


def _normalize_product(candidate: Any, group_id: str | None = None) -> _Product:
    item = _field(candidate, "item", "stac_item", "discovery_item", default=candidate)
    inventory = _field(candidate, "inventory", "safe_inventory")
    if inventory is None:
        inventory = _field(item, "inventory", "safe_inventory")
    raw_objects = _field(inventory, "objects") if inventory is not None else None
    if raw_objects is None:
        raw_objects = _field(candidate, "assets", "objects", "selected_objects")
    if raw_objects is None:
        raw_objects = _field(item, "assets", "objects")
    objects = tuple(_normalize_object(value) for value in _sequence(raw_objects))
    provider_item_id = _field(candidate, "provider_item_id", "item_id", "id")
    provider_item_id = provider_item_id or _field(item, "provider_item_id", "item_id", "id")
    collection = _field(candidate, "provider_collection", "collection")
    collection = collection or _field(item, "provider_collection", "collection")
    if not isinstance(provider_item_id, str) or not provider_item_id:
        raise SentinelOperationError("planned Sentinel product is missing provider_item_id")
    if not isinstance(collection, str) or not collection:
        raise SentinelOperationError("planned Sentinel product is missing provider collection")
    inventory_hash = _field(candidate, "inventory_hash", "inventory_sha256")
    properties = _field(candidate, "properties", default={})
    if not isinstance(properties, Mapping) or not properties:
        properties = _field(item, "properties", default={})
    if not isinstance(inventory_hash, str) and isinstance(properties, Mapping):
        inventory_hash = properties.get("inventory_sha256")
    if not isinstance(inventory_hash, str) or len(inventory_hash) < 16:
        inventory_hash = canonical_json_sha256(
            [
                {
                    "path": obj.relative_path,
                    "bytes": obj.size_bytes,
                    "validator": obj.validator,
                }
                for obj in objects
            ]
        )
    asset_key = _field(candidate, "asset_key", default=None)
    if asset_key is None and len(objects) == 1:
        asset_key = objects[0].key
    if asset_key is None:
        asset_key = "safe"
    if not isinstance(asset_key, str) or not asset_key:
        asset_key = "safe"
    external = _field(candidate, "safe_path", "local_path", "external_path")
    acquisition_start, acquisition_end = _timestamps(item)
    return _Product(
        raw=item,
        collection=collection,
        provider_item_id=provider_item_id,
        asset_key=asset_key,
        acquisition_start=acquisition_start,
        acquisition_end=acquisition_end,
        safe_name=_safe_name(item, inventory, provider_item_id),
        inventory_hash=inventory_hash.casefold(),
        objects=objects,
        catalog=_catalog_fields(item),
        external_path=(
            Path(external).expanduser() if isinstance(external, (str, os.PathLike)) else None
        ),
        protected=bool(_field(candidate, "protected", default=False)),
        group_id=group_id,
    )


def _normalize_plan(plan: Any) -> tuple[_Product, ...]:
    products = tuple(
        _normalize_product(candidate, group_id)
        for candidate, group_id in _selected_candidates(plan)
    )
    revisions = [product.revision_key for product in products]
    if len(revisions) != len(set(revisions)):
        raise SentinelOperationError("Sentinel plan contains duplicate product revisions")
    return products


def check_capacity(
    destination: str | Path,
    required_bytes: int,
    *,
    required_inodes: int = 0,
    minimum_headroom_bytes: int = DEFAULT_HEADROOM_BYTES,
    minimum_headroom_fraction: float = DEFAULT_HEADROOM_FRACTION,
    minimum_headroom_inodes: int = DEFAULT_HEADROOM_INODES,
) -> CapacityStatus:
    if min(required_bytes, required_inodes, minimum_headroom_bytes, minimum_headroom_inodes) < 0:
        raise ValueError("Sentinel capacity requirements must be non-negative")
    if not 0 <= minimum_headroom_fraction < 1:
        raise ValueError("minimum_headroom_fraction must be between zero and one")
    usage = shutil.disk_usage(destination)
    headroom = max(minimum_headroom_bytes, int(usage.total * minimum_headroom_fraction))
    if usage.free - required_bytes < headroom:
        raise CapacityError(
            "Sentinel destination lacks transfer capacity plus configured free-space headroom"
        )
    values = os.statvfs(destination)
    free_inodes = int(values.f_favail) if values.f_files else None
    if free_inodes is not None and free_inodes - required_inodes < minimum_headroom_inodes:
        raise CapacityError("Sentinel destination lacks configured inode headroom")
    return CapacityStatus(
        required_bytes=required_bytes,
        free_bytes=usage.free,
        required_headroom_bytes=headroom,
        required_inodes=required_inodes,
        free_inodes=free_inodes,
    )


def _chunks(body: Any) -> Iterator[bytes]:
    if isinstance(body, (bytes, bytearray, memoryview)):
        yield bytes(body)
        return
    if hasattr(body, "iter_bytes"):
        iterator = body.iter_bytes()
    elif hasattr(body, "iter_chunks"):
        iterator = body.iter_chunks()
    elif hasattr(body, "read"):
        stream: BinaryIO = body
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                return
            if not isinstance(block, (bytes, bytearray, memoryview)):
                raise TransferError("Sentinel provider stream returned a non-byte chunk")
            yield bytes(block)
        return
    else:
        iterator = iter(body)
    for block in iterator:
        if not isinstance(block, (bytes, bytearray, memoryview)):
            raise TransferError("Sentinel provider stream returned a non-byte chunk")
        if block:
            yield bytes(block)


def _response(value: Any, *, requested_offset: int, expected_size: int) -> TransferResponse:
    if isinstance(value, TransferResponse):
        return value
    if isinstance(value, Mapping) and "Body" in value:
        headers = value.get("ResponseMetadata", {}).get("HTTPHeaders", {})
        content_range = headers.get("content-range") if isinstance(headers, Mapping) else None
        start = requested_offset
        if isinstance(content_range, str) and content_range.startswith("bytes "):
            try:
                start = int(content_range[6:].split("-", 1)[0])
            except ValueError as exc:
                raise TransferError("Sentinel provider returned an invalid Content-Range") from exc
        return TransferResponse(
            body=value["Body"],
            start_offset=start,
            validator=value.get("ETag") or value.get("VersionId"),
            total_size=expected_size,
        )
    headers = getattr(value, "headers", {})
    start = requested_offset
    content_range = headers.get("Content-Range") if isinstance(headers, Mapping) else None
    if isinstance(content_range, str) and content_range.startswith("bytes "):
        try:
            start = int(content_range[6:].split("-", 1)[0])
        except ValueError as exc:
            raise TransferError("Sentinel provider returned an invalid Content-Range") from exc
    validator = None
    if isinstance(headers, Mapping):
        validator = headers.get("ETag") or headers.get("Last-Modified")
    return TransferResponse(
        value,
        start_offset=start,
        validator=validator,
        total_size=expected_size,
    )


def _invoke_fetch(fetch: Fetch, obj: _Object, offset: int) -> Any:
    # The documented callback is keyword-based.  A positional fallback keeps a
    # small adapter convenient without importing the provider implementation.
    try:
        signature = inspect.signature(fetch)
    except (TypeError, ValueError):
        signature = None
    if signature is not None and not any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        names = signature.parameters
        if "offset" not in names or "validator" not in names:
            return fetch(obj.raw, offset, obj.validator)  # type: ignore[call-arg]
    return fetch(obj.raw, offset=offset, validator=obj.validator)


def transfer_object(
    destination: Path,
    obj: _Object,
    fetch: Fetch,
    *,
    max_attempts: int = 1,
) -> dict[str, Any]:
    """Resume one managed object and atomically publish it inside staging."""

    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.is_symlink():
        raise TransferError("Sentinel object destination may not be a symbolic link")
    if destination.is_file():
        if destination.stat().st_size != obj.size_bytes:
            raise TransferError("completed Sentinel object has an unexpected size")
        digest = sha256_file(destination)
        if obj.expected_sha256 and digest != obj.expected_sha256:
            raise TransferError("completed Sentinel object failed its expected SHA256")
        return {
            "path": obj.relative_path,
            "bytes": obj.size_bytes,
            "sha256": digest,
            "validator": obj.validator,
            "resumed_from": obj.size_bytes,
        }

    part = destination.with_name(destination.name + ".part")
    metadata_path = destination.with_name(destination.name + ".part.json")
    fingerprint = canonical_json_sha256(
        {"path": obj.relative_path, "bytes": obj.size_bytes, "validator": obj.validator}
    )
    restart = False
    if part.exists() or metadata_path.exists():
        if part.is_symlink() or metadata_path.is_symlink():
            raise TransferError("Sentinel transfer state may not be a symbolic link")
        try:
            metadata = read_json(metadata_path)
        except StateError:
            metadata = {}
        size = part.stat().st_size if part.is_file() else -1
        restart = metadata.get("fingerprint") != fingerprint or not 0 <= size <= obj.size_bytes
        if restart:
            part.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
    if not part.exists():
        with part.open("xb") as stream:
            os.chmod(part, 0o600)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_write_json(metadata_path, {"fingerprint": fingerprint})
        fsync_directory(part.parent)
    attempt = 0
    while part.stat().st_size < obj.size_bytes:
        attempt += 1
        offset = part.stat().st_size
        response = _response(
            _invoke_fetch(fetch, obj, offset),
            requested_offset=offset,
            expected_size=obj.size_bytes,
        )
        if response.start_offset not in {0, offset}:
            raise TransferError("Sentinel provider resumed from an unexpected byte offset")
        if response.total_size is not None and response.total_size != obj.size_bytes:
            raise TransferError("Sentinel provider object size changed during transfer")
        if obj.validator and response.validator and response.validator != obj.validator:
            raise TransferError("Sentinel provider object validator changed during transfer")
        if response.start_offset == 0 and offset:
            offset = 0
            mode = "wb"
        else:
            mode = "ab"
        written = offset
        stream_error: Exception | None = None
        with part.open(mode) as stream:
            try:
                for block in _chunks(response.body):
                    written += len(block)
                    if written > obj.size_bytes:
                        raise TransferError("Sentinel provider exceeded the planned object size")
                    stream.write(block)
            except Exception as exc:  # stream failures occur after GetObject succeeds
                stream_error = exc
            finally:
                stream.flush()
                os.fsync(stream.fileno())
                close = getattr(response.body, "close", None)
                if callable(close):
                    close()
        if stream_error is not None:
            retryable = isinstance(stream_error, OSError) or _retryable_s3_error(stream_error)
            if attempt >= max_attempts or not retryable:
                raise stream_error
            continue
    offset = part.stat().st_size
    if part.stat().st_size != obj.size_bytes:
        raise TransferError("Sentinel object transfer ended before the planned byte count")
    digest = sha256_file(part)
    if obj.expected_sha256 and digest != obj.expected_sha256:
        raise TransferError("Sentinel object failed its expected SHA256")
    os.replace(part, destination)
    os.chmod(destination, 0o600)
    metadata_path.unlink(missing_ok=True)
    fsync_directory(destination.parent)
    return {
        "path": obj.relative_path,
        "bytes": obj.size_bytes,
        "sha256": digest,
        "validator": obj.validator,
        "resumed_from": offset,
    }


def _inventory_tree(path: Path, *, full: bool) -> tuple[list[dict[str, Any]], int, str]:
    if path.is_symlink() or not path.is_dir() or path.suffix.casefold() != ".safe":
        raise SentinelOperationError("Sentinel product must be a regular .SAFE directory")
    files: list[dict[str, Any]] = []
    total = 0
    for item in sorted(path.rglob("*")):
        if item.is_symlink():
            raise SentinelOperationError("Sentinel SAFE may not contain symbolic links")
        mode = item.stat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise SentinelOperationError("Sentinel SAFE may contain only regular files")
        if len(files) >= MAX_SAFE_FILES:
            raise SentinelOperationError("Sentinel SAFE exceeds the managed file-count limit")
        relative = item.relative_to(path).as_posix()
        size = item.stat().st_size
        entry = {"path": relative, "bytes": size}
        if full:
            entry["sha256"] = sha256_file(item)
        files.append(entry)
        total += size
    if not files:
        raise SentinelOperationError("Sentinel SAFE contains no regular files")
    digest = canonical_json_sha256(files)
    return files, total, digest


def _receipt_for(
    product: _Product,
    *,
    storage_kind: str,
    relative_path: str | None,
    external_path: str | None,
    files: list[dict[str, Any]],
    total_bytes: int,
    tree_sha256: str,
    status: str,
) -> dict[str, Any]:
    return {
        "product_key": product.revision_key,
        "base_product_key": product.base_key,
        "source_identity": product.source_identity,
        "provider_collection": product.collection,
        "provider_item_id": product.provider_item_id,
        "group_id": product.group_id or product.revision_key,
        "asset_key": product.asset_key,
        "assets": [
            {
                "asset_key": obj.key,
                "source_identity": asset_identity(
                    product.collection,
                    product.provider_item_id,
                    obj.key,
                ),
                "relative_path": obj.relative_path,
                "bytes": obj.size_bytes,
                "validator": obj.validator,
                "expected_sha256": obj.expected_sha256,
            }
            for obj in product.objects
        ],
        "inventory_sha256": product.inventory_hash,
        "acquisition_start": product.acquisition_start,
        "acquisition_end": product.acquisition_end,
        "safe_name": product.safe_name,
        "storage_kind": storage_kind,
        "ownership": storage_kind,
        "relative_path": relative_path,
        "external_path": external_path,
        "status": status,
        "verified": True,
        "protected": product.protected,
        "bytes": total_bytes,
        "tree_sha256": tree_sha256,
        "files": files,
        "catalog": product.catalog,
        "verified_at": _now(),
    }


class SentinelOperations:
    """Manage one allowlisted host-local Sentinel collection destination."""

    def __init__(
        self,
        destination: str | Path,
        state_store: StateStore | None = None,
        *,
        minimum_headroom_bytes: int = DEFAULT_HEADROOM_BYTES,
        minimum_headroom_fraction: float = DEFAULT_HEADROOM_FRACTION,
        minimum_headroom_inodes: int = DEFAULT_HEADROOM_INODES,
        concurrency: int = 2,
        transfer_attempts: int = 1,
    ) -> None:
        self.state = state_store or StateStore(destination)
        resolved = Path(destination).expanduser().resolve(strict=True)
        if resolved != self.state.destination:
            raise ValueError("StateStore belongs to a different Sentinel destination")
        self.destination = resolved
        self.minimum_headroom_bytes = minimum_headroom_bytes
        self.minimum_headroom_fraction = minimum_headroom_fraction
        self.minimum_headroom_inodes = minimum_headroom_inodes
        if not 1 <= concurrency <= 4:
            raise ValueError("Sentinel transfer concurrency must be between one and four")
        self.concurrency = concurrency
        if transfer_attempts < 1:
            raise ValueError("Sentinel transfer attempts must be at least one")
        self.transfer_attempts = transfer_attempts

    def status(self) -> dict[str, Any]:
        with self.state.lock(shared=True):
            receipts = list(self.state.iter_product_receipts())
        result: dict[str, Any] = {
            "items": len(receipts),
            "bytes": sum(int(item.get("bytes", 0)) for item in receipts),
            "owned": 0,
            "external": 0,
            "verified": 0,
            "missing": 0,
            "partial_files": sum(1 for _ in self.state.staging.rglob("*.part")),
        }
        for receipt in receipts:
            kind = receipt.get("storage_kind")
            if kind in {"owned", "external"}:
                result[kind] += 1
            if receipt.get("verified"):
                result["verified"] += 1
            try:
                path = self._receipt_path(receipt)
            except SentinelOperationError:
                result["missing"] += 1
            else:
                if not path.is_dir():
                    result["missing"] += 1
        return result

    def sync(
        self,
        plan: Any,
        fetch: Fetch | None = None,
        *,
        maximum_bytes: int | None = None,
    ) -> dict[str, Any]:
        products = _normalize_plan(plan)
        with self.state.lock():
            return self._sync_locked(products, fetch, maximum_bytes=maximum_bytes)

    def _sync_locked(
        self,
        products: tuple[_Product, ...],
        fetch: Fetch | None,
        *,
        maximum_bytes: int | None,
    ) -> dict[str, Any]:
        required_bytes, required_inodes = self._missing_capacity(products)
        operation_id = _operation_id()
        result: dict[str, Any] = {
            "operation_id": operation_id,
            "status": "running",
            "planned": len(products),
            "published": 0,
            "skipped": 0,
            "bytes": 0,
            "started_at": _now(),
            "items": [],
        }
        projected, retained, partial = self._logical_projected_bytes(
            products,
            required_bytes=required_bytes,
        )
        if maximum_bytes is not None and projected > maximum_bytes:
            result.update(
                {
                    "status": "capacity_blocked",
                    "maximum_bytes": maximum_bytes,
                    "projected_bytes": projected,
                    "retained_bytes": retained,
                    "partial_bytes": partial,
                    "completed_at": _now(),
                }
            )
            self.state.write_operation_receipt("sync", result)
            return result
        try:
            capacity = check_capacity(
                self.destination,
                required_bytes,
                required_inodes=required_inodes,
                minimum_headroom_bytes=self.minimum_headroom_bytes,
                minimum_headroom_fraction=self.minimum_headroom_fraction,
                minimum_headroom_inodes=self.minimum_headroom_inodes,
            )
        except CapacityError as exc:
            result.update(
                {
                    "status": "capacity_blocked",
                    "required_bytes": required_bytes,
                    "required_inodes": required_inodes,
                    "error": str(exc),
                    "completed_at": _now(),
                }
            )
            self.state.write_operation_receipt("sync", result)
            return result
        result["capacity"] = asdict(capacity)
        self.state.write_operation_receipt("sync", result)
        for product in products:
            current = self.state.read_product_receipt(product.revision_key)
            if (
                current
                and current.get("verified")
                and current.get("status")
                in {
                    "published",
                    "adopted",
                }
            ):
                try:
                    self._verify_receipt(current, full=False)
                except SentinelOperationError:
                    pass
                else:
                    result["skipped"] += 1
                    continue
            if not product.objects:
                raise SentinelOperationError("Sentinel sync requires a complete SAFE inventory")
            if fetch is None:
                raise SentinelOperationError("Sentinel sync requires a provider fetch callback")
            relative = self.state.owned_relative_path(
                product.collection,
                product.provider_item_id,
                acquired_at=product.acquisition_start,
                inventory_hash=product.inventory_hash,
                safe_name=product.safe_name,
            )
            final = self.state.destination_path(relative.as_posix())
            staging = self.state.staging_path(product.revision_key)
            if final.exists():
                if current and current.get("storage_kind") == "owned":
                    self._verify_receipt(current, full=True)
                    files, total, digest = _inventory_tree(final, full=True)
                    self._validate_adoption_inventory(product, files)
                    receipt = _receipt_for(
                        product,
                        storage_kind="owned",
                        relative_path=relative.as_posix(),
                        external_path=None,
                        files=files,
                        total_bytes=total,
                        tree_sha256=digest,
                        status="published",
                    )
                    self.state.write_product_receipt(receipt)
                    result["skipped"] += 1
                    continue
                raise SentinelOperationError(
                    "Sentinel destination already exists without ownership"
                )
            managed_staging = self.state.staging.resolve(strict=True)
            if staging.is_symlink():
                raise SentinelOperationError("Sentinel staging revision may not be a symbolic link")
            if staging.exists() and not staging.is_dir():
                raise SentinelOperationError("Sentinel staging revision must be a directory")
            staging.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not staging.resolve(strict=True).is_relative_to(managed_staging):
                raise SentinelOperationError("Sentinel staging revision escaped managed state")

            def transfer(obj: _Object, staging_root: Path = staging) -> dict[str, Any]:
                relative_object = safe_relative_path(obj.relative_path)
                current = staging_root
                for part in relative_object.parts[:-1]:
                    current = current / part
                    if current.is_symlink():
                        raise SentinelOperationError(
                            "Sentinel staging object path may not traverse a symbolic link"
                        )
                target = staging_root.joinpath(*relative_object.parts)
                if not target.resolve(strict=False).is_relative_to(
                    staging_root.resolve(strict=True)
                ):
                    raise SentinelOperationError("Sentinel object path escaped staging")
                assert fetch is not None
                return transfer_object(
                    target,
                    obj,
                    fetch,
                    max_attempts=self.transfer_attempts,
                )

            with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
                transferred = list(executor.map(transfer, product.objects))
            if not any(str(item["path"]).casefold() == "manifest.safe" for item in transferred):
                raise SentinelOperationError(
                    "Sentinel SAFE inventory must contain root manifest.safe"
                )
            total = sum(int(item["bytes"]) for item in transferred)
            digest = canonical_json_sha256(
                [
                    {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
                    for item in transferred
                ]
            )
            receipt = _receipt_for(
                product,
                storage_kind="owned",
                relative_path=relative.as_posix(),
                external_path=None,
                files=transferred,
                total_bytes=total,
                tree_sha256=digest,
                status="publishing",
            )
            self.state.write_product_receipt(receipt)
            atomic_publish_directory(staging, final)
            receipt["status"] = "published"
            receipt["published_at"] = _now()
            self.state.write_product_receipt(receipt)
            result["published"] += 1
            result["bytes"] += total
            result["items"].append(product.revision_key)
            self.state.write_operation_receipt("sync", result)
        result["status"] = "complete"
        result["completed_at"] = _now()
        self.state.write_operation_receipt("sync", result)
        return result

    def adopt(self, plan: Any, *, maximum_bytes: int | None = None) -> dict[str, Any]:
        products = _normalize_plan(plan)
        operation_id = _operation_id()
        result: dict[str, Any] = {
            "operation_id": operation_id,
            "status": "running",
            "planned": len(products),
            "adopted": 0,
            "skipped": 0,
            "conflicts": 0,
            "bytes": 0,
            "started_at": _now(),
            "items": [],
        }
        with self.state.lock():
            self.state.write_operation_receipt("adopt", result)
            pending: list[tuple[_Product, Path, list[dict[str, Any]], int, str, str | None]] = []
            for product in products:
                existing = self.state.read_product_receipt(product.revision_key)
                if existing and existing.get("verified"):
                    try:
                        self._verify_receipt(existing, full=True)
                    except SentinelOperationError as exc:
                        existing["verification_previous_status"] = existing.get("status")
                        existing["status"] = "verification_failed"
                        existing["verified"] = False
                        existing["verification_error"] = str(exc)
                        self.state.write_product_receipt(existing)
                    else:
                        result["skipped"] += 1
                        continue
                path = self._adoption_path(product)
                files, total, digest = _inventory_tree(path, full=True)
                try:
                    relative = path.relative_to(self.destination).as_posix()
                except ValueError:
                    relative = None
                try:
                    self._validate_adoption_inventory(product, files)
                except SentinelOperationError as exc:
                    conflict = _receipt_for(
                        product,
                        storage_kind="external",
                        relative_path=relative,
                        external_path=None,
                        files=files,
                        total_bytes=total,
                        tree_sha256=digest,
                        status="identity_conflict",
                    )
                    conflict["verified"] = False
                    conflict["protected"] = True
                    conflict["conflict"] = str(exc)
                    self.state.write_product_receipt(conflict)
                    result["conflicts"] += 1
                    result["status"] = "conflict"
                    result["items"].append(product.revision_key)
                    self.state.write_operation_receipt("adopt", result)
                    raise
                pending.append((product, path, files, total, digest, relative))

            pending_keys = {product.revision_key for product, *_rest in pending}
            retained = sum(
                int(receipt.get("bytes", 0))
                for receipt in self.state.iter_product_receipts()
                if (
                    receipt.get("status") != "source_evicted"
                    and receipt.get("product_key") not in pending_keys
                )
            )
            partial = sum(
                path.stat().st_size
                for path in self.state.staging.rglob("*")
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and not path.name.endswith(".part.json")
                )
            )
            incoming = sum(total for _product, _path, _files, total, _digest, _relative in pending)
            projected = retained + partial + incoming
            if maximum_bytes is not None and projected > maximum_bytes:
                result.update(
                    {
                        "status": "capacity_blocked",
                        "maximum_bytes": maximum_bytes,
                        "projected_bytes": projected,
                        "retained_bytes": retained,
                        "partial_bytes": partial,
                        "completed_at": _now(),
                    }
                )
                self.state.write_operation_receipt("adopt", result)
                return result

            for product, path, files, total, digest, relative in pending:
                receipt = _receipt_for(
                    product,
                    storage_kind="external",
                    relative_path=relative,
                    external_path=str(path) if relative is None else None,
                    files=files,
                    total_bytes=total,
                    tree_sha256=digest,
                    status="adopted",
                )
                receipt["adopted_at"] = _now()
                self.state.write_product_receipt(receipt)
                result["adopted"] += 1
                result["bytes"] += total
                result["items"].append(product.revision_key)
                self.state.write_operation_receipt("adopt", result)
            result["status"] = "complete"
            result["completed_at"] = _now()
            self.state.write_operation_receipt("adopt", result)
        return result

    def verify(self, full: bool = False) -> dict[str, Any]:
        operation_id = _operation_id()
        result: dict[str, Any] = {
            "operation_id": operation_id,
            "status": "running",
            "full": full,
            "checked": 0,
            "verified": 0,
            "failed": 0,
            "failures": [],
            "started_at": _now(),
        }
        with self.state.lock():
            receipts = list(self.state.iter_product_receipts())
            for receipt in receipts:
                if receipt.get("status") in {
                    "identity_conflict",
                    "source_evicted",
                }:
                    continue
                result["checked"] += 1
                try:
                    self._verify_receipt(receipt, full=full)
                except SentinelOperationError as exc:
                    if receipt.get("status") != "verification_failed":
                        receipt["verification_previous_status"] = receipt.get("status")
                    receipt["status"] = "verification_failed"
                    receipt["verified"] = False
                    receipt["verification_error"] = str(exc)
                    result["failed"] += 1
                    result["failures"].append(receipt.get("product_key"))
                else:
                    if receipt.get("status") == "verification_failed":
                        previous = receipt.pop("verification_previous_status", None)
                        receipt["status"] = previous or (
                            "adopted" if receipt.get("storage_kind") == "external" else "published"
                        )
                    receipt["verified"] = True
                    receipt.pop("verification_error", None)
                    receipt["verified_at"] = _now()
                    result["verified"] += 1
                self.state.write_product_receipt(receipt)
            result["status"] = "complete" if not result["failed"] else "failed"
            result["completed_at"] = _now()
            self.state.write_operation_receipt("verify", result)
        return result

    def prune(
        self,
        plan: Any,
        apply: bool = False,
        confirmation: str | None = None,
    ) -> dict[str, Any]:
        collection_id = _field(plan, "collection_id")
        if not isinstance(collection_id, str) or not collection_id:
            raise SentinelOperationError("Sentinel prune plan is missing collection_id")
        if apply and confirmation != collection_id:
            raise SentinelOperationError("confirmed pruning requires the exact plan collection_id")
        desired_products = _normalize_plan(plan)
        desired = {product.revision_key for product in desired_products}
        protected = {product.revision_key for product in desired_products if product.protected}
        operation_id = _operation_id()
        result: dict[str, Any] = {
            "operation_id": operation_id,
            "status": "running",
            "apply": apply,
            "eligible": 0,
            "pruned": 0,
            "bytes": 0,
            "started_at": _now(),
            "items": [],
        }
        with self.state.lock():
            receipt_groups: dict[str, list[dict[str, Any]]] = {}
            for receipt in self.state.iter_product_receipts():
                group_id = receipt.get("group_id") or receipt.get("product_key")
                receipt_groups.setdefault(str(group_id), []).append(receipt)
            candidate_groups: list[tuple[str, list[dict[str, Any]]]] = []
            for group_id, members in receipt_groups.items():
                active = [
                    receipt for receipt in members if receipt.get("status") != "source_evicted"
                ]
                if not active:
                    continue
                if any(
                    receipt.get("storage_kind") != "owned"
                    or receipt.get("status") not in {"published", "superseded", "provider_missing"}
                    or not receipt.get("verified")
                    or receipt.get("product_key") in desired
                    or receipt.get("product_key") in protected
                    or receipt.get("protected")
                    or receipt.get("pinned")
                    or bool(receipt.get("references"))
                    for receipt in active
                ):
                    continue
                candidate_groups.append((group_id, active))
            candidate_groups.sort(
                key=lambda group: (
                    min(str(item.get("acquisition_start") or "") for item in group[1]),
                    group[0],
                )
            )
            candidates = [
                receipt
                for _group_id, members in candidate_groups
                for receipt in sorted(members, key=lambda item: str(item["product_key"]))
            ]
            result["eligible"] = len(candidate_groups)
            result["eligible_products"] = len(candidates)
            result["bytes"] = sum(int(item.get("bytes", 0)) for item in candidates)
            result["items"] = [
                {
                    "product_key": item["product_key"],
                    "group_id": item.get("group_id") or item["product_key"],
                    "relative_path": item["relative_path"],
                    "bytes": item["bytes"],
                    "provider_collection": item["provider_collection"],
                    "provider_item_id": item["provider_item_id"],
                    "inventory_sha256": item["inventory_sha256"],
                    "safe_name": item["safe_name"],
                    "assets": item.get("assets", []),
                    "files": item["files"],
                }
                for item in candidates
            ]
            self.state.write_operation_receipt("prune", result)
            if apply:
                for receipt in candidates:
                    self._verify_receipt(receipt, full=True)
                    path = self._receipt_path(receipt)
                    relative = safe_relative_path(str(receipt["relative_path"]))
                    if not relative.parts or relative.parts[0] != "source":
                        raise SentinelOperationError(
                            "owned Sentinel prune target is outside source/"
                        )
                    if path.is_symlink() or not path.is_dir():
                        raise SentinelOperationError(
                            "owned Sentinel prune target is not a directory"
                        )
                    shutil.rmtree(path)
                    fsync_directory(path.parent)
                    receipt["status"] = "source_evicted"
                    receipt["verified"] = False
                    receipt["pruned_at"] = _now()
                    self.state.write_product_receipt(receipt)
                    result["pruned"] += 1
                    self.state.write_operation_receipt("prune", result)
            result["status"] = "complete"
            result["completed_at"] = _now()
            self.state.write_operation_receipt("prune", result)
        return result

    def _receipt_path(self, receipt: Mapping[str, Any]) -> Path:
        kind = receipt.get("storage_kind")
        relative = receipt.get("relative_path")
        if isinstance(relative, str):
            return self.state.destination_path(relative)
        external = receipt.get("external_path")
        if kind == "external" and isinstance(external, str):
            path = Path(external)
            if path.is_symlink():
                raise SentinelOperationError("adopted Sentinel path may not be a symbolic link")
            return path.resolve(strict=False)
        raise SentinelOperationError("Sentinel receipt has no usable local path")

    def _verify_receipt(self, receipt: Mapping[str, Any], *, full: bool) -> None:
        path = self._receipt_path(receipt)
        if path.is_symlink() or not path.is_dir() or path.suffix.casefold() != ".safe":
            raise SentinelOperationError("Sentinel SAFE is missing or unsafe")
        recorded = receipt.get("files")
        if not isinstance(recorded, list) or not recorded:
            raise SentinelOperationError("Sentinel receipt contains no file inventory")
        expected: dict[str, tuple[int, str | None]] = {}
        for entry in recorded:
            if not isinstance(entry, Mapping):
                raise SentinelOperationError("Sentinel receipt contains invalid file inventory")
            relative = entry.get("path")
            size = entry.get("bytes")
            if not isinstance(relative, str) or not isinstance(size, int):
                raise SentinelOperationError("Sentinel receipt file entry is invalid")
            portable = safe_relative_path(relative).as_posix()
            if portable in expected:
                raise SentinelOperationError("Sentinel receipt contains duplicate file paths")
            digest = entry.get("sha256")
            if full and not isinstance(digest, str):
                raise SentinelOperationError("Sentinel receipt file SHA256 is missing")
            expected[portable] = (size, digest if isinstance(digest, str) else None)
        actual, _, _ = _inventory_tree(path, full=full)
        observed = {
            str(entry["path"]): (
                int(entry["bytes"]),
                entry.get("sha256") if isinstance(entry.get("sha256"), str) else None,
            )
            for entry in actual
        }
        if observed.keys() != expected.keys():
            raise SentinelOperationError("Sentinel SAFE file set changed")
        for relative, (size, digest) in expected.items():
            observed_size, observed_digest = observed[relative]
            if observed_size != size:
                raise SentinelOperationError("Sentinel SAFE file size changed")
            if full and observed_digest != digest:
                raise SentinelOperationError("Sentinel SAFE file SHA256 changed")
        if not any(
            isinstance(entry, Mapping) and str(entry.get("path", "")).casefold() == "manifest.safe"
            for entry in recorded
        ):
            raise SentinelOperationError("Sentinel SAFE receipt is missing root manifest.safe")

    def _adoption_path(self, product: _Product) -> Path:
        if product.external_path is not None:
            path = product.external_path
            if path.is_symlink():
                raise SentinelOperationError("adopted Sentinel SAFE may not be a symbolic link")
            try:
                resolved = path.resolve(strict=True)
            except OSError as exc:
                raise SentinelOperationError("adopted Sentinel SAFE does not exist") from exc
            if not resolved.is_relative_to(self.destination):
                raise SentinelOperationError(
                    "adopted Sentinel SAFE must be inside the dedicated destination"
                )
            return resolved
        matches = [
            path
            for path in self.destination.rglob(product.safe_name)
            if self.state.root not in path.parents and path.is_dir() and not path.is_symlink()
        ]
        if len(matches) != 1:
            raise SentinelOperationError(
                "Sentinel adoption requires one explicit or uniquely named .SAFE directory"
            )
        return matches[0].resolve(strict=True)

    def _missing_capacity(self, products: tuple[_Product, ...]) -> tuple[int, int]:
        missing_bytes = 0
        missing_inodes = 0
        for product in products:
            receipt = self.state.read_product_receipt(product.revision_key)
            if (
                receipt
                and receipt.get("verified")
                and receipt.get("status")
                in {
                    "published",
                    "adopted",
                }
            ):
                try:
                    self._verify_receipt(receipt, full=False)
                except SentinelOperationError:
                    pass
                else:
                    continue
            staging = self.state.staging_path(product.revision_key)
            for obj in product.objects:
                target = staging.joinpath(*safe_relative_path(obj.relative_path).parts)
                if target.is_file() and not target.is_symlink():
                    target_size = target.stat().st_size
                    present = target_size if target_size <= obj.size_bytes else 0
                else:
                    part = target.with_name(target.name + ".part")
                    present = (
                        part.stat().st_size
                        if (
                            part.is_file()
                            and not part.is_symlink()
                            and part.stat().st_size <= obj.size_bytes
                        )
                        else 0
                    )
                missing_bytes += obj.size_bytes - present
                if present < obj.size_bytes:
                    missing_inodes += 1
            missing_inodes += 2
        return missing_bytes, missing_inodes

    def _logical_projected_bytes(
        self,
        products: tuple[_Product, ...],
        *,
        required_bytes: int,
    ) -> tuple[int, int, int]:
        retained = sum(
            int(receipt.get("bytes", 0))
            for receipt in self.state.iter_product_receipts()
            if receipt.get("status") != "source_evicted"
        )
        partial = sum(
            path.stat().st_size
            for path in self.state.staging.rglob("*")
            if (path.is_file() and not path.is_symlink() and not path.name.endswith(".part.json"))
        )
        return retained + partial + required_bytes, retained, partial

    @staticmethod
    def _validate_adoption_inventory(
        product: _Product,
        files: list[dict[str, Any]],
    ) -> None:
        discovered = {str(item["path"]): int(item["bytes"]) for item in files}
        if "manifest.safe" not in {path.casefold() for path in discovered}:
            raise SentinelOperationError("adopted Sentinel SAFE must contain root manifest.safe")
        if product.objects:
            planned = {obj.relative_path: obj.size_bytes for obj in product.objects}
            if discovered != planned:
                raise SentinelOperationError(
                    "adopted Sentinel SAFE does not match the planned path/size inventory"
                )


__all__ = [
    "CapacityError",
    "CapacityStatus",
    "DEFAULT_HEADROOM_BYTES",
    "DEFAULT_HEADROOM_FRACTION",
    "DEFAULT_HEADROOM_INODES",
    "Fetch",
    "PRUNE_CONFIRMATION",
    "SentinelOperationError",
    "SentinelOperations",
    "TransferError",
    "TransferResponse",
    "check_capacity",
    "transfer_object",
]
