# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composition layer for CDSE discovery and host-local Sentinel operations."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import boto3
import httpx
from botocore.config import Config

from .cdse import (
    SENTINEL_1_GRD_COLLECTION,
    SENTINEL_2_L2A_COLLECTION,
    CdseS3InventoryClient,
    CdseS3SafeLocation,
    CdseSafeInventory,
    CdseSafeObject,
    CdseStacClient,
    CdseStacItem,
    _retryable_s3_error,
)
from .planner import AssetInventory, DiscoveryItem, PlanResult, plan_collection
from .request import ResolvedTimeRange, SentinelRequestV1, load_request
from .settings import SentinelSettings
from .state import (
    CONTROL_DIRECTORY,
    STATE_SCHEMA,
    StateError,
    StateStore,
    atomic_write_json,
    canonical_json_sha256,
    read_json,
)

PLAN_ENVELOPE_SCHEMA = "geonemo-sentinel-plan-envelope/v1"


def _timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parse_timestamp(value: Any, *, default: datetime | None = None) -> datetime:
    if value is None:
        if default is None:
            raise ValueError("provider item is missing an acquisition timestamp")
        return default
    if not isinstance(value, str):
        raise ValueError("provider timestamp must be ISO-8601 text")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("provider timestamp must include a UTC offset")
    return parsed.astimezone(UTC)


def _provider_clients(settings: SentinelSettings) -> tuple[httpx.Client, Any]:
    access_key, secret_key, session_token = settings.require_provider_credentials()
    http_client = httpx.Client(timeout=60.0, follow_redirects=False)
    s3_client = boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        aws_session_token=session_token,
        region_name=settings.s3_region,
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 0},
            s3={"addressing_style": "path"},
            max_pool_connections=settings.concurrency,
        ),
    )
    return http_client, s3_client


def _search_body(
    request: SentinelRequestV1,
    time_range: ResolvedTimeRange,
    collection: str,
    *,
    page_size: int,
    changed_after: datetime | None,
    changed_property: str = "published",
    cutoff: datetime,
) -> dict[str, Any]:
    query: dict[str, Any] = {}
    if changed_after is not None:
        query[changed_property] = {
            "gte": _timestamp(changed_after),
            "lt": _timestamp(cutoff),
        }
    if collection == SENTINEL_1_GRD_COLLECTION:
        mission = request.missions.sentinel_1
        if len(mission.product_types) == 1:
            query["product:type"] = {"eq": mission.product_types[0]}
        if len(mission.orbit_states) == 1:
            query["sat:orbit_state"] = {"eq": mission.orbit_states[0]}
    else:
        cloud = request.missions.sentinel_2.max_cloud_cover_pct
        if cloud is not None:
            query["eo:cloud_cover"] = {"lte": cloud}
    body: dict[str, Any] = {
        "intersects": request.aoi.resolved_geometry,
        "datetime": f"{_timestamp(time_range.start)}/{_timestamp(time_range.end)}",
        # CDSE caps unprojected Sentinel-2 L2A responses at 100.  Keep the full
        # provider Item rather than using the fields extension and losing raw
        # provenance required by the collector contract.
        "limit": min(page_size, 100) if collection == SENTINEL_2_L2A_COLLECTION else page_size,
    }
    if query:
        body["query"] = query
    return body


def _inventory_hash(inventory: CdseSafeInventory) -> str:
    return canonical_json_sha256(
        [
            {
                "key": item.key,
                "size": item.size_bytes,
                "etag": item.etag,
                "checksums": list(item.checksum_algorithms),
            }
            for item in inventory.objects
        ]
    )


def _property(properties: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        value = properties.get(name)
        if value is not None:
            return value
    return None


def _as_text_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value)
    return (str(value),)


def _discovery_item(item: CdseStacItem, inventory: CdseSafeInventory) -> DiscoveryItem:
    raw = dict(item.raw)
    properties = raw.get("properties")
    if not isinstance(properties, Mapping):
        raise ValueError(f"STAC item {item.item_id!r} properties must be a mapping")
    geometry = raw.get("geometry")
    if not isinstance(geometry, Mapping):
        raise ValueError(f"STAC item {item.item_id!r} has no polygonal geometry")
    instant = _parse_timestamp(properties.get("datetime"))
    start = _parse_timestamp(properties.get("start_datetime"), default=instant)
    end = _parse_timestamp(properties.get("end_datetime"), default=instant)
    mission = "sentinel-1" if item.collection == SENTINEL_1_GRD_COLLECTION else "sentinel-2"
    digest = _inventory_hash(inventory)
    assets = tuple(
        AssetInventory(
            key=obj.relative_path,
            href=f"s3://{obj.bucket}/{obj.key}",
            size_bytes=obj.size_bytes,
            checksum=obj.etag,
            checksum_algorithm="s3-etag-resume-validator" if obj.etag else None,
            metadata={
                "bucket": obj.bucket,
                "remote_key": obj.key,
                "etag": obj.etag,
                "last_modified": str(obj.last_modified) if obj.last_modified else None,
                "checksum_algorithms": list(obj.checksum_algorithms),
            },
        )
        for obj in inventory.objects
    )
    datatake = _property(
        properties,
        "s1:datatake_id",
        "s2:datatake_id",
        "datatake_id",
        "datatakeIdentifier",
    )
    safe_name = inventory.location.prefix.rstrip("/").rsplit("/", 1)[-1]
    return DiscoveryItem(
        provider_item_id=item.item_id,
        provider_collection=item.collection,
        mission=mission,
        acquisition_start=start,
        acquisition_end=end,
        footprint=dict(geometry),
        assets=assets,
        datatake_id=str(datatake) if datatake is not None else None,
        product_name=safe_name,
        product_type=_property(properties, "sar:product_type", "product:type"),
        polarizations=_as_text_tuple(
            _property(properties, "sar:polarizations", "s1:polarisationChannels")
        ),
        orbit_state=_property(properties, "sat:orbit_state"),
        cloud_cover_pct=_property(properties, "eo:cloud_cover"),
        published_at=(
            _parse_timestamp(properties.get("published"))
            if properties.get("published") is not None
            else None
        ),
        modified_at=(
            _parse_timestamp(properties.get("updated"))
            if properties.get("updated") is not None
            else None
        ),
        properties={
            **dict(properties),
            "platform": _property(properties, "platform", "constellation"),
            "inventory_sha256": digest,
            "safe_bucket": inventory.location.bucket,
            "safe_prefix": inventory.location.prefix,
            "stac": raw,
            "enclosure_links": [dict(link) for link in item.enclosure_links],
        },
    )


def _ensure_collection(store: StateStore, collection_id: str) -> dict[str, Any]:
    state = read_json(store.collection_file)
    current = state.get("collection_id")
    if current is not None and current != collection_id:
        raise StateError(f"destination belongs to collection {current!r}, not {collection_id!r}")
    if current is None:
        state["collection_id"] = collection_id
        state.setdefault("watermarks", {})
        atomic_write_json(store.collection_file, state)
    return state


def _record_discovery(
    store: StateStore,
    request_sha256: str,
    item: CdseStacItem,
    inventory: CdseSafeInventory,
) -> None:
    identity = hashlib.sha256(f"{item.collection}\0{item.item_id}".encode()).hexdigest()
    inventory_hash = _inventory_hash(inventory)
    directory = store.requests / request_sha256 / "discovery" / item.collection
    path = directory / f"{identity}.{inventory_hash}.record.json"
    atomic_write_json(
        path,
        {
            "schema": "geonemo-sentinel-discovery/v1",
            "provider_collection": item.collection,
            "provider_item_id": item.item_id,
            "stac": dict(item.raw),
            "enclosure_links": [dict(link) for link in item.enclosure_links],
            "inventory": {
                "bucket": inventory.location.bucket,
                "prefix": inventory.location.prefix,
                "inventory_sha256": inventory_hash,
                "total_size_bytes": inventory.total_size_bytes,
                "objects": [
                    {
                        "key": obj.key,
                        "relative_path": obj.relative_path,
                        "size_bytes": obj.size_bytes,
                        "etag": obj.etag,
                        "last_modified": str(obj.last_modified) if obj.last_modified else None,
                        "checksum_algorithms": list(obj.checksum_algorithms),
                    }
                    for obj in inventory.objects
                ],
            },
        },
    )
    atomic_write_json(
        directory / f"{identity}.current.json",
        {
            "schema": "geonemo-sentinel-discovery-pointer/v1",
            "provider_collection": item.collection,
            "provider_item_id": item.item_id,
            "inventory_sha256": inventory_hash,
            "record": path.name,
        },
    )


def _current_discovery_record_paths(directory: Path) -> list[Path]:
    pointers = sorted(directory.glob("*.current.json")) if directory.is_dir() else []
    if pointers:
        records: list[Path] = []
        for pointer in pointers:
            value = read_json(pointer)
            name = value.get("record")
            if not isinstance(name, str) or Path(name).name != name:
                raise StateError("durable Sentinel discovery pointer is invalid")
            record = directory / name
            if not record.is_file() or record.is_symlink():
                raise StateError("durable Sentinel discovery pointer target is missing")
            records.append(record)
        return records
    return sorted(
        path
        for path in directory.glob("*.json")
        if not path.name.endswith((".record.json", ".current.json"))
    )


def _known_discovery_ids(
    store: StateStore,
    request_sha256: str,
    collection: str,
    time_range: ResolvedTimeRange,
) -> set[str]:
    directory = store.requests / request_sha256 / "discovery" / collection
    known: set[str] = set()
    if not directory.is_dir():
        return known
    for path in _current_discovery_record_paths(directory):
        value = read_json(path)
        item_id = value.get("provider_item_id")
        raw = value.get("stac")
        properties = raw.get("properties") if isinstance(raw, Mapping) else None
        acquired = None
        if isinstance(properties, Mapping):
            timestamp = properties.get("datetime") or properties.get("start_datetime")
            if timestamp is not None:
                acquired = _parse_timestamp(timestamp)
        if (
            isinstance(item_id, str)
            and acquired is not None
            and time_range.start <= acquired < time_range.end
        ):
            known.add(item_id)
    return known


def _recorded_discovery_items(
    store: StateStore,
    request_sha256: str,
    collection: str,
) -> list[DiscoveryItem]:
    directory = store.requests / request_sha256 / "discovery" / collection
    result: list[DiscoveryItem] = []
    if not directory.is_dir():
        return result
    for path in _current_discovery_record_paths(directory):
        value = read_json(path)
        raw = value.get("stac")
        enclosure_links = value.get("enclosure_links")
        inventory = value.get("inventory")
        if not isinstance(raw, dict) or not isinstance(inventory, dict):
            raise StateError("durable Sentinel discovery record is incomplete")
        item_id = value.get("provider_item_id")
        provider_collection = value.get("provider_collection")
        bucket = inventory.get("bucket")
        prefix = inventory.get("prefix")
        objects = inventory.get("objects")
        if not all(
            isinstance(item, str) and item
            for item in (item_id, provider_collection, bucket, prefix)
        ) or not isinstance(objects, list):
            raise StateError("durable Sentinel discovery identity is invalid")
        assert isinstance(item_id, str)
        assert isinstance(provider_collection, str)
        assert isinstance(bucket, str)
        assert isinstance(prefix, str)
        stac_item = CdseStacItem(
            item_id=item_id,
            collection=provider_collection,
            raw=raw,
            enclosure_links=tuple(
                link for link in (enclosure_links or []) if isinstance(link, Mapping)
            ),
        )
        location = CdseS3SafeLocation(
            bucket=bucket,
            prefix=prefix,
            href=f"s3://{bucket}/{prefix}",
            source="durable-discovery",
        )
        safe_objects = []
        for obj in objects:
            if not isinstance(obj, Mapping):
                raise StateError("durable Sentinel object inventory is invalid")
            key = obj.get("key")
            relative = obj.get("relative_path")
            size = obj.get("size_bytes")
            if (
                not isinstance(key, str)
                or not isinstance(relative, str)
                or not isinstance(size, int)
            ):
                raise StateError("durable Sentinel object identity is invalid")
            safe_objects.append(
                CdseSafeObject(
                    bucket=bucket,
                    key=key,
                    relative_path=relative,
                    size_bytes=size,
                    etag=obj.get("etag") if isinstance(obj.get("etag"), str) else None,
                    last_modified=obj.get("last_modified"),
                    checksum_algorithms=tuple(obj.get("checksum_algorithms") or ()),
                    raw=dict(obj),
                )
            )
        result.append(
            _discovery_item(
                stac_item,
                CdseSafeInventory(
                    location=location,
                    objects=tuple(safe_objects),
                    page_count=1,
                ),
            )
        )
    return result


def _reconcile_provider_presence(
    store: StateStore,
    collection: str,
    present: Mapping[str, str],
    *,
    missing: set[str],
) -> None:
    for receipt in store.iter_product_receipts():
        if receipt.get("provider_collection") != collection:
            continue
        item_id = receipt.get("provider_item_id")
        if not isinstance(item_id, str):
            continue
        inventory = receipt.get("inventory_sha256")
        if item_id in missing:
            if receipt.get("status") in {"published", "adopted", "superseded"}:
                receipt["status"] = "provider_missing"
                receipt["provider_missing_at"] = _timestamp(datetime.now(UTC))
                store.write_product_receipt(receipt)
            continue
        current_inventory = present.get(item_id)
        if current_inventory is None:
            continue
        if inventory == current_inventory and receipt.get("status") == "provider_missing":
            receipt["status"] = (
                "adopted" if receipt.get("storage_kind") == "external" else "published"
            )
            receipt.pop("provider_missing_at", None)
            store.write_product_receipt(receipt)
        elif inventory != current_inventory and receipt.get("status") in {
            "published",
            "adopted",
            "provider_missing",
        }:
            receipt["status"] = "superseded"
            receipt.pop("provider_missing_at", None)
            receipt["superseded_by_inventory_sha256"] = current_inventory
            store.write_product_receipt(receipt)


def _plan_envelope(plan: PlanResult, request: SentinelRequestV1) -> dict[str, Any]:
    payload = plan.model_dump(mode="json", by_alias=True)
    identity = {"plan": payload, "request": request.canonical_value()}
    plan_id = canonical_json_sha256(identity)
    return {
        "schema": PLAN_ENVELOPE_SCHEMA,
        "plan_id": plan_id,
        "plan": payload,
        "request": request.canonical_value(),
        "storage_maximum_bytes": request.storage.maximum,
    }


def load_plan(path: str | Path) -> tuple[str, PlanResult]:
    envelope = read_json(path)
    if envelope.get("schema") != PLAN_ENVELOPE_SCHEMA:
        raise ValueError("unsupported Sentinel plan envelope")
    payload = envelope.get("plan")
    if not isinstance(payload, dict):
        raise ValueError("Sentinel plan envelope is missing plan")
    request = envelope.get("request")
    if not isinstance(request, dict):
        raise ValueError("Sentinel plan envelope is missing canonical request")
    expected = canonical_json_sha256({"plan": payload, "request": request})
    if envelope.get("plan_id") != expected:
        raise ValueError("Sentinel plan identity does not match its immutable payload")
    return expected, PlanResult.model_validate(payload)


def build_plan(
    request_path: str | Path,
    *,
    destination: Path,
    output: Path | None,
    audit: bool,
    settings: SentinelSettings | None = None,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Plan under the same exclusive destination lock used by local mutations."""

    configured = settings or SentinelSettings()
    safe_destination = configured.resolve_destination(destination, create=True)
    store = StateStore(safe_destination)
    with store.lock():
        return _build_plan_locked(
            request_path,
            destination=safe_destination,
            output=output,
            audit=audit,
            settings=configured,
            as_of=as_of,
        )


def _build_plan_locked(
    request_path: str | Path,
    *,
    destination: Path,
    output: Path | None,
    audit: bool,
    settings: SentinelSettings | None = None,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Perform complete CDSE discovery and exact inventory resolution."""
    settings = settings or SentinelSettings()
    safe_destination = settings.resolve_destination(destination, create=True)
    store = StateStore(safe_destination)
    request = load_request(request_path)
    state = _ensure_collection(store, request.collection_id)
    if as_of is not None and as_of.tzinfo is None:
        raise ValueError("Sentinel planning as_of must include a timezone")
    cutoff = datetime.now(UTC) if as_of is None else as_of.astimezone(UTC)
    time_range = request.resolve_time(as_of=cutoff)
    watermarks = state.setdefault("watermarks", {})
    revision_watermarks = watermarks.setdefault(request.request_sha256, {})

    http_client, s3_client = _provider_clients(settings)
    discovered: list[DiscoveryItem] = []
    try:
        stac = CdseStacClient(
            http_client,
            search_url=f"{settings.stac_url}/search",
            max_attempts=settings.transient_retries + 1,
        )
        inventory_client = CdseS3InventoryClient(
            s3_client,
            max_attempts=settings.transient_retries + 1,
        )
        enabled_collections = []
        if request.missions.sentinel_1.enabled:
            enabled_collections.append(SENTINEL_1_GRD_COLLECTION)
        if request.missions.sentinel_2.enabled:
            enabled_collections.append(SENTINEL_2_L2A_COLLECTION)
        for collection in enabled_collections:
            watermark_value = revision_watermarks.get(collection)
            channel_watermarks = watermark_value if isinstance(watermark_value, Mapping) else {}
            legacy_watermark = watermark_value if isinstance(watermark_value, str) else None
            published_text = channel_watermarks.get("published") or legacy_watermark
            updated_text = channel_watermarks.get("updated") or legacy_watermark
            full_discovery = audit or not (
                isinstance(published_text, str) and isinstance(updated_text, str)
            )
            overlap = timedelta(hours=settings.watermark_overlap_hours)
            published_after = (
                _parse_timestamp(published_text) - overlap
                if not full_discovery and isinstance(published_text, str)
                else None
            )
            updated_after = (
                _parse_timestamp(updated_text) - overlap
                if not full_discovery and isinstance(updated_text, str)
                else None
            )
            known_ids = (
                _known_discovery_ids(
                    store,
                    request.request_sha256,
                    collection,
                    time_range,
                )
                if full_discovery
                else set()
            )
            searches = [("published", published_after)]
            if not full_discovery:
                searches.append(("updated", updated_after))
            items_by_id: dict[str, CdseStacItem] = {}
            for changed_property, changed_after in searches:
                for item in stac.search_collection(
                    collection,
                    _search_body(
                        request,
                        time_range,
                        collection,
                        page_size=settings.page_size,
                        changed_after=changed_after,
                        changed_property=changed_property,
                        cutoff=cutoff,
                    ),
                ):
                    items_by_id[item.item_id] = item
            present: dict[str, str] = {}
            current_items: list[DiscoveryItem] = []
            for item in items_by_id.values():
                inventory = inventory_client.inventory_for_item(item)
                _record_discovery(store, request.request_sha256, item, inventory)
                converted = _discovery_item(item, inventory)
                current_items.append(converted)
                present[item.item_id] = _plan_inventory_hash(converted)
            _reconcile_provider_presence(
                store,
                collection,
                present,
                missing=known_ids - present.keys() if full_discovery else set(),
            )
            if full_discovery:
                discovered.extend(current_items)
            else:
                discovered.extend(
                    _recorded_discovery_items(
                        store,
                        request.request_sha256,
                        collection,
                    )
                )
            revision_watermarks[collection] = {
                "published": _timestamp(cutoff),
                "updated": _timestamp(cutoff),
            }
            atomic_write_json(store.collection_file, state)
    finally:
        http_client.close()
        close = getattr(s3_client, "close", None)
        if callable(close):
            close()

    plan = plan_collection(request, discovered, as_of=cutoff)
    envelope = _plan_envelope(plan, request)
    internal_path = store.plans / f"{envelope['plan_id']}.json"
    atomic_write_json(internal_path, envelope)
    request_state = {
        "schema": "geonemo-sentinel-canonical-request/v1",
        "request_sha256": request.request_sha256,
        "request": request.canonical_value(),
    }
    atomic_write_json(store.requests / f"{request.request_sha256}.json", request_state)
    if output is not None:
        atomic_write_json(output.expanduser().absolute(), envelope)
    return {
        "collection_id": request.collection_id,
        "request_sha256": request.request_sha256,
        "plan_id": envelope["plan_id"],
        "plan_path": (
            str(output) if output is not None else str(internal_path.relative_to(store.destination))
        ),
        "audit": audit,
        "resolved_as_of": plan.resolved_as_of,
        "selected": plan.selected_totals.model_dump(),
        "rejected": plan.rejected_totals.model_dump(),
        "overflow_group_id": plan.overflow_group_id,
    }


def _safe_store(
    destination: Path,
    settings: SentinelSettings | None,
    *,
    create: bool,
) -> tuple[SentinelSettings, StateStore]:
    configured = settings or SentinelSettings()
    safe_destination = configured.resolve_destination(destination, create=create)
    if not create and not safe_destination.is_dir():
        raise StateError("Sentinel destination does not exist")
    return configured, StateStore(safe_destination)


def _plan_inventory_hash(item: DiscoveryItem) -> str:
    value = item.properties.get("inventory_sha256")
    if isinstance(value, str) and value:
        return value
    return canonical_json_sha256(
        [
            {
                "path": asset.key,
                "bytes": asset.size_bytes,
                "validator": asset.checksum,
            }
            for asset in item.assets
        ]
    )


def _s3_fetcher(
    s3_client: Any,
    *,
    max_attempts: int,
    sleep: Any = time.sleep,
):
    from .operations import TransferError, TransferResponse

    def fetch(asset: Any, *, offset: int, validator: str | None) -> TransferResponse:
        metadata = getattr(asset, "metadata", None)
        if not isinstance(metadata, Mapping):
            raise TransferError("planned Sentinel object is missing private S3 metadata")
        bucket = metadata.get("bucket")
        key = metadata.get("remote_key")
        if not isinstance(bucket, str) or not isinstance(key, str):
            raise TransferError("planned Sentinel object has invalid private S3 metadata")
        expected_size = getattr(asset, "size_bytes", None)
        expected_validator = validator or getattr(asset, "checksum", None)
        last_error: Exception | None = None
        for attempt in range(max_attempts):
            response: Mapping[str, Any] | None = None
            try:
                head = s3_client.head_object(Bucket=bucket, Key=key)
                remote_size = head.get("ContentLength")
                remote_etag = head.get("ETag")
                remote_version = head.get("VersionId")
                remote_validator = remote_etag or remote_version
                if remote_size != expected_size:
                    raise TransferError("CDSE S3 object size changed after planning")
                if expected_validator and remote_validator != expected_validator:
                    raise TransferError("CDSE S3 object validator changed after planning")
                request: dict[str, Any] = {"Bucket": bucket, "Key": key}
                if isinstance(remote_version, str) and remote_version:
                    request["VersionId"] = remote_version
                elif isinstance(remote_etag, str) and remote_etag:
                    request["IfMatch"] = remote_etag
                if offset:
                    request["Range"] = f"bytes={offset}-"
                response = s3_client.get_object(**request)
                response_validator = response.get("ETag") or response.get("VersionId")
                if response_validator != remote_validator:
                    raise TransferError("CDSE S3 object changed between validation and transfer")
                start_offset = 0
                content_range = response.get("ContentRange")
                if offset:
                    if not isinstance(content_range, str) or not content_range.startswith("bytes "):
                        raise TransferError("CDSE S3 did not honor the requested byte range")
                    try:
                        byte_range, total_text = content_range[6:].split("/", 1)
                        start_text, end_text = byte_range.split("-", 1)
                        start_offset = int(start_text)
                        range_end = int(end_text)
                        range_total = int(total_text)
                    except (TypeError, ValueError) as exc:
                        raise TransferError("CDSE S3 returned an invalid Content-Range") from exc
                    if (
                        start_offset != offset
                        or range_total != expected_size
                        or range_end != expected_size - 1
                    ):
                        raise TransferError("CDSE S3 returned an unexpected byte range")
                return TransferResponse(
                    body=response["Body"],
                    start_offset=start_offset,
                    validator=response_validator,
                    total_size=remote_size,
                )
            except TransferError:
                if response is not None:
                    close = getattr(response.get("Body"), "close", None)
                    if callable(close):
                        close()
                raise
            except Exception as exc:  # botocore exceptions are dynamically generated
                last_error = exc
                retryable = _retryable_s3_error(exc) or isinstance(exc, OSError)
                if not retryable:
                    raise TransferError("CDSE S3 transfer failed permanently") from exc
                if attempt + 1 == max_attempts:
                    break
                retry_after = None
                error_response = getattr(exc, "response", None)
                if isinstance(error_response, Mapping):
                    metadata = error_response.get("ResponseMetadata")
                    headers = metadata.get("HTTPHeaders") if isinstance(metadata, Mapping) else None
                    if isinstance(headers, Mapping):
                        retry_after = headers.get("retry-after")
                try:
                    delay = float(retry_after) if retry_after is not None else 0.5 * (2**attempt)
                except (TypeError, ValueError):
                    delay = 0.5 * (2**attempt)
                sleep(min(max(delay, 0), 30))
        raise TransferError(
            f"CDSE S3 transfer failed after {max_attempts} attempts"
        ) from last_error

    return fetch


def sync_plan(
    plan_path: Path,
    *,
    destination: Path,
    settings: SentinelSettings | None = None,
    api_endpoint: str | None = None,
    media_root: Path | None = None,
    download_only: bool = False,
    service_client: Any | None = None,
) -> dict[str, Any]:
    """Synchronize one plan and automatically publish its verified products.

    Catalog publication starts only after the collector reports a complete sync.
    Repeating the command reuses both local product receipts and catalog ingest
    idempotency receipts, so a catalog failure can be retried without downloading
    verified SAFE products again.
    """
    from .operations import SentinelOperations

    configured, store = _safe_store(destination, settings, create=True)
    _, plan = load_plan(plan_path)
    _ensure_collection(store, plan.collection_id)
    envelope = read_json(plan_path)
    maximum = envelope.get("storage_maximum_bytes")
    http_client, s3_client = _provider_clients(configured)
    http_client.close()
    try:
        result = SentinelOperations(
            store.destination,
            store,
            minimum_headroom_bytes=configured.minimum_headroom_bytes,
            minimum_headroom_fraction=0,
            concurrency=configured.concurrency,
            transfer_attempts=configured.transient_retries + 1,
        ).sync(
            plan,
            fetch=_s3_fetcher(
                s3_client,
                max_attempts=configured.transient_retries + 1,
            ),
            maximum_bytes=maximum if isinstance(maximum, int) else None,
        )
    finally:
        close = getattr(s3_client, "close", None)
        if callable(close):
            close()
    summary: dict[str, Any] = {**result, "collection_id": plan.collection_id}
    if download_only:
        summary["catalog"] = {
            "status": "skipped",
            "reason": "download_only",
        }
        return summary
    if result.get("status") != "complete":
        summary["catalog"] = {
            "status": "skipped",
            "reason": "sync_not_complete",
        }
        return summary

    publication = catalog_destination(
        store.destination,
        settings=configured,
        api_endpoint=api_endpoint,
        media_root=media_root,
        service_client=service_client,
    )
    summary["catalog"] = {"status": "complete", **publication}
    return summary


def adopt_plan(
    plan_path: Path,
    *,
    destination: Path,
    settings: SentinelSettings | None = None,
) -> dict[str, Any]:
    from .operations import SentinelOperations

    _, store = _safe_store(destination, settings, create=True)
    _, plan = load_plan(plan_path)
    _ensure_collection(store, plan.collection_id)
    envelope = read_json(plan_path)
    maximum = envelope.get("storage_maximum_bytes")
    result = SentinelOperations(store.destination, store).adopt(
        plan,
        maximum_bytes=maximum if isinstance(maximum, int) else None,
    )
    return {**result, "collection_id": plan.collection_id}


def destination_status(
    destination: Path,
    *,
    settings: SentinelSettings | None = None,
) -> dict[str, Any]:
    from .operations import SentinelOperations

    _, store = _safe_store(destination, settings, create=False)
    collection = read_json(store.collection_file)
    return {
        "collection_id": collection.get("collection_id"),
        **SentinelOperations(store.destination, store).status(),
    }


def verify_destination(
    destination: Path,
    *,
    full: bool = False,
    settings: SentinelSettings | None = None,
) -> dict[str, Any]:
    from .operations import SentinelOperations

    _, store = _safe_store(destination, settings, create=False)
    collection = read_json(store.collection_file)
    return {
        "collection_id": collection.get("collection_id"),
        **SentinelOperations(store.destination, store).verify(full=full),
    }


def prune_plan(
    plan_path: Path,
    *,
    destination: Path,
    apply: bool,
    confirmation: str | None,
    settings: SentinelSettings | None = None,
) -> dict[str, Any]:
    from .operations import SentinelOperations

    _, store = _safe_store(destination, settings, create=False)
    _, plan = load_plan(plan_path)
    _ensure_collection(store, plan.collection_id)
    result = SentinelOperations(store.destination, store).prune(
        plan,
        apply=apply,
        confirmation=confirmation,
    )
    return {**result, "collection_id": plan.collection_id}


def catalog_destination(
    destination: Path,
    *,
    settings: SentinelSettings | None = None,
    api_endpoint: str | None = None,
    media_root: Path | None = None,
    service_client: Any | None = None,
    dry_run: bool = False,
    record_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    from .catalog import plan_catalog_via_api, publish_catalog_via_api

    if dry_run:
        settings = settings or SentinelSettings()
        resolved_destination = settings.resolve_destination(destination, create=False)
        if not resolved_destination.is_dir():
            raise StateError("Sentinel destination does not exist")
        control = resolved_destination / CONTROL_DIRECTORY
        collection_file = control / "collection.json"
        if (
            control.is_symlink()
            or not control.is_dir()
            or collection_file.is_symlink()
            or not collection_file.is_file()
        ):
            raise StateError("Sentinel collection state is missing or unsafe")
        collection = read_json(collection_file)
        if collection.get("schema") != STATE_SCHEMA:
            raise StateError("unsupported Sentinel collection state schema")
    else:
        settings, store = _safe_store(destination, settings, create=False)
        resolved_destination = store.destination
        collection = read_json(store.collection_file)
    collection_id = collection.get("collection_id")
    if not isinstance(collection_id, str) or not collection_id:
        raise StateError("Sentinel destination has no managed collection ID")
    resolved_media_root = settings.resolve_media_root(
        resolved_destination,
        media_root=media_root,
    )
    owned_client = None
    if service_client is None:
        from geonemo.client import GeoNeMoClient

        owned_client = GeoNeMoClient(
            api_endpoint or settings.services_api_endpoint,
            project_id="sentinel-collector",
            timeout=60.0,
        )
        service_client = owned_client
    try:
        operation = plan_catalog_via_api if dry_run else publish_catalog_via_api
        return {
            "collection_id": collection_id,
            **operation(
                resolved_destination,
                service_client.catalog,
                collection=collection_id,
                media_root=resolved_media_root,
                record_ids=record_ids,
            ),
        }
    finally:
        if owned_client is not None:
            owned_client.close()


__all__ = [
    "PLAN_ENVELOPE_SCHEMA",
    "adopt_plan",
    "build_plan",
    "catalog_destination",
    "destination_status",
    "load_plan",
    "prune_plan",
    "sync_plan",
    "verify_destination",
]
