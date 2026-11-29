# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from geonemo.client.catalog import CatalogIngestReceipt, CatalogRecordDraft
from geonemo.knowledge.spatial_catalog.base import SpatialRecord
from geonemo.packs.sentinel import catalog as sentinel_catalog
from geonemo.packs.sentinel.catalog import (
    _catalog_batches,
    _media_type,
    _selected_records,
    media_manifest_from_receipt,
    plan_catalog_via_api,
    publish_catalog,
    publish_catalog_via_api,
)
from geonemo.packs.sentinel.georeferencing import Sentinel1GeoreferencingError
from geonemo.packs.sentinel.operations import SentinelOperations, TransferResponse
from geonemo.packs.sentinel.planner import AssetInventory, DiscoveryItem
from geonemo.packs.sentinel.state import UnsafeDestinationError

FOOTPRINT = {
    "type": "Polygon",
    "coordinates": [[[56.0, 24.0], [57.0, 24.0], [57.0, 25.0], [56.0, 25.0], [56.0, 24.0]]],
}


def test_xsl_media_type_is_deterministic() -> None:
    assert _media_type("HTML/UserProduct_index.xsl") == "application/xml"


class _Catalog:
    collection = "sentinel-maritime"

    def __init__(self) -> None:
        self.records = []

    def upsert_many(self, records):
        self.records.extend(records)
        return len(records)


class _ApiCatalog:
    def __init__(self, remote=(), *, duplicate: bool = False) -> None:
        self.calls = []
        self.remote = tuple(remote)
        self.browse_calls = []
        self.duplicate = duplicate

    def ingest(self, request, *, idempotency_key):
        self.calls.append((request, idempotency_key))
        return CatalogIngestReceipt(
            accepted=len(request.records),
            persisted=len(request.records),
            duplicate=self.duplicate,
            record_ids=tuple(record.id for record in request.records),
            warnings=(),
        )

    def browse(self, request):
        self.browse_calls.append(request)
        return SimpleNamespace(items=self.remote, next_cursor=None, total=len(self.remote))


def _fixture(item_id: str = "S2_PRODUCT"):
    values = {
        "manifest.safe": b"manifest",
        "MTD_MSIL2A.xml": b"product-metadata",
        f"{item_id}-ql.jpg": b"quicklook",
        f"GRANULE/G1/IMG_DATA/R20m/{item_id}_TCI_20m.jp2": b"true-color",
        "GRANULE/G1/MTD_TL.xml": b"tile-metadata",
        f"GRANULE/G1/IMG_DATA/R20m/{item_id}_SCL_20m.jp2": b"scene-classification",
    }
    for band, resolution in {
        "B02": "10m",
        "B03": "10m",
        "B04": "10m",
        "B05": "20m",
        "B06": "20m",
        "B07": "20m",
        "B08": "10m",
        "B11": "20m",
        "B12": "20m",
    }.items():
        values[f"GRANULE/G1/IMG_DATA/R{resolution}/{item_id}_{band}_{resolution}.jp2"] = (
            f"{band}-data".encode()
        )
    digest = "ab" * 32
    assets = tuple(
        AssetInventory(
            key=key,
            href=f"s3://secret-bucket/private/{key}?token=secret",
            size_bytes=len(value),
            metadata={"etag": f"etag-{key}", "authorization": "secret"},
        )
        for key, value in values.items()
    )
    start = datetime(2026, 8, 17, 10, tzinfo=UTC)
    end = datetime(2026, 8, 17, 10, 7, tzinfo=UTC)
    item = DiscoveryItem(
        provider_item_id=item_id,
        provider_collection="sentinel-2-l2a",
        mission="sentinel-2",
        acquisition_start=start,
        acquisition_end=end,
        footprint=FOOTPRINT,
        assets=assets,
        platform="sentinel-2a",
        product_name=f"{item_id}.SAFE",
        product_type="S2MSI2A",
        cloud_cover_pct=3.5,
        properties={
            "inventory_sha256": digest,
            "stac": {
                "geometry": FOOTPRINT,
                "properties": {
                    "datetime": start.isoformat(),
                    "platform": "sentinel-2a",
                    "instruments": ["msi"],
                    "product:type": "S2MSI2A",
                    "eo:cloud_cover": 3.5,
                    "download_url": "https://secret.invalid/data?token=secret",
                },
            },
        },
    )

    def fetch(asset: AssetInventory, *, offset: int, validator: str | None):
        value = values[asset.key]
        return TransferResponse(
            value[offset:],
            start_offset=offset,
            validator=asset.metadata["etag"],
            total_size=len(value),
        )

    return item, values, fetch, digest, start, end


def _ops(destination: Path) -> SentinelOperations:
    return SentinelOperations(
        destination,
        minimum_headroom_bytes=0,
        minimum_headroom_fraction=0,
        minimum_headroom_inodes=0,
    )


def test_publish_catalog_uses_revision_identity_and_sanitized_relative_provenance(
    tmp_path: Path,
) -> None:
    item, _values, fetch, digest, start, end = _fixture()
    destination = tmp_path / "collection"
    operations = _ops(destination)
    operations.sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)),
        fetch=fetch,
    )
    catalog = _Catalog()

    summary = publish_catalog(destination, catalog)

    assert summary == {"verified": 1, "records": 1, "persisted": 1, "skipped": 0}
    record = catalog.records[0]
    assert record.source_id == (f"sentinel:sentinel-2-l2a:{item.provider_item_id}:{digest}")
    assert record.source_locator == (
        f"sentinel://cdse/sentinel-2-l2a/{item.provider_item_id}/{digest}"
    )
    assert record.source_checksum
    assert record.acquired_start == start
    assert record.acquired_end == end
    assert record.payload["lifecycle_state"] == "published"
    assert record.payload["ownership"] == "owned"
    repeated = publish_catalog(destination, catalog)
    assert repeated["persisted"] == 1
    assert catalog.records[-1].source_id == record.source_id
    assert record.payload["relative_path"].startswith("source/sentinel-2-l2a/")
    encoded = json.dumps(record.payload, default=str)
    assert str(tmp_path) not in encoded
    assert "secret-bucket" not in encoded
    assert "token=secret" not in encoded
    assert "download_url" not in encoded


def test_publish_catalog_via_api_uses_public_models_and_stable_idempotency(
    tmp_path: Path,
) -> None:
    item, _values, fetch, digest, start, end = _fixture()
    destination = tmp_path / "collection"
    _ops(destination).sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)),
        fetch=fetch,
    )
    api = _ApiCatalog()
    source = destination / "source"
    original_source_files = sorted(
        (path.relative_to(source), path.stat().st_size)
        for path in source.rglob("*")
        if path.is_file()
    )

    summary = publish_catalog_via_api(destination, api, collection="ports", media_root=tmp_path)
    publish_catalog_via_api(destination, api, collection="ports", media_root=tmp_path)

    assert summary == {
        "verified": 1,
        "available_records": 1,
        "records": 1,
        "accepted": 1,
        "persisted": 1,
        "skipped": 0,
        "batches": 1,
        "completed_batches": 1,
        "duplicate_batches": 0,
        "warnings": 0,
        "pending": 0,
        "failed": 0,
    }
    first_request, first_key = api.calls[0]
    repeated_request, repeated_key = api.calls[1]
    assert first_key == repeated_key
    assert first_key.startswith("sentinel-catalog:")
    assert first_request == repeated_request
    draft = first_request.records[0]
    assert draft.id == f"sentinel:sentinel-2-l2a:{item.provider_item_id}:{digest}"
    assert draft.source_uri == (f"sentinel://cdse/sentinel-2-l2a/{item.provider_item_id}/{digest}")
    assert draft.acquired_at == start
    assert draft.metadata["acquired_end"] == end.isoformat()
    assert draft.metadata["relative_path"].startswith("source/sentinel-2-l2a/")
    assert draft.media is not None
    assert draft.media.product_root.startswith("collection/source/sentinel-2-l2a/")
    assert draft.media.preview_asset_id is not None
    assert draft.media.default_inspection_asset_id.startswith("tci-20m-")
    assert len(draft.media.assets) == len(_values)
    assert {
        asset.spectral_band
        for asset in draft.media.assets
        if asset.semantic_role == "measurement" and asset.spectral_band is not None
    } == {"B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12"}
    assert all("download" in asset.roles for asset in draft.media.assets)
    assert {asset.semantic_role for asset in draft.media.assets} == {
        "manifest",
        "classification",
        "metadata",
        "measurement",
        "preview",
    }
    assert draft.media.contract_version == "2.1"
    assert draft.media.canonical_safe_name == "S2_PRODUCT.SAFE"
    assert draft.media.product_type == "S2MSI2A"
    assert draft.media.completeness == "complete-safe"
    assert draft.media.inventory_sha256 == digest
    assert draft.media.tree_sha256
    assert draft.media.total_byte_size == sum(len(value) for value in _values.values())
    assert "vector_policy" not in first_request.model_dump()
    assert "vector_status" not in draft.metadata
    encoded = json.dumps(first_request.model_dump(mode="json"))
    assert str(tmp_path) not in encoded
    assert "secret-bucket" not in encoded
    assert "token=secret" not in encoded
    assert (
        sorted(
            (path.relative_to(source), path.stat().st_size)
            for path in source.rglob("*")
            if path.is_file()
        )
        == original_source_files
    )


def test_duplicate_catalog_receipt_reports_no_new_catalog_batch(tmp_path: Path) -> None:
    item, _values, fetch, _digest, _start, _end = _fixture("S2_DUPLICATE")
    destination = tmp_path / "collection"
    _ops(destination).sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)),
        fetch=fetch,
    )
    api = _ApiCatalog(duplicate=True)

    summary = publish_catalog_via_api(
        destination,
        api,
        collection="ports",
        media_root=tmp_path,
    )

    assert summary["batches"] == 1
    assert summary["completed_batches"] == 0
    assert summary["duplicate_batches"] == 1
    assert "embedded" not in summary
    assert "not_requested" not in summary


def test_publication_failure_reports_sanitized_pending_and_failed_counts(
    tmp_path: Path,
) -> None:
    item, _values, fetch, _digest, _start, _end = _fixture("S2_FAILURE")
    destination = tmp_path / "collection"
    _ops(destination).sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)),
        fetch=fetch,
    )

    class FailingCatalog(_ApiCatalog):
        def ingest(self, request, *, idempotency_key):
            raise RuntimeError("/private/provider/detail")

    with pytest.raises(RuntimeError) as raised:
        publish_catalog_via_api(
            destination,
            FailingCatalog(),
            collection="ports",
            media_root=tmp_path,
        )

    message = str(raised.value)
    assert "accepted=0 persisted=0 pending=1 failed=1" in message
    assert "/private/provider/detail" not in message


def test_publish_catalog_via_api_batches_at_public_contract_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    records = [
        SpatialRecord(
            source_id=f"sentinel:item:{index:04d}",
            collection="ports",
            payload={
                "provider_item_id": f"item-{index:04d}",
                "lifecycle_state": "source_evicted",
            },
            source_locator=f"sentinel://cdse/item-{index:04d}",
        )
        for index in range(501)
    ]
    monkeypatch.setattr(
        sentinel_catalog,
        "_prepared_records",
        lambda *_args, **_kwargs: ({"verified": 501}, records, 0),
    )
    api = _ApiCatalog()

    summary = publish_catalog_via_api(tmp_path, api, collection="ports", media_root=tmp_path)

    assert [len(request.records) for request, _key in api.calls] == [500, 1]
    assert len({key for _request, key in api.calls}) == 2
    assert summary["batches"] == 2
    assert summary["accepted"] == 501
    assert summary["persisted"] == 501


def test_catalog_metadata_batches_use_public_record_limit() -> None:
    drafts = [
        CatalogRecordDraft(id=f"sentinel:item:{index:04d}", source_uri="sentinel://item")
        for index in range(1001)
    ]

    requests = _catalog_batches(drafts, collection="ports")

    assert [len(request.records) for request in requests] == [500, 500, 1]
    assert all("vector_policy" not in request.model_dump() for request in requests)


def test_catalog_batches_reject_oversized_record_after_a_pending_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sentinel_catalog, "_MAX_CATALOG_BATCH_BYTES", 800)
    drafts = [
        CatalogRecordDraft(id="sentinel:small", source_uri="sentinel://small"),
        CatalogRecordDraft(
            id="sentinel:oversized",
            source_uri="sentinel://oversized",
            metadata={"padding": "x" * 1_000},
        ),
    ]

    with pytest.raises(ValueError, match="sentinel:oversized"):
        _catalog_batches(drafts, collection="ports")


def test_record_id_canaries_are_exact_repeatable_and_deterministic() -> None:
    records = [
        SpatialRecord(source_id=value, collection="ports")
        for value in ("sentinel:a", "sentinel:b", "sentinel:c")
    ]

    selected = _selected_records(records, ("sentinel:c", "sentinel:a"))

    assert [record.source_id for record in selected] == ["sentinel:a", "sentinel:c"]
    with pytest.raises(ValueError, match="not found"):
        _selected_records(records, ("sentinel:missing",))
    with pytest.raises(ValueError, match="non-empty and unique"):
        _selected_records(records, ("sentinel:a", "sentinel:a"))


def test_publish_catalog_via_api_packs_under_encoded_request_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    records = [
        SpatialRecord(
            source_id=f"sentinel:large:{index:04d}",
            collection="ports",
            payload={
                "provider_item_id": f"item-{index:04d}",
                "lifecycle_state": "source_evicted",
                "padding": "x" * 20_000,
            },
            source_locator=f"sentinel://cdse/large-{index:04d}",
        )
        for index in range(350)
    ]
    monkeypatch.setattr(
        sentinel_catalog,
        "_prepared_records",
        lambda *_args, **_kwargs: ({"verified": 350}, records, 0),
    )
    api = _ApiCatalog()

    summary = publish_catalog_via_api(
        tmp_path,
        api,
        collection="ports",
        media_root=tmp_path,
    )

    assert summary["batches"] == 2
    assert sum(len(request.records) for request, _key in api.calls) == 350
    assert all(
        len(json.dumps(request.model_dump(mode="json"), separators=(",", ":")).encode())
        <= 6 * 1024 * 1024
        for request, _key in api.calls
    )


def test_live_record_without_recognized_manifest_fails_before_ingest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    digest = "ab" * 32
    record = SpatialRecord(
        source_id=f"sentinel:sentinel-2-l2a:item:{digest}",
        collection="ports",
        payload={"lifecycle_state": "published"},
        source_locator=f"sentinel://cdse/sentinel-2-l2a/item/{digest}",
    )
    receipt = {
        "provider_collection": "sentinel-2-l2a",
        "provider_item_id": "item",
        "inventory_sha256": digest,
        "status": "published",
        "verified": True,
        "relative_path": "item.SAFE",
        "files": [{"path": "manifest.safe", "bytes": 8}],
    }
    monkeypatch.setattr(
        sentinel_catalog,
        "_prepared_records",
        lambda *_args, **_kwargs: ({"verified": 1}, [record], 0),
    )
    monkeypatch.setattr(
        sentinel_catalog,
        "StateStore",
        lambda _destination: SimpleNamespace(iter_product_receipts=lambda: iter([receipt])),
    )
    api = _ApiCatalog()

    with pytest.raises(ValueError, match="recognized media manifest"):
        publish_catalog_via_api(tmp_path, api, collection="ports", media_root=tmp_path)

    assert api.calls == []


def test_metadata_publication_does_not_consult_legacy_vector_readiness(tmp_path: Path) -> None:
    item, _values, fetch, digest, _start, _end = _fixture("S2_READY")
    destination = tmp_path / "collection"
    _ops(destination).sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)), fetch=fetch
    )
    record_id = f"sentinel:sentinel-2-l2a:{item.provider_item_id}:{digest}"
    api = _ApiCatalog(remote=(SimpleNamespace(id=record_id, metadata={"vector_status": "ready"}),))
    summary = publish_catalog_via_api(destination, api, collection="ports", media_root=tmp_path)
    assert summary["persisted"] == 1
    assert api.browse_calls == []
    assert len(api.calls) == 1
    request = api.calls[0][0].model_dump()
    assert set(request) == {"collection", "records"}
    assert "embedded" not in summary


def test_ready_record_can_transition_to_provenance_only_metadata(
    tmp_path: Path,
) -> None:
    item, _values, fetch, digest, _start, _end = _fixture("S2_TOMBSTONE")
    destination = tmp_path / "collection"
    operations = _ops(destination)
    operations.sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)),
        fetch=fetch,
    )
    operations.prune(
        SimpleNamespace(collection_id="ports", selected_items=()),
        apply=True,
        confirmation="ports",
    )
    record_id = f"sentinel:sentinel-2-l2a:{item.provider_item_id}:{digest}"
    api = _ApiCatalog(remote=(SimpleNamespace(id=record_id, metadata={"vector_status": "ready"}),))

    summary = publish_catalog_via_api(
        destination,
        api,
        collection="ports",
        media_root=tmp_path,
    )

    assert len(api.calls) == 1
    assert "vector_policy" not in api.calls[0][0].model_dump()
    assert api.calls[0][0].records[0].media is None
    assert summary["persisted"] == 1
    assert "embedding_eligible" not in summary


def test_live_and_provenance_records_share_one_metadata_batch(
    tmp_path: Path,
) -> None:
    live_item, _live_values, live_fetch, _digest, _start, _end = _fixture("S2_LIVE")
    old_item, _old_values, old_fetch, _digest, _start, _end = _fixture("S2_OLD")
    destination = tmp_path / "collection"
    operations = _ops(destination)
    operations.sync(
        SimpleNamespace(collection_id="ports", selected_items=(live_item,)),
        fetch=live_fetch,
    )
    operations.sync(
        SimpleNamespace(collection_id="ports", selected_items=(old_item,)),
        fetch=old_fetch,
    )
    operations.prune(
        SimpleNamespace(collection_id="ports", selected_items=(live_item,)),
        apply=True,
        confirmation="ports",
    )
    api = _ApiCatalog()

    summary = publish_catalog_via_api(
        destination,
        api,
        collection="ports",
        media_root=tmp_path,
    )

    assert [len(request.records) for request, _key in api.calls] == [2]
    assert api.calls[0][0].records[0].media is not None
    assert api.calls[0][0].records[1].media is None
    assert summary["persisted"] == 2
    assert "embedded" not in summary


def test_dry_run_compares_ids_without_rewriting_state(tmp_path: Path) -> None:
    item, _values, fetch, digest, _start, _end = _fixture("S2_DRY_RUN")
    destination = tmp_path / "collection"
    _ops(destination).sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)),
        fetch=fetch,
    )
    record_id = f"sentinel:sentinel-2-l2a:{item.provider_item_id}:{digest}"
    remote = SimpleNamespace(id=record_id, metadata={"vector_status": "not_requested"})
    api = _ApiCatalog(remote=(remote,))
    state_before = {
        path.relative_to(destination): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in (destination / ".sentinel").rglob("*")
        if path.is_file()
    }

    summary = plan_catalog_via_api(
        destination,
        api,
        collection="ports",
        media_root=tmp_path,
    )

    state_after = {
        path.relative_to(destination): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in (destination / ".sentinel").rglob("*")
        if path.is_file()
    }
    assert state_after == state_before
    assert summary["dry_run"] is True
    assert summary["matching_records"] == 1
    assert summary["prospective_new_records"] == 0
    assert summary["local_id_sha256"] == summary["remote_id_sha256"]
    assert summary["planned_assets"] == {"image/jp2": 1, "inspection": 1}
    assert "planned_vector_statuses" not in summary
    assert api.calls == []


def test_catalog_preserves_evicted_and_external_provenance_without_absolute_paths(
    tmp_path: Path,
) -> None:
    item, values, fetch, _digest, _start, _end = _fixture("S2_EVICT")
    destination = tmp_path / "collection"
    operations = _ops(destination)
    plan = SimpleNamespace(collection_id="ports", selected_items=(item,))
    operations.sync(plan, fetch=fetch)
    empty = SimpleNamespace(collection_id="ports", selected_items=())
    operations.prune(empty, apply=True, confirmation="ports")

    evicted_catalog = _Catalog()
    result = publish_catalog(destination, evicted_catalog)
    assert result["records"] == 1
    evicted = evicted_catalog.records[0]
    assert evicted.payload["lifecycle_state"] == "source_evicted"
    assert "relative_path" not in evicted.payload
    assert evicted.source_checksum

    external_item, external_values, _unused, _digest, _start, _end = _fixture("S2_EXTERNAL")
    external = destination / "preexisting" / external_item.product_name
    for relative, value in external_values.items():
        path = external / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    operations.adopt(
        SimpleNamespace(
            collection_id="ports",
            selected_items=(SimpleNamespace(item=external_item, external_path=external),),
        )
    )
    external_catalog = _Catalog()
    publish_catalog(destination, external_catalog)
    external_record = next(
        record for record in external_catalog.records if "S2_EXTERNAL" in record.source_id
    )
    assert external_record.payload["ownership"] == "external"
    assert external_record.payload["relative_path"].startswith("preexisting/")
    assert not external_record.payload["relative_path"].startswith("/")
    assert str(external) not in json.dumps(external_record.payload, default=str)


def test_catalog_keeps_verified_local_source_when_provider_is_missing(tmp_path: Path) -> None:
    item, _values, fetch, _digest, _start, _end = _fixture("S2_MISSING")
    destination = tmp_path / "collection"
    operations = _ops(destination)
    operations.sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)),
        fetch=fetch,
    )
    receipt = next(operations.state.iter_product_receipts())
    receipt["status"] = "provider_missing"
    operations.state.write_product_receipt(receipt)

    catalog = _Catalog()
    publish_catalog(destination, catalog)

    record = catalog.records[0]
    assert record.payload["lifecycle_state"] == "provider_missing"
    assert record.payload["relative_path"].startswith("source/")
    assert record.source_checksum


def test_catalog_tombstones_a_previously_published_verification_failure(
    tmp_path: Path,
) -> None:
    item, _values, fetch, _digest, _start, _end = _fixture("S2_FAILED")
    destination = tmp_path / "collection"
    operations = _ops(destination)
    operations.sync(
        SimpleNamespace(collection_id="ports", selected_items=(item,)),
        fetch=fetch,
    )
    catalog = _Catalog()
    publish_catalog(destination, catalog)
    original = catalog.records[-1]
    receipt = next(operations.state.iter_product_receipts())
    safe = operations.state.destination_path(receipt["relative_path"])
    (safe / "unexpected.bin").write_bytes(b"unexpected")

    summary = publish_catalog(destination, catalog)

    replacement = catalog.records[-1]
    assert summary["records"] == 1
    assert replacement.source_id == original.source_id
    assert replacement.payload["lifecycle_state"] == "verification_failed"
    assert "relative_path" not in replacement.payload


def test_s1_manifest_with_measurements_requires_retained_manifest_without_writes(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "collection"
    safe = destination / "source" / "sentinel-1-grd" / "product.SAFE"
    safe.mkdir(parents=True)
    receipt = {
        "provider_collection": "sentinel-1-grd",
        "status": "published",
        "verified": True,
        "relative_path": "source/sentinel-1-grd/product.SAFE",
        "files": [
            {"path": "preview/quick-look.png", "bytes": 11},
            {"path": "preview/thumbnail.png", "bytes": 3},
            {"path": "measurement/scene-vh-test.tiff", "bytes": 13},
            {"path": "measurement/scene-vv-test.tiff", "bytes": 17},
        ],
    }
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))

    with pytest.raises(Sentinel1GeoreferencingError, match="manifest.safe"):
        media_manifest_from_receipt(
            receipt,
            destination=destination,
            media_root=tmp_path,
        )

    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before


def test_s1_manifest_preflight_rejects_intermediate_symlink(tmp_path: Path) -> None:
    destination = tmp_path / "collection"
    destination.mkdir()
    outside = tmp_path / "outside"
    (outside / "sentinel-1-grd" / "product.SAFE").mkdir(parents=True)
    (destination / "source").symlink_to(outside, target_is_directory=True)
    receipt = {
        "provider_collection": "sentinel-1-grd",
        "status": "published",
        "verified": True,
        "relative_path": "source/sentinel-1-grd/product.SAFE",
        "files": [{"path": "measurement/scene-vv-test.tiff", "bytes": 17}],
    }

    with pytest.raises(UnsafeDestinationError, match="symbolic link"):
        media_manifest_from_receipt(
            receipt,
            destination=destination,
            media_root=tmp_path,
        )


def test_s1_manifest_keeps_private_authoritative_annotation_association(
    tmp_path: Path,
    monkeypatch,
) -> None:
    destination = tmp_path / "collection"
    safe = destination / "product.SAFE"
    safe.mkdir(parents=True)
    (safe / "manifest.safe").write_text("manifest", encoding="utf-8")
    monkeypatch.setattr(
        sentinel_catalog,
        "associate_s1_measurements",
        lambda *_args, **_kwargs: (
            SimpleNamespace(
                measurement_path="measurement/s1a-iw-grd-vv-example.tiff",
                annotation_path="annotation/s1a-iw-grd-vv-example.xml",
            ),
        ),
    )

    manifest = media_manifest_from_receipt(
        {
            "provider_collection": "sentinel-1-grd",
            "status": "published",
            "verified": True,
            "relative_path": "product.SAFE",
            "files": [
                {"path": "manifest.safe", "bytes": 8},
                {
                    "path": "measurement/s1a-iw-grd-vv-example.tiff",
                    "bytes": 17,
                },
                {
                    "path": "annotation/s1a-iw-grd-vv-example.xml",
                    "bytes": 19,
                },
            ],
        },
        destination=destination,
        media_root=tmp_path,
    )

    assert manifest is not None
    measurement = next(asset for asset in manifest.assets if "inspection" in asset.roles)
    assert measurement.georeferencing_required is True
    assert measurement.georeferencing_annotation_path == "annotation/s1a-iw-grd-vv-example.xml"


def test_s1_complete_manifest_exposes_checksum_bound_support_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    destination = tmp_path / "collection"
    safe = destination / "S1_TEST.SAFE"
    safe.mkdir(parents=True)
    (safe / "manifest.safe").write_text("manifest", encoding="utf-8")
    measurements = {
        "VV": "measurement/s1a-iw-grd-vv-example.tiff",
        "VH": "measurement/s1a-iw-grd-vh-example.tiff",
    }
    annotations = {
        "VV": "annotation/s1a-iw-grd-vv-example.xml",
        "VH": "annotation/s1a-iw-grd-vh-example.xml",
    }
    monkeypatch.setattr(
        sentinel_catalog,
        "associate_s1_measurements",
        lambda *_args, **_kwargs: tuple(
            SimpleNamespace(measurement_path=measurements[pol], annotation_path=annotations[pol])
            for pol in ("VV", "VH")
        ),
    )
    paths = [
        "manifest.safe",
        *measurements.values(),
        *annotations.values(),
        *(
            f"annotation/calibration/{kind}-s1a-iw-grd-{pol.casefold()}-example.xml"
            for pol in ("VV", "VH")
            for kind in ("calibration", "noise")
        ),
        "annotation/rfi/rfi-s1a-iw-grd-vv-example.xml",
        "annotation/rfi/rfi-s1a-iw-grd-vh-example.xml",
    ]
    files = [
        {"path": path, "bytes": index + 1, "sha256": f"{index + 1:02x}" * 32}
        for index, path in enumerate(paths)
    ]
    files.append(
        {
            "path": "support/empty.txt",
            "bytes": 0,
            "sha256": hashlib.sha256(b"").hexdigest(),
        }
    )

    manifest = media_manifest_from_receipt(
        {
            "provider_collection": "sentinel-1-grd",
            "status": "published",
            "verified": True,
            "relative_path": "S1_TEST.SAFE",
            "safe_name": "S1_TEST.SAFE",
            "inventory_sha256": "ab" * 32,
            "tree_sha256": "cd" * 32,
            "bytes": sum(item["bytes"] for item in files),
            "files": files,
            "catalog": {"metadata": {"product:type": "GRD"}},
        },
        destination=destination,
        media_root=tmp_path,
    )

    assert manifest is not None
    assert manifest.contract_version == "2.1"
    assert manifest.completeness == "complete-safe"
    assert {asset.semantic_role for asset in manifest.assets} == {
        "annotation",
        "calibration",
        "manifest",
        "measurement",
        "noise",
        "support",
    }
    assert all(asset.sha256 and "download" in asset.roles for asset in manifest.assets)
    empty = next(asset for asset in manifest.assets if asset.relative_path == "support/empty.txt")
    assert empty.byte_size == 0
    support = [asset for asset in manifest.assets if asset.semantic_role != "measurement"]
    assert all("inspection" not in asset.roles for asset in support)
    rfi = [asset for asset in manifest.assets if asset.relative_path.startswith("annotation/rfi/")]
    assert rfi and all(asset.semantic_role == "support" for asset in rfi)


def test_s2_l1c_complete_manifest_classifies_flat_native_band_layout(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "collection"
    destination.mkdir()
    resolutions = {
        **{band: 10.0 for band in ("B02", "B03", "B04", "B08")},
        **{band: 20.0 for band in ("B05", "B06", "B07", "B11", "B12")},
    }
    paths = [
        "manifest.safe",
        "MTD_MSIL1C.xml",
        "GRANULE/L1C_TILE/MTD_TL.xml",
        "S2A_MSIL1C_TEST_N0511-ql.jpg",
        *(f"GRANULE/L1C_TILE/IMG_DATA/T00AAA_20260915T000000_{band}.jp2" for band in resolutions),
    ]
    files = [
        {"path": path, "bytes": index + 1, "sha256": f"{index + 1:02x}" * 32}
        for index, path in enumerate(paths)
    ]

    manifest = media_manifest_from_receipt(
        {
            "provider_collection": "sentinel-2-l1c",
            "status": "published",
            "verified": True,
            "relative_path": "S2A_TEST.SAFE",
            "safe_name": "S2A_MSIL1C_TEST_N0511.SAFE",
            "inventory_sha256": "ab" * 32,
            "tree_sha256": "cd" * 32,
            "bytes": sum(item["bytes"] for item in files),
            "files": files,
            "catalog": {"metadata": {"product:type": "S2MSI1C"}},
        },
        destination=destination,
        media_root=tmp_path,
    )

    assert manifest is not None
    assert manifest.completeness == "complete-safe"
    assert {
        asset.spectral_band: asset.resolution_m
        for asset in manifest.assets
        if asset.semantic_role == "measurement"
    } == resolutions
    assert {
        asset.relative_path for asset in manifest.assets if asset.semantic_role == "metadata"
    } == {"MTD_MSIL1C.xml", "GRANULE/L1C_TILE/MTD_TL.xml"}
    assert not any(asset.spectral_band == "SCL" for asset in manifest.assets)


def test_complete_inventory_rejects_partial_or_duplicate_receipt_entries() -> None:
    valid = {"path": "manifest.safe", "bytes": 1, "sha256": "ab" * 32}
    assert sentinel_catalog._receipt_files({"files": [valid, {"path": "bad", "bytes": 1}]}) == []
    assert sentinel_catalog._receipt_files({"files": [valid, dict(valid)]}) == []
    unsafe_empty = {"path": "../empty", "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
    assert sentinel_catalog._receipt_files({"files": [valid, unsafe_empty]}) == []
    assert sentinel_catalog._receipt_files({"files": [valid, "malformed"]}) == []


def test_legacy_s1_preview_uses_only_canonical_preview_names(tmp_path: Path) -> None:
    destination = tmp_path / "collection"
    destination.mkdir()
    manifest = media_manifest_from_receipt(
        {
            "provider_collection": "sentinel-1-grd",
            "status": "published",
            "verified": True,
            "relative_path": "product.SAFE",
            "files": [
                {"path": "preview/other.png", "bytes": 2},
                {"path": "preview/thumbnail.png", "bytes": 3},
            ],
        },
        destination=destination,
        media_root=tmp_path,
    )

    assert manifest is not None
    assert [asset.relative_path for asset in manifest.assets] == ["preview/thumbnail.png"]
    assert manifest.contract_version == "2.0"


def test_s2_manifest_indexes_primary_bands_with_collision_safe_ids(tmp_path: Path) -> None:
    destination = tmp_path / "collection"
    (destination / "product.SAFE").mkdir(parents=True)
    receipt = {
        "provider_collection": "sentinel-2-l2a",
        "status": "adopted",
        "verified": True,
        "relative_path": "product.SAFE",
        "safe_name": "S2_TEST.SAFE",
        "files": [
            {"path": "S2_TEST-ql.jpg", "bytes": 10},
            {"path": "GRANULE/G1/IMG_DATA/R20m/G1_TCI_20m.jp2", "bytes": 20},
            {"path": "GRANULE/G2/IMG_DATA/R20m/G2_TCI_20m.jp2", "bytes": 21},
            {"path": "GRANULE/G1/IMG_DATA/R10m/G1_B04_10m.jp2", "bytes": 22},
            {"path": "GRANULE/G1/IMG_DATA/R20m/G1_SCL_20m.jp2", "bytes": 23},
            {"path": "GRANULE/G1/QI_DATA/MSK_CLASSI_B00.jp2", "bytes": 24},
        ],
    }

    before = sorted(
        (path.relative_to(tmp_path), path.lstat().st_size) for path in tmp_path.rglob("*")
    )
    manifest = media_manifest_from_receipt(
        receipt,
        destination=destination,
        media_root=tmp_path,
    )

    assert manifest is not None
    assert len(manifest.assets) == 4
    assert len({asset.id for asset in manifest.assets}) == 4
    inspection = [asset for asset in manifest.assets if "inspection" in asset.roles]
    assert [asset.spectral_band for asset in inspection] == [None, None, "B04"]
    assert manifest.default_inspection_asset_id == inspection[0].id
    assert all("SCL" not in asset.relative_path for asset in manifest.assets)
    assert (
        sorted((path.relative_to(tmp_path), path.lstat().st_size) for path in tmp_path.rglob("*"))
        == before
    )


def test_s2_manifest_uses_preview_when_only_b04_inspection_is_available(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "collection"
    destination.mkdir()

    manifest = media_manifest_from_receipt(
        {
            "provider_collection": "sentinel-2-l2a",
            "status": "published",
            "verified": True,
            "relative_path": "S2_TEST.SAFE",
            "safe_name": "S2_TEST.SAFE",
            "files": [
                {"path": "S2_TEST-ql.jpg", "bytes": 10},
                {"path": "GRANULE/G1/IMG_DATA/R10m/G1_B04_10m.jp2", "bytes": 22},
            ],
        },
        destination=destination,
        media_root=tmp_path,
    )

    assert manifest is not None
    assert manifest.default_inspection_asset_id is None
    assert manifest.preview_asset_id == manifest.assets[0].id
    assert manifest.assets[1].spectral_band == "B04"
    assert "inspection" in manifest.assets[1].roles


def test_s2_manifest_rejects_b04_only_product(tmp_path: Path) -> None:
    destination = tmp_path / "collection"
    destination.mkdir()

    manifest = media_manifest_from_receipt(
        {
            "provider_collection": "sentinel-2-l2a",
            "status": "published",
            "verified": True,
            "relative_path": "S2_TEST.SAFE",
            "safe_name": "S2_TEST.SAFE",
            "files": [
                {"path": "GRANULE/G1/IMG_DATA/R10m/G1_B04_10m.jp2", "bytes": 22},
            ],
        },
        destination=destination,
        media_root=tmp_path,
    )

    assert manifest is None


def test_manifest_preserves_existing_quicklook_for_preview_only_product(tmp_path: Path) -> None:
    destination = tmp_path / "collection"
    destination.mkdir()
    manifest = media_manifest_from_receipt(
        {
            "provider_collection": "sentinel-1-grd",
            "status": "published",
            "verified": True,
            "relative_path": "product.SAFE",
            "files": [{"path": "preview/quick-look.png", "bytes": 11}],
        },
        destination=destination,
        media_root=tmp_path,
    )

    assert manifest is not None
    assert manifest.preview_asset_id == manifest.assets[0].id
    assert manifest.default_inspection_asset_id is None


@pytest.mark.parametrize("status", ["source_evicted", "verification_failed"])
def test_manifest_is_removed_for_non_local_lifecycle(tmp_path: Path, status: str) -> None:
    destination = tmp_path / "collection"
    destination.mkdir()
    assert (
        media_manifest_from_receipt(
            {
                "provider_collection": "sentinel-1-grd",
                "status": status,
                "verified": False,
                "relative_path": "product.SAFE",
                "files": [
                    {"path": "measurement/scene-vv-test.tiff", "bytes": 17},
                ],
            },
            destination=destination,
            media_root=tmp_path,
        )
        is None
    )
