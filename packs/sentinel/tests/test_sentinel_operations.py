# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from geonemo.packs.sentinel.operations import (
    SentinelOperationError,
    SentinelOperations,
    TransferResponse,
)
from geonemo.packs.sentinel.planner import AssetInventory, DiscoveryItem
from geonemo.packs.sentinel.state import (
    StateStore,
    UnsafeDestinationError,
    revision_key,
    safe_relative_path,
)

FOOTPRINT = {
    "type": "Polygon",
    "coordinates": [[[50.0, 24.0], [51.0, 24.0], [51.0, 25.0], [50.0, 25.0], [50.0, 24.0]]],
}


def _item(
    item_id: str,
    day: int,
    *,
    manifest: bytes = b"<manifest/>",
    measurement: bytes = b"radar-data",
    inventory: str | None = None,
) -> tuple[DiscoveryItem, dict[str, bytes]]:
    digest = inventory or (f"{day:02x}" * 32)
    values = {"manifest.safe": manifest, "measurement/data.bin": measurement}
    assets = tuple(
        AssetInventory(
            key=key,
            href=f"s3://private-bucket/private-prefix/{key}?signature=secret",
            size_bytes=len(value),
            checksum=f"etag-{item_id}-{key}",
            checksum_algorithm="s3-etag-resume-validator",
            metadata={"etag": f"etag-{item_id}-{key}", "token": "never-persist"},
        )
        for key, value in values.items()
    )
    acquired = datetime(2026, 8, day, 12, tzinfo=UTC)
    item = DiscoveryItem(
        provider_item_id=item_id,
        provider_collection="sentinel-1-grd",
        mission="sentinel-1",
        acquisition_start=acquired,
        acquisition_end=acquired.replace(hour=12, minute=5),
        footprint=FOOTPRINT,
        assets=assets,
        platform="sentinel-1a",
        product_name=f"{item_id}.SAFE",
        product_type="GRD",
        polarizations=("VV",),
        properties={
            "inventory_sha256": digest,
            "stac": {
                "geometry": FOOTPRINT,
                "properties": {
                    "datetime": acquired.isoformat(),
                    "platform": "sentinel-1a",
                    "instruments": ["c-sar"],
                    "sar:polarizations": ["VV"],
                    "product:type": "GRD",
                },
            },
        },
    )
    return item, values


def _plan(*items: object, collection_id: str = "maritime-gulf") -> SimpleNamespace:
    return SimpleNamespace(collection_id=collection_id, selected_items=tuple(items))


def _group_plan(
    group_id: str,
    *items: object,
    collection_id: str = "maritime-gulf",
) -> SimpleNamespace:
    return SimpleNamespace(
        collection_id=collection_id,
        selected_groups=(SimpleNamespace(group_id=group_id, items=tuple(items)),),
    )


def _operations(destination: Path) -> SentinelOperations:
    return SentinelOperations(
        destination,
        minimum_headroom_bytes=0,
        minimum_headroom_fraction=0,
        minimum_headroom_inodes=0,
    )


def _fetch(values: dict[str, bytes], calls: list[tuple[str, int]] | None = None):
    def fetch(asset: AssetInventory, *, offset: int, validator: str | None):
        if calls is not None:
            calls.append((asset.key, offset))
        assert validator == asset.metadata["etag"]
        value = values[asset.key]
        return TransferResponse(
            value[offset:],
            start_offset=offset,
            validator=validator,
            total_size=len(value),
        )

    return fetch


def test_state_layout_and_destination_contract(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "collection")

    assert store.root == store.destination / ".sentinel"
    assert {path.name for path in store.root.iterdir()} >= {
        "collection.json",
        "requests",
        "plans",
        "items",
        "runs",
        "locks",
        "prune-receipts",
        "staging",
    }
    relative = store.owned_relative_path(
        "sentinel-1-grd",
        "S1_ITEM",
        acquired_at="2026-08-17T12:00:00Z",
        inventory_hash="ab" * 32,
        safe_name="S1_NATIVE.SAFE",
    )
    assert relative.as_posix() == (
        "source/sentinel-1-grd/2026/08/17/S1_ITEM/" + "ab" * 32 + "/S1_NATIVE.SAFE"
    )
    for unsafe in ("../escape", "/absolute", "a\\b", "a//b", "a/./b"):
        with pytest.raises(UnsafeDestinationError):
            safe_relative_path(unsafe)


def test_sync_resumes_part_and_atomically_publishes_safe(tmp_path: Path) -> None:
    item, values = _item("S1_RESUME", 17)
    operations = _operations(tmp_path / "collection")
    first = True

    def interrupted(asset: AssetInventory, *, offset: int, validator: str | None):
        nonlocal first
        value = values[asset.key]
        if asset.key == "measurement/data.bin" and first:
            first = False

            def body():
                yield value[:4]
                raise OSError("interrupted")

            return TransferResponse(
                body(), start_offset=0, validator=validator, total_size=len(value)
            )
        return TransferResponse(
            value[offset:], start_offset=offset, validator=validator, total_size=len(value)
        )

    with pytest.raises(OSError, match="interrupted"):
        operations.sync(_plan(item), fetch=interrupted)

    revision = revision_key(
        item.provider_collection,
        item.provider_item_id,
        item.properties["inventory_sha256"],
    )
    part = operations.state.staging_path(revision) / "measurement" / "data.bin.part"
    assert part.read_bytes() == values["measurement/data.bin"][:4]

    calls: list[tuple[str, int]] = []
    result = operations.sync(_plan(item), fetch=_fetch(values, calls))

    assert result["published"] == 1
    assert ("measurement/data.bin", 4) in calls
    receipt = operations.state.read_product_receipt(revision)
    assert receipt is not None and receipt["status"] == "published"
    published = operations.state.destination_path(receipt["relative_path"])
    assert published.name == "S1_RESUME.SAFE"
    assert (published / "manifest.safe").read_bytes() == values["manifest.safe"]
    assert not list(published.rglob("*.part"))
    encoded = json.dumps(receipt)
    assert "signature=secret" not in encoded
    assert "never-persist" not in encoded
    assert operations.verify(full=True)["failed"] == 0


def test_sync_retries_interrupted_stream_from_durable_part(tmp_path: Path) -> None:
    item, values = _item("S1_STREAM_RETRY", 17)
    operations = SentinelOperations(
        tmp_path / "collection",
        minimum_headroom_bytes=0,
        minimum_headroom_fraction=0,
        minimum_headroom_inodes=0,
        transfer_attempts=2,
    )
    failed = False
    offsets: list[int] = []

    def fetch(asset: AssetInventory, *, offset: int, validator: str | None):
        nonlocal failed
        offsets.append(offset)
        value = values[asset.key]
        if asset.key == "measurement/data.bin" and not failed:
            failed = True

            def body():
                yield value[:4]
                raise OSError("temporary stream interruption")

            return TransferResponse(body(), 0, validator, len(value))
        return TransferResponse(value[offset:], offset, validator, len(value))

    result = operations.sync(_plan(item), fetch=fetch)

    assert result["published"] == 1
    assert 4 in offsets


def test_sync_rejects_symlinked_revision_staging_root(tmp_path: Path) -> None:
    item, values = _item("S1_STAGE_LINK", 17)
    operations = _operations(tmp_path / "collection")
    revision = revision_key(
        item.provider_collection,
        item.provider_item_id,
        item.properties["inventory_sha256"],
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    operations.state.staging_path(revision).symlink_to(outside, target_is_directory=True)

    with pytest.raises(SentinelOperationError, match="staging revision"):
        operations.sync(_plan(item), fetch=_fetch(values))
    assert list(outside.iterdir()) == []


def test_sync_requires_manifest_and_returns_capacity_blocked(tmp_path: Path) -> None:
    item, values = _item("S1_NO_MANIFEST", 17)
    bad = item.model_copy(
        update={"assets": tuple(asset for asset in item.assets if asset.key != "manifest.safe")}
    )
    with pytest.raises(SentinelOperationError, match="manifest.safe"):
        _operations(tmp_path / "missing-manifest").sync(_plan(bad), fetch=_fetch(values))

    blocked = SentinelOperations(
        tmp_path / "capacity",
        minimum_headroom_bytes=10**30,
        minimum_headroom_fraction=0,
        minimum_headroom_inodes=0,
    ).sync(_plan(item), fetch=_fetch(values))
    assert blocked["status"] == "capacity_blocked"
    assert blocked["required_bytes"] == sum(len(value) for value in values.values())


def test_adoption_is_external_and_requires_exact_planned_inventory(tmp_path: Path) -> None:
    item, values = _item("S1_ADOPT", 16)
    destination = tmp_path / "collection"
    external = destination / "preexisting" / item.product_name
    for relative, value in values.items():
        path = external / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    candidate = SimpleNamespace(item=item, external_path=external)
    operations = _operations(destination)

    result = operations.adopt(_plan(candidate))

    assert result["adopted"] == 1
    receipt = next(operations.state.iter_product_receipts())
    assert receipt["storage_kind"] == "external"
    assert receipt["status"] == "adopted"
    assert external.is_dir()

    manifest = external / "manifest.safe"
    manifest.write_bytes(b"!" * len(values["manifest.safe"]))
    refreshed = operations.adopt(_plan(candidate))
    assert refreshed["adopted"] == 1
    assert refreshed["skipped"] == 0
    refreshed_receipt = next(
        item
        for item in operations.state.iter_product_receipts()
        if item["provider_item_id"] == "S1_ADOPT"
    )
    assert refreshed_receipt["files"][0]["sha256"]

    changed, _ = _item("S1_CHANGED", 15, measurement=b"different")
    conflict = SimpleNamespace(item=changed, external_path=external)
    with pytest.raises(SentinelOperationError, match="path/size inventory"):
        operations.adopt(_plan(conflict))
    conflict_receipt = next(
        receipt
        for receipt in operations.state.iter_product_receipts()
        if receipt["provider_item_id"] == "S1_CHANGED"
    )
    assert conflict_receipt["status"] == "identity_conflict"
    assert conflict_receipt["verified"] is False
    assert external.is_dir()


def test_adoption_respects_logical_storage_cap(tmp_path: Path) -> None:
    item, values = _item("S1_ADOPT_CAP", 16)
    destination = tmp_path / "collection"
    external = destination / "preexisting" / item.product_name
    for relative, value in values.items():
        path = external / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    operations = _operations(destination)

    result = operations.adopt(
        _plan(SimpleNamespace(item=item, external_path=external)),
        maximum_bytes=sum(map(len, values.values())) - 1,
    )

    assert result["status"] == "capacity_blocked"
    assert result["adopted"] == 0
    assert list(operations.state.iter_product_receipts()) == []


def test_provider_missing_owned_product_can_be_confirmed_pruned(tmp_path: Path) -> None:
    item, values = _item("S1_PROVIDER_MISSING", 11)
    operations = _operations(tmp_path / "collection")
    operations.sync(_plan(item), fetch=_fetch(values))
    receipt = next(operations.state.iter_product_receipts())
    receipt["status"] = "provider_missing"
    operations.state.write_product_receipt(receipt)

    dry_run = operations.prune(_plan(), apply=False)
    assert dry_run["eligible"] == 1
    applied = operations.prune(
        _plan(),
        apply=True,
        confirmation="maritime-gulf",
    )
    assert applied["pruned"] == 1


def test_prune_never_splits_a_persisted_acquisition_group(tmp_path: Path) -> None:
    first, first_values = _item("S1_GROUP_FIRST", 10)
    second, second_values = _item("S1_GROUP_SECOND", 10)
    operations = _operations(tmp_path / "collection")
    values = {**first_values, **second_values}
    operations.sync(_group_plan("datatake-42", first, second), fetch=_fetch(values))

    dry_run = operations.prune(_plan(first), apply=False)

    assert dry_run["eligible"] == 0
    assert dry_run["eligible_products"] == 0


def test_verify_detects_tamper_and_prune_is_guarded_oldest_first(tmp_path: Path) -> None:
    old, old_values = _item("S1_OLD", 14)
    new, new_values = _item("S1_NEW", 18)
    operations = _operations(tmp_path / "collection")

    operations.sync(_plan(old), fetch=_fetch(old_values))
    operations.sync(_plan(new), fetch=_fetch(new_values))
    dry_run = operations.prune(_plan(new), apply=False)

    assert dry_run["eligible"] == 1
    assert dry_run["items"][0]["provider_item_id"] == "S1_OLD"
    assert dry_run["items"][0]["files"][0]["sha256"]
    with pytest.raises(SentinelOperationError, match="collection_id"):
        operations.prune(_plan(new), apply=True, confirmation="wrong")

    applied = operations.prune(_plan(new), apply=True, confirmation="maritime-gulf")
    assert applied["pruned"] == 1
    old_receipt = next(
        receipt
        for receipt in operations.state.iter_product_receipts()
        if receipt["provider_item_id"] == "S1_OLD"
    )
    assert old_receipt["status"] == "source_evicted"
    assert not operations.state.destination_path(old_receipt["relative_path"]).exists()

    new_receipt = next(
        receipt
        for receipt in operations.state.iter_product_receipts()
        if receipt["provider_item_id"] == "S1_NEW"
    )
    product = operations.state.destination_path(new_receipt["relative_path"])
    (product / "measurement" / "data.bin").write_bytes(b"tampered")
    verification = operations.verify(full=False)
    assert verification["failed"] == 1
    assert operations.state.read_product_receipt(new_receipt["product_key"])["status"] == (
        "verification_failed"
    )


def test_verify_and_prune_reject_untracked_safe_contents(tmp_path: Path) -> None:
    item, values = _item("S1_EXTRA", 13)
    operations = _operations(tmp_path / "collection")
    operations.sync(_plan(item), fetch=_fetch(values))
    receipt = next(operations.state.iter_product_receipts())
    safe = operations.state.destination_path(receipt["relative_path"])
    (safe / "unexpected.bin").write_bytes(b"untracked")

    with pytest.raises(SentinelOperationError, match="file set changed"):
        operations.prune(
            _plan(collection_id="maritime-gulf"),
            apply=True,
            confirmation="maritime-gulf",
        )
    assert safe.is_dir()
    verification = operations.verify(full=True)
    assert verification["failed"] == 1
    assert verification["failures"] == [receipt["product_key"]]


def test_sync_never_recertifies_tampered_existing_owned_safe(tmp_path: Path) -> None:
    item, values = _item("S1_EXISTING", 12)
    operations = _operations(tmp_path / "collection")
    operations.sync(_plan(item), fetch=_fetch(values))
    receipt = next(operations.state.iter_product_receipts())
    safe = operations.state.destination_path(receipt["relative_path"])
    measurement = safe / "measurement" / "data.bin"
    measurement.write_bytes(b"x" * len(values["measurement/data.bin"]))
    receipt["verified"] = False
    operations.state.write_product_receipt(receipt)

    with pytest.raises(SentinelOperationError, match="SHA256 changed"):
        operations.sync(_plan(item), fetch=_fetch(values))
    assert measurement.read_bytes() != values["measurement/data.bin"]
