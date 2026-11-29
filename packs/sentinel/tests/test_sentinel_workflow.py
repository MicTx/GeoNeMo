# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import fcntl
import json
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from geonemo.packs.sentinel import workflow
from geonemo.packs.sentinel.cdse import (
    CdseS3SafeLocation,
    CdseSafeInventory,
    CdseSafeObject,
    CdseStacItem,
)
from geonemo.packs.sentinel.operations import TransferError
from geonemo.packs.sentinel.request import ResolvedTimeRange
from geonemo.packs.sentinel.settings import SentinelSettings
from geonemo.packs.sentinel.state import StateStore, atomic_write_json


class _S3:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        prefix = kwargs["Prefix"]
        return {
            "Name": "eodata",
            "Prefix": prefix,
            "KeyCount": 2,
            "IsTruncated": False,
            "Contents": [
                {"Key": f"{prefix}manifest.safe", "Size": 10, "ETag": '"manifest"'},
                {
                    "Key": f"{prefix}measurement/vv.tiff",
                    "Size": 90,
                    "ETag": '"measurement"',
                },
            ],
        }


def test_s3_fetcher_rejects_ignored_range_and_head_get_race() -> None:
    asset = SimpleNamespace(
        size_bytes=10,
        checksum='"planned"',
        metadata={"bucket": "eodata", "remote_key": "example.SAFE/manifest.safe"},
    )

    class IgnoredRange:
        def head_object(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ContentLength": 10, "ETag": '"planned"'}

        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["IfMatch"] == '"planned"'
            return {"Body": BytesIO(b"0123456789"), "ETag": '"planned"'}

    with pytest.raises(TransferError, match="did not honor"):
        workflow._s3_fetcher(IgnoredRange(), max_attempts=1)(
            asset,
            offset=4,
            validator='"planned"',
        )

    class ChangedObject(IgnoredRange):
        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["IfMatch"] == '"planned"'
            return {"Body": BytesIO(b"0123456789"), "ETag": '"changed"'}

    with pytest.raises(TransferError, match="changed between"):
        workflow._s3_fetcher(ChangedObject(), max_attempts=1)(
            asset,
            offset=0,
            validator='"planned"',
        )

    class TransientThenSuccess(IgnoredRange):
        calls = 0

        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                raise OSError("temporary throttle")
            return {
                "Body": BytesIO(b"0123456789"),
                "ETag": kwargs["IfMatch"],
            }

    transient = TransientThenSuccess()
    response = workflow._s3_fetcher(transient, max_attempts=2, sleep=lambda _delay: None)(
        asset,
        offset=0,
        validator='"planned"',
    )
    assert response.body.read() == b"0123456789"
    assert transient.calls == 2


def test_sentinel_2_search_preserves_full_items_with_provider_page_cap(
    tmp_path: Path,
) -> None:
    request_path = tmp_path / "request.yaml"
    _request(request_path)
    request = workflow.load_request(request_path)
    body = workflow._search_body(
        request,
        request.resolve_time(),
        "sentinel-2-l2a",
        page_size=500,
        changed_after=None,
        cutoff=datetime(2026, 8, 19, tzinfo=UTC),
    )

    assert body["limit"] == 100
    assert "fields" not in body


def test_full_discovery_presence_only_reconciles_current_rolling_window(
    tmp_path: Path,
) -> None:
    store = StateStore(tmp_path / "collection")
    request_revision = "ab" * 32
    directory = store.requests / request_revision / "discovery" / "sentinel-1-grd"
    for item_id, acquired in (
        ("old", "2026-07-01T00:00:00Z"),
        ("current", "2026-08-18T00:00:00Z"),
    ):
        atomic_write_json(
            directory / f"{item_id}.json",
            {
                "provider_item_id": item_id,
                "stac": {"properties": {"datetime": acquired}},
            },
        )
    time_range = ResolvedTimeRange(
        start=datetime(2026, 8, 12, tzinfo=UTC),
        end=datetime(2026, 8, 19, tzinfo=UTC),
        mode="rolling",
    )

    assert workflow._known_discovery_ids(
        store,
        request_revision,
        "sentinel-1-grd",
        time_range,
    ) == {"current"}


def test_programmatic_planning_rejects_naive_as_of(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    request_path = tmp_path / "request.yaml"
    _request(request_path)
    settings = SentinelSettings(
        roots=[root],
        s3_access_key="unused",
        s3_secret_key="unused",
    )
    with pytest.raises(ValueError, match="timezone"):
        workflow.build_plan(
            request_path,
            destination=root / "collection",
            output=None,
            audit=False,
            settings=settings,
            as_of=datetime(2026, 8, 19),
        )


def test_catalog_destination_uses_public_service_client_without_database_runtime(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    destination = root / "collection"
    store = StateStore(destination)
    collection = json.loads(store.collection_file.read_text(encoding="utf-8"))
    collection["collection_id"] = "ports"
    atomic_write_json(store.collection_file, collection)
    settings = SentinelSettings(roots=[root], media_root=root)
    service_client = SimpleNamespace(catalog=SimpleNamespace())

    result = workflow.catalog_destination(
        destination,
        settings=settings,
        service_client=service_client,
    )

    assert result == {
        "collection_id": "ports",
        "verified": 0,
        "available_records": 0,
        "records": 0,
        "accepted": 0,
        "persisted": 0,
        "skipped": 0,
        "batches": 0,
        "completed_batches": 0,
        "duplicate_batches": 0,
        "warnings": 0,
        "pending": 0,
        "failed": 0,
    }


def test_catalog_destination_dry_run_does_not_rewrite_local_state(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    destination = root / "collection"
    store = StateStore(destination)
    collection = json.loads(store.collection_file.read_text(encoding="utf-8"))
    collection["collection_id"] = "ports"
    atomic_write_json(store.collection_file, collection)
    settings = SentinelSettings(roots=[root], media_root=root)
    catalog = SimpleNamespace(
        browse=lambda _request: SimpleNamespace(items=(), next_cursor=None, total=0)
    )
    before = {
        path.relative_to(destination): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in (destination / ".sentinel").rglob("*")
        if path.is_file()
    }

    result = workflow.catalog_destination(
        destination,
        settings=settings,
        service_client=SimpleNamespace(catalog=catalog),
        dry_run=True,
    )

    after = {
        path.relative_to(destination): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in (destination / ".sentinel").rglob("*")
        if path.is_file()
    }
    assert after == before
    assert result["dry_run"] is True
    assert result["local_id_sha256"] == result["remote_id_sha256"]


def test_planning_holds_exclusive_destination_lock(monkeypatch, tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    request_path = tmp_path / "request.yaml"
    _request(request_path)
    settings = SentinelSettings(
        roots=[root],
        s3_access_key="unused",
        s3_secret_key="unused",
    )

    def assert_locked(*_args: Any, destination: Path, **_kwargs: Any) -> dict[str, Any]:
        lock_path = StateStore(destination).locks / "operations.lock"
        with lock_path.open("a+b") as stream:
            with pytest.raises(BlockingIOError):
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return {"status": "locked"}

    monkeypatch.setattr(workflow, "_build_plan_locked", assert_locked)

    assert workflow.build_plan(
        request_path,
        destination=root / "collection",
        output=None,
        audit=False,
        settings=settings,
    ) == {"status": "locked"}


def _request(
    path: Path,
    *,
    maximum: str = "1TB",
    product_filter: bool = False,
) -> None:
    product_types = "    product_types: [GRD]\n" if product_filter else ""
    path.write_text(
        f"""
schema: geonemo-sentinel-request/v1
collection_id: sample-region-latest
aoi:
  bbox: [55, 25, 57, 27]
time:
  start: 2026-08-01T00:00:00Z
  end: 2026-08-19T00:00:00Z
missions:
  sentinel_1:
    enabled: true
{product_types}  sentinel_2:
    enabled: false
storage:
  maximum: {maximum}
""".lstrip(),
        encoding="utf-8",
    )


def test_build_plan_records_raw_discovery_exact_inventory_and_watermark(
    monkeypatch,
    tmp_path: Path,
) -> None:
    requests: list[dict[str, Any]] = []
    prefix = "Sentinel-1/SAR/GRD/2026/08/18/EXAMPLE.SAFE/"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": "S1-EXAMPLE",
                        "collection": "sentinel-1-grd",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[55, 25], [57, 25], [57, 27], [55, 27], [55, 25]]],
                        },
                        "properties": {
                            "datetime": "2026-08-18T12:00:00Z",
                            "published": "2026-08-18T13:00:00Z",
                            "platform": "sentinel-1c",
                            "sat:absolute_orbit": 123,
                            "sat:orbit_state": "ascending",
                            "product:type": "GRD",
                            "sar:polarizations": ["VV"],
                        },
                        "links": [
                            {
                                "rel": "enclosure",
                                "href": f"s3://eodata/{prefix}",
                                "type": "application/x-directory",
                            }
                        ],
                        "assets": {},
                    }
                ],
                "links": [],
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    s3 = _S3()
    monkeypatch.setattr(workflow, "_provider_clients", lambda _settings: (http_client, s3))
    root = tmp_path / "root"
    root.mkdir()
    request_path = tmp_path / "request.yaml"
    output = tmp_path / "plan.json"
    _request(request_path, product_filter=True)
    settings = SentinelSettings(
        roots=[root],
        s3_access_key="unused",
        s3_secret_key="unused",
        minimum_headroom_bytes=0,
    )

    result = workflow.build_plan(
        request_path,
        destination=root / "sample-region",
        output=output,
        audit=False,
        settings=settings,
        as_of=datetime(2026, 8, 19, tzinfo=UTC),
    )

    assert result["selected"]["byte_count"] == 100
    plan_id, plan = workflow.load_plan(output)
    assert plan_id == result["plan_id"]
    assert plan.selected_totals.item_count == 1
    assert plan.selected_items[0].properties["stac"]["id"] == "S1-EXAMPLE"
    assert len(s3.calls) == 1
    state = json.loads((root / "sample-region" / ".sentinel" / "collection.json").read_text())
    assert state["collection_id"] == "sample-region-latest"
    channels = state["watermarks"][plan.request_sha256]["sentinel-1-grd"]
    assert channels.keys() == {"published", "updated"}
    assert requests[0]["collections"] == ["sentinel-1-grd"]
    assert requests[0]["query"]["product:type"] == {"eq": "GRD"}

    def incremental_handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"features": [], "links": []})

    second_http = httpx.Client(transport=httpx.MockTransport(incremental_handler))
    monkeypatch.setattr(
        workflow,
        "_provider_clients",
        lambda _settings: (second_http, _S3()),
    )
    updated = workflow.build_plan(
        request_path,
        destination=root / "sample-region",
        output=tmp_path / "second-plan.json",
        audit=False,
        settings=settings,
        as_of=datetime(2026, 8, 20, tzinfo=UTC),
    )
    published = requests[1]["query"]["published"]
    assert updated["selected"]["item_count"] == 1
    assert published["gte"] == workflow._timestamp(
        datetime(2026, 8, 19, tzinfo=UTC) - timedelta(hours=72)
    )
    assert published["lt"] == workflow._timestamp(datetime(2026, 8, 20, tzinfo=UTC))
    modified = requests[2]["query"]["updated"]
    assert modified == published


def test_discovery_records_are_immutable_per_provider_revision(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "collection")
    raw = {
        "type": "Feature",
        "id": "revisioned",
        "collection": "sentinel-1-grd",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[55, 25], [56, 25], [56, 26], [55, 26], [55, 25]]],
        },
        "properties": {"datetime": "2026-08-18T00:00:00Z"},
        "assets": {},
    }
    item = CdseStacItem("revisioned", "sentinel-1-grd", raw, ())
    location = CdseS3SafeLocation(
        "eodata",
        "example.SAFE/",
        "s3://eodata/example.SAFE/",
        "enclosure",
    )

    def inventory(etag: str) -> CdseSafeInventory:
        return CdseSafeInventory(
            location,
            (
                CdseSafeObject(
                    "eodata",
                    "example.SAFE/manifest.safe",
                    "manifest.safe",
                    10,
                    etag,
                    None,
                    (),
                    {},
                ),
            ),
            1,
        )

    workflow._record_discovery(store, "ab" * 32, item, inventory('"first"'))
    workflow._record_discovery(store, "ab" * 32, item, inventory('"second"'))
    directory = store.requests / ("ab" * 32) / "discovery" / "sentinel-1-grd"

    assert len(list(directory.glob("*.record.json"))) == 2
    assert len(list(directory.glob("*.current.json"))) == 1
    current = workflow._recorded_discovery_items(
        store,
        "ab" * 32,
        "sentinel-1-grd",
    )
    assert len(current) == 1
    assert current[0].assets[0].checksum == '"second"'


def test_reappearing_changed_inventory_supersedes_provider_missing(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "collection")
    key = "sentinel-1-grd:item:" + "aa" * 32
    store.write_product_receipt(
        {
            "product_key": key,
            "provider_collection": "sentinel-1-grd",
            "provider_item_id": "item",
            "inventory_sha256": "aa" * 32,
            "status": "provider_missing",
            "provider_missing_at": "2026-08-18T00:00:00Z",
        }
    )

    workflow._reconcile_provider_presence(
        store,
        "sentinel-1-grd",
        {"item": "bb" * 32},
        missing=set(),
    )

    receipt = store.read_product_receipt(key)
    assert receipt is not None
    assert receipt["status"] == "superseded"
    assert receipt["superseded_by_inventory_sha256"] == "bb" * 32
    assert "provider_missing_at" not in receipt


def test_sync_executes_immutable_plan_through_validated_s3_fetch(
    monkeypatch,
    tmp_path: Path,
) -> None:
    prefix = "Sentinel-1/SAR/GRD/2026/08/18/EXAMPLE.SAFE/"
    values = {
        f"{prefix}manifest.safe": b"0123456789",
        f"{prefix}measurement/vv.tiff": b"v" * 90,
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "features": [
                    {
                        "type": "Feature",
                        "id": "S1-EXAMPLE",
                        "collection": "sentinel-1-grd",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[55, 25], [57, 25], [57, 27], [55, 27], [55, 25]]],
                        },
                        "properties": {
                            "datetime": "2026-08-18T12:00:00Z",
                            "platform": "sentinel-1c",
                            "sat:absolute_orbit": 123,
                            "sat:orbit_state": "ascending",
                        },
                        "links": [{"rel": "enclosure", "href": f"s3://eodata/{prefix}"}],
                        "assets": {},
                    }
                ],
                "links": [],
            },
        )

    class TransferS3(_S3):
        def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            assert Bucket == "eodata"
            validator = '"manifest"' if Key.endswith("manifest.safe") else '"measurement"'
            return {"ContentLength": len(values[Key]), "ETag": validator}

        def get_object(
            self,
            *,
            Bucket: str,
            Key: str,
            Range: str | None = None,
            IfMatch: str | None = None,
            VersionId: str | None = None,
        ) -> dict[str, Any]:
            assert Bucket == "eodata"
            offset = int(Range.removeprefix("bytes=").removesuffix("-")) if Range else 0
            validator = '"manifest"' if Key.endswith("manifest.safe") else '"measurement"'
            assert IfMatch == validator
            assert VersionId is None
            response: dict[str, Any] = {
                "Body": BytesIO(values[Key][offset:]),
                "ETag": validator,
            }
            if Range:
                response["ContentRange"] = (
                    f"bytes {offset}-{len(values[Key]) - 1}/{len(values[Key])}"
                )
            return response

        def close(self) -> None:
            return None

    root = tmp_path / "root"
    root.mkdir()
    request_path = tmp_path / "request.yaml"
    output = tmp_path / "plan.json"
    _request(request_path)
    settings = SentinelSettings(
        roots=[root],
        s3_access_key="unused",
        s3_secret_key="unused",
        minimum_headroom_bytes=0,
    )
    planning_s3 = TransferS3()
    planning_http = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        workflow,
        "_provider_clients",
        lambda _settings: (planning_http, planning_s3),
    )
    workflow.build_plan(
        request_path,
        destination=root / "sample-region",
        output=output,
        audit=False,
        settings=settings,
    )

    class CloseOnly:
        def close(self) -> None:
            return None

    transfer_s3 = TransferS3()
    monkeypatch.setattr(
        workflow,
        "_provider_clients",
        lambda _settings: (CloseOnly(), transfer_s3),
    )
    publication_calls: list[dict[str, object]] = []

    def publish_after_sync(destination: Path, **kwargs) -> dict[str, object]:
        publication_calls.append({"destination": destination, **kwargs})
        duplicate = len(publication_calls) > 1
        return {
            "records": 1,
            "embedded": 0 if duplicate else 1,
            "completed_batches": 0 if duplicate else 1,
            "duplicate_batches": 1 if duplicate else 0,
        }

    monkeypatch.setattr(workflow, "catalog_destination", publish_after_sync)
    service_client = object()
    result = workflow.sync_plan(
        output,
        destination=root / "sample-region",
        settings=settings,
        api_endpoint="http://catalog.example.test:8000",
        media_root=tmp_path,
        service_client=service_client,
    )

    assert result["status"] == "complete"
    assert result["published"] == 1
    assert result["catalog"] == {
        "status": "complete",
        "records": 1,
        "embedded": 1,
        "completed_batches": 1,
        "duplicate_batches": 0,
    }
    assert publication_calls[0]["destination"] == (root / "sample-region").resolve()
    assert publication_calls[0]["api_endpoint"] == "http://catalog.example.test:8000"
    assert publication_calls[0]["media_root"] == tmp_path
    assert publication_calls[0]["service_client"] is service_client
    source = root / "sample-region" / "source" / "sentinel-1-grd" / "2026" / "08" / "18"
    safe = next(source.rglob("*.SAFE"))
    assert (safe / "manifest.safe").read_bytes() == values[f"{prefix}manifest.safe"]

    repeated = workflow.sync_plan(
        output,
        destination=root / "sample-region",
        settings=settings,
    )
    assert repeated["published"] == 0
    assert repeated["skipped"] == 1
    assert repeated["catalog"]["embedded"] == 0
    assert repeated["catalog"]["completed_batches"] == 0
    assert repeated["catalog"]["duplicate_batches"] == 1

    download_only = workflow.sync_plan(
        output,
        destination=root / "sample-region",
        settings=settings,
        download_only=True,
    )
    assert download_only["catalog"] == {
        "status": "skipped",
        "reason": "download_only",
    }
    assert len(publication_calls) == 2

    empty_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, json={"features": [], "links": []})
        )
    )
    monkeypatch.setattr(
        workflow,
        "_provider_clients",
        lambda _settings: (empty_http, _S3()),
    )
    workflow.build_plan(
        request_path,
        destination=root / "sample-region",
        output=None,
        audit=True,
        settings=settings,
        as_of=datetime(2026, 8, 20, tzinfo=UTC),
    )
    receipt = next(StateStore(root / "sample-region").iter_product_receipts())
    assert receipt["status"] == "provider_missing"
    assert safe.is_dir()


def test_sync_reports_storage_cap_blocked_by_retained_local_payload(
    monkeypatch,
    tmp_path: Path,
) -> None:
    prefix = "Sentinel-1/SAR/GRD/2026/08/18/EXAMPLE.SAFE/"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "features": [
                    {
                        "type": "Feature",
                        "id": "S1-EXAMPLE",
                        "collection": "sentinel-1-grd",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[55, 25], [57, 25], [57, 27], [55, 27], [55, 25]]],
                        },
                        "properties": {
                            "datetime": "2026-08-18T12:00:00Z",
                            "platform": "sentinel-1c",
                            "sat:absolute_orbit": 123,
                            "sat:orbit_state": "ascending",
                        },
                        "links": [{"rel": "enclosure", "href": f"s3://eodata/{prefix}"}],
                        "assets": {},
                    }
                ],
                "links": [],
            },
        )

    root = tmp_path / "root"
    root.mkdir()
    request_path = tmp_path / "request.yaml"
    output = tmp_path / "plan.json"
    _request(request_path, maximum="100B")
    settings = SentinelSettings(
        roots=[root],
        s3_access_key="unused",
        s3_secret_key="unused",
        minimum_headroom_bytes=0,
    )
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        workflow,
        "_provider_clients",
        lambda _settings: (http_client, _S3()),
    )
    destination = root / "sample-region"
    workflow.build_plan(
        request_path,
        destination=destination,
        output=output,
        audit=False,
        settings=settings,
    )
    StateStore(destination).write_product_receipt(
        {
            "product_key": "sentinel-1-grd:old:deadbeefdeadbeef",
            "status": "provider_missing",
            "storage_kind": "owned",
            "bytes": 1,
        }
    )

    result = workflow.sync_plan(output, destination=destination, settings=settings)

    assert result["status"] == "capacity_blocked"
    assert result["maximum_bytes"] == 100
    assert result["projected_bytes"] == 101
    assert result["catalog"] == {
        "status": "skipped",
        "reason": "sync_not_complete",
    }
