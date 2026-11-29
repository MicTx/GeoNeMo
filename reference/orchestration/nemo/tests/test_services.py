# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from geonemo_agents.services import (
    ServicesAdapter,
    ServicesCapabilityError,
    _media_asset,
    _raster_window,
)


class _Response:
    def __init__(self, value: dict[str, Any]) -> None:
        self._value = value

    def model_dump(self, *, mode: str) -> dict[str, Any]:
        assert mode == "json"
        return self._value


class _Client(AbstractContextManager):
    published_keys: ClassVar[list[str | None]] = []

    def __init__(self) -> None:
        self.status = SimpleNamespace(
            readiness=lambda: SimpleNamespace(ready=True, status="ready")
        )
        self.catalog = SimpleNamespace(
            search_page=lambda request: _Response(
                {"items": [{"id": "record-1", "collection": request.collection}]}
            ),
            collection_stats=lambda collection: _Response(
                {"collection": collection, "record_count": 592}
            ),
            facets=lambda request: _Response(
                {"matched": 592, "facets": {"platform": [{"value": "s2", "count": 592}]}}
            ),
            get_record=lambda collection, record_id: _Response(
                {"id": record_id, "collection": collection, "metadata": {}}
            ),
        )
        content = SimpleNamespace(
            content=b"preview",
            media_type="image/png",
            sha256="a" * 64,
            byte_size=7,
            content_range=None,
            filename="preview.png",
            media_role="source",
            asset_id="rgb",
            georeferencing_method="affine_crs",
        )
        inspection = SimpleNamespace(
            contract_version="2.0",
            selected_asset_id="rgb",
            preview_asset_id="rgb",
            assets=(SimpleNamespace(id="rgb", roles=("preview", "inspection")),),
            georeferencing=SimpleNamespace(status="supported", method="affine_crs"),
            width=512,
            height=256,
            geo_bbox=(-10.0, 20.0, -9.0, 21.0),
            crs="EPSG:4326",
            model_dump=lambda mode: {
                "contract_version": "2.0",
                "selected_asset_id": "rgb",
                "preview_asset_id": "rgb",
                "assets": [{"id": "rgb", "roles": ["preview", "inspection"]}],
            },
        )
        self.media = SimpleNamespace(
            inspect=lambda *args, **kwargs: inspection,
            preview=lambda *args, **kwargs: content,
            georeferenced_window=lambda *args, **kwargs: SimpleNamespace(
                **{**vars(content), "media_role": "manifest"}
            ),
        )
        self.gkb = SimpleNamespace(
            get=lambda artifact_id: SimpleNamespace(
                artifact_id=artifact_id,
                content_hash="b" * 64,
                markdown="# canonical",
                metadata={
                    "created_at": datetime(2026, 8, 19, tzinfo=UTC),
                    "extensions": {"geonemo.ship-observation/v1": {"status": "complete"}},
                },
            ),
            contribute_artifact=self._contribute,
        )

    def _contribute(self, artifact, *, idempotency_key=None):
        self.published_keys.append(idempotency_key)
        return _Response({"artifact_id": artifact.metadata["artifact_id"]})

    def __exit__(self, *args: object) -> None:
        return None


def test_services_adapter_uses_typed_client_media_contract(monkeypatch) -> None:
    monkeypatch.setenv("GEONEMO_SERVICES_TOKEN", "workload-fixture")
    created: list[dict[str, Any]] = []

    def factory(base_url: str, **kwargs: Any) -> _Client:
        created.append({"base_url": base_url, **kwargs})
        return _Client()

    async def exercise() -> None:
        adapter = ServicesAdapter(
            "https://services.example.test",
            timeout_seconds=5,
            client_factory=factory,
        )
        assert await adapter.ready() == (True, "ready")
        result = await adapter.catalog_search(
            "project",
            collection="eo",
            text=None,
            filters={},
            bbox=None,
            limit=5,
        )
        assert result["items"][0]["id"] == "record-1"
        summary = await adapter.catalog_summary("project", collection="eo")
        assert summary["statistics"]["record_count"] == 592
        assert summary["source_facets"]["matched"] == 592
        media = await adapter.media_preview(
            "project",
            collection="eo",
            record_id="record-1",
            asset_id="rgb",
            max_bytes=1024,
        )
        assert media.content == b"preview"
        assert media.media_role == "source"
        assert media.asset_id == "rgb"
        inspection = await adapter.media_inspect(
            "project", collection="eo", record_id="record-1"
        )
        assert inspection["contract_version"] == "2.0"
        raster = await adapter.media_raster(
            "project",
            collection="eo",
            record_id="record-1",
            asset_id="rgb",
            bbox=(-9.75, 20.25, -9.25, 20.75),
            max_bytes=1024,
        )
        assert raster.media_role == "manifest"
        record = await adapter.catalog_record("project", collection="eo", record_id="record-1")
        assert record == {"id": "record-1", "collection": "eo", "metadata": {}}
        artifact = await adapter.gkb_read("project", "gkb_observation_1")
        assert artifact is not None
        assert artifact["artifact_id"] == "gkb_observation_1"
        assert artifact["created_at"] == "2026-08-19T00:00:00Z"
        assert artifact["extensions"]["geonemo.ship-observation/v1"]["status"] == "complete"

    asyncio.run(exercise())
    assert all(item["token"] == "workload-fixture" for item in created)


def test_media_content_preserves_contract_and_exact_asset() -> None:
    content = SimpleNamespace(
        content=b"x",
        media_type="application/octet-stream",
        sha256="a" * 64,
        byte_size=1,
        filename=None,
        media_role="manifest",
        asset_id="rgb",
        georeferencing_method="affine_crs",
    )
    inspection = SimpleNamespace(
        contract_version="2.0",
        georeferencing=SimpleNamespace(method="affine_crs"),
        width=1,
        height=1,
        geo_bbox=(0.0, 0.0, 1.0, 1.0),
        crs="EPSG:4326",
        assets=(),
    )

    asset = _media_asset("collection", "record", content, inspection, "rgb")
    assert asset.media_role == "manifest"
    assert asset.contract_version == "2.0"
    assert asset.asset_id == "rgb"


def test_raster_window_maps_wgs84_bounds_and_enforces_source_limit() -> None:
    inspection = SimpleNamespace(
        width=1000,
        height=500,
        geo_bbox=(-10.0, 20.0, -9.0, 21.0),
    )
    assert _raster_window(inspection, (-9.75, 20.25, -9.25, 20.75)) == (
        250,
        125,
        500,
        250,
        500,
        250,
    )
    oversized = SimpleNamespace(width=5000, height=4000, geo_bbox=None)
    with pytest.raises(ServicesCapabilityError, match="16-million"):
        _raster_window(oversized, None)


def test_services_rejects_unenriched_artifact_draft() -> None:
    adapter = ServicesAdapter(
        "https://services.example.test",
        timeout_seconds=5,
        client_factory=lambda *args, **kwargs: _Client(),
    )

    with pytest.raises(ServicesCapabilityError, match="host-owned"):
        asyncio.run(adapter.gkb_publish("project", {"title": "unsafe"}))


def test_hosted_report_uses_typed_client_with_immutable_project_scope() -> None:
    calls = []
    expected = {"run_id": "detector-run", "cached": True, "resources": []}

    def factory(base_url, **kwargs):
        calls.append((base_url, kwargs["project_id"], kwargs["timeout"]))
        client = _Client()

        def render(run_id):
            assert run_id == "detector-run"
            return _Response(expected)

        client.vessel_detection = SimpleNamespace(render_report=render)
        return client

    adapter = ServicesAdapter(
        "https://services.example.test", timeout_seconds=20, client_factory=factory
    )
    assert asyncio.run(adapter.vessel_report("assigned-project", "detector-run")) == expected
    assert calls == [("https://services.example.test", "assigned-project", 330)]


def test_services_publication_uses_typed_clients_automatic_idempotency() -> None:
    _Client.published_keys.clear()
    adapter = ServicesAdapter(
        "https://services.example.test",
        timeout_seconds=5,
        client_factory=lambda *args, **kwargs: _Client(),
    )
    receipt = asyncio.run(
        adapter.gkb_publish(
            "project",
            {
                "artifact_id": "gkb_observation_1",
                "kind": "observation",
                "title": "Observation",
                "summary": "Summary",
                "source": {"name": "geonemo-agents", "version": "a" * 64},
                "confidence": 1.0,
                "finding": "Finding",
                "created_at": "2026-08-20T00:00:00Z",
                "run": {"run_id": "run-1"},
            },
        )
    )
    assert receipt["artifact_id"] == "gkb_observation_1"
    assert receipt["idempotency_key"].startswith("gkb-artifact:")
    assert _Client.published_keys == [None]


def test_managed_adapter_uses_only_typed_work_client_and_propagates_fence():
    calls = []
    client = _Client()

    def call(name):
        def operation(*args, **kwargs):
            calls.append((name, args, kwargs))
            value = {"id": "work"} if name != "publish" else {"artifact_id": "artifact"}
            return value if name == "publish" else _Response(value)

        return operation

    client.collection_workflows = SimpleNamespace(
        get_work=call("get"),
        start_detection=call("start"),
        freeze_publication=call("freeze"),
        publish=call("publish"),
    )
    adapter = ServicesAdapter(
        "https://services.example.test",
        timeout_seconds=5,
        client_factory=lambda *args, **kwargs: client,
    )

    async def exercise():
        await adapter.collection_work_get("project", "instance", "workflow", "work")
        await adapter.collection_work_start(
            "project",
            "instance",
            "workflow",
            "work",
            sensor="sentinel-2",
            lease_epoch=7,
            assignment_token="t" * 64,
        )
        await adapter.collection_work_freeze(
            "project",
            "instance",
            "workflow",
            "work",
            markdown="# exact bytes\n",
            lease_epoch=7,
            assignment_token="t" * 64,
        )
        await adapter.collection_work_publish(
            "project", "instance", "workflow", "work", lease_epoch=7, assignment_token="t" * 64
        )

    asyncio.run(exercise())
    assert [c[0] for c in calls] == ["get", "start", "freeze", "publish"]
    assert all(c[1] == ("instance", "workflow", "work") for c in calls)
    assert all(c[2]["lease_epoch"] == 7 for c in calls[1:])
    assert calls[2][2]["markdown"] == "# exact bytes\n"
