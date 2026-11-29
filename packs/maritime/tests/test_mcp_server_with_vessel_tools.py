# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MCP server with the maritime pack's vessel tool family (moved from core, #99)."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from geonemo.client.errors import ServicesUnavailableError
from geonemo.mcp.catalog import EXPECTED_SKILLS, SkillCatalog
from geonemo.mcp.scope import ToolScope
from geonemo.mcp.server import (
    EXECUTION_TOOL_NAMES,
    LAYER_TOOL_NAMES,
    RETRIEVAL_TOOL_NAMES,
    TOOL_NAMES,
    catalog_inventory,
    create_server,
)
from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionResult,
    VesselDetectionRun,
    VesselDetectionVisualReport,
    VesselRunPhase,
    VesselRunStatus,
    VesselRuntimeProvenance,
    VesselSensor,
    VesselSourceProvenance,
    VesselVisualReportResource,
)
from mcp_fixtures import _CatalogArea, _Client
from mcp_fixtures import catalog as catalog  # The shared synthetic skill catalog fixture.


def _run(sensor: VesselSensor = VesselSensor.SENTINEL_1) -> VesselDetectionRun:
    return VesselDetectionRun(
        id="run-1",
        sensor=sensor,
        source=CollectionRecordRef(collection="sentinel", record_id="record-1"),
        status=VesselRunStatus.QUEUED,
        phase=VesselRunPhase.QUEUED,
        created_at=datetime(2026, 9, 11, tzinfo=UTC),
    )


def _result() -> VesselDetectionResult:
    return VesselDetectionResult(
        run_id="run-1",
        sensor=VesselSensor.SENTINEL_1,
        source=VesselSourceProvenance(
            collection="sentinel",
            record_id="record-1",
            product_type="IW_GRDH_1S",
            canonical_product_name="S1_TEST.SAFE",
            inventory_sha256="a" * 64,
            tree_sha256="b" * 64,
        ),
        detections=(),
        total=0,
        next_cursor=None,
        limitations=("S1_PREPROCESSING_PARITY_UNVALIDATED",),
        provenance=VesselRuntimeProvenance(
            service_version="test",
            tool_version="test",
            preprocessing_profile="test",
            model="test",
            model_revision="test",
            checkpoint_sha256="c" * 64,
            worker_image="test@sha256:" + "d" * 64,
        ),
        completed_at=datetime(2026, 9, 11, tzinfo=UTC),
    )


def _visual_report() -> VesselDetectionVisualReport:
    return VesselDetectionVisualReport(
        run_id="run-1",
        renderer_revision="e" * 64,
        cached=True,
        manifest={"schema_version": "vessel-detection-visual-report/v1", "run_id": "run-1"},
        manifest_sha256="f" * 64,
        resources=(
            VesselVisualReportResource(
                name="overview.png",
                kind="overview",
                media_type="image/png",
                sha256="a" * 64,
                byte_size=3,
                resource_uri="vessel-report://run-1/overview.png",
            ),
        ),
    )


@pytest.mark.parametrize("render_budget, succeeds", [("2", True), ("0.05", False)])
def test_report_has_a_separate_bounded_read_budget_and_preserves_project_scope(
    monkeypatch: pytest.MonkeyPatch,
    catalog: SkillCatalog,
    render_budget: str,
    succeeds: bool,
) -> None:
    requests: list[tuple[str, str, str | None]] = []
    rendered = False

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.respond(_run().model_dump(mode="json"), delay=0.2)

        def do_POST(self) -> None:
            nonlocal rendered
            assert self.path == "/v1/vessel-detection/runs/run-1/visual-report"
            payload = _visual_report().model_copy(update={"cached": rendered})
            self.respond(payload.model_dump(mode="json"), delay=0 if rendered else 0.2)
            rendered = True

        def respond(self, payload: dict, *, delay: float) -> None:
            requests.append((self.command, self.path, self.headers.get("X-GeoNemo-Project-ID")))
            time.sleep(delay)
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass  # Ordinary calls deliberately expire before their response arrives.

        def log_message(self, *args: object) -> None:
            pass

    monkeypatch.setenv("GEONEMO_MCP_TOOL_TIMEOUT_SECONDS", "0.05")
    monkeypatch.setenv("GEONEMO_MCP_RENDER_TIMEOUT_SECONDS", render_budget)
    monkeypatch.setenv("GEONEMO_SERVICES_API_ENDPOINT", "http://wrong.invalid")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as api:
        thread = threading.Thread(target=api.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        scope = ToolScope(
            services_endpoint=f"http://127.0.0.1:{api.server_port}",
            project_id="render-test",
            allowed_tools={"vessel_detection_render_report", "vessel_detection_get_status"},
        )
        server = create_server(catalog=catalog, scope=scope)

        async def check() -> None:
            with pytest.raises(ToolError, match="TIMEOUT"):
                await server.call_tool("vessel_detection_get_status", {"run_id": "run-1"})
            if succeeds:
                for cached in (False, True):
                    report = await server.call_tool(
                        "vessel_detection_render_report",
                        {"run_id": "run-1"},
                    )
                    assert not report.is_error
                    assert report.structured_content["cached"] is cached
                    assert report.structured_content["run_id"] == "run-1"
            else:
                with pytest.raises(ToolError, match="TIMEOUT"):
                    await server.call_tool("vessel_detection_render_report", {"run_id": "run-1"})
            with pytest.raises(ToolError, match="TIMEOUT"):
                await server.call_tool("vessel_detection_get_status", {"run_id": "run-1"})

        try:
            asyncio.run(check())
        finally:
            api.shutdown()
            thread.join(timeout=5)
    assert [method for method, _, _ in requests] == (
        ["GET", "POST", "POST", "GET"] if succeeds else ["GET", "POST", "GET"]
    )
    assert {project for _, _, project in requests} == {"render-test"}


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "3601", "invalid"])
def test_server_rejects_invalid_render_read_budget(
    monkeypatch: pytest.MonkeyPatch,
    catalog: SkillCatalog,
    value: str,
) -> None:
    monkeypatch.setenv("GEONEMO_MCP_RENDER_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="GEONEMO_MCP_RENDER_TIMEOUT_SECONDS"):
        create_server(catalog=catalog)


class _VesselArea:
    def __init__(self, *, unavailable: bool = False) -> None:
        self.unavailable = unavailable
        self.calls: list[tuple[str, object]] = []

    def _check(self) -> None:
        if self.unavailable:
            raise ServicesUnavailableError(
                "GeoNeMo Services vessel detection is unavailable", retryable=True
            )

    def start_sentinel1(self, source, *, idempotency_key):
        self._check()
        self.calls.append(("s1", (source, idempotency_key)))
        return _run()

    def start_sentinel2(self, source, *, idempotency_key):
        self._check()
        self.calls.append(("s2", (source, idempotency_key)))
        return _run(VesselSensor.SENTINEL_2)

    def get_status(self, run_id):
        self._check()
        self.calls.append(("status", run_id))
        return _run()

    def get_result(self, run_id, *, limit=200, cursor=None):
        self._check()
        self.calls.append(("result", (run_id, limit, cursor)))
        return _result()

    def cancel(self, run_id):
        self._check()
        self.calls.append(("cancel", run_id))
        return _run()

    def render_report(self, run_id):
        self._check()
        self.calls.append(("render", run_id))
        return _visual_report()

    def get_report_artifact(self, run_id, artifact):
        self._check()
        self.calls.append(("artifact", (run_id, artifact)))
        return b"png"


def test_standalone_bridge_uses_packaged_catalog_without_container_paths(
    catalog, tmp_path, monkeypatch
):
    import geonemo.mcp.catalog as catalog_module

    package = tmp_path / "installed" / "geonemo" / "mcp"
    shutil.copytree(catalog.root, package / "_skills")
    monkeypatch.setattr(catalog_module, "__file__", str(package / "catalog.py"))
    monkeypatch.delenv("GEONEMO_MCP_SKILLS_ROOT", raising=False)
    installed = catalog_module.SkillCatalog.load()
    assert installed.digest == catalog.digest
    # pip byte-compiles resource scripts in a user-owned installed wheel.
    cache = package / "_skills/geonemo-imagery-discovery/scripts/__pycache__"
    cache.mkdir()
    (cache / "analyze_bbox_overlap.cpython-312.pyc").write_bytes(b"compiled-fixture")
    assert catalog_module.SkillCatalog.load().digest == catalog.digest
    with pytest.raises(FileNotFoundError, match="invalid resource path"):
        installed.read(
            "geonemo-imagery-discovery", "scripts/__pycache__/analyze_bbox_overlap.cpython-312.pyc"
        )
    server = create_server(catalog=installed)
    assert len(asyncio.run(server.list_resources())) == len(EXPECTED_SKILLS)


def test_catalog_is_exact_reviewed_snapshot_and_rejects_traversal(
    catalog: SkillCatalog,
) -> None:
    assert set(catalog.skills) == EXPECTED_SKILLS
    assert catalog.digest.startswith("sha256:")
    assert catalog.read("geonemo-sentinel-1-vessel-detection").startswith("---")
    try:
        catalog.read("geonemo-sentinel-1-vessel-detection", "../SKILL.md")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("catalog accepted traversal")


def test_unified_server_exposes_eight_resources_and_nine_tools(
    catalog: SkillCatalog,
) -> None:
    area = _VesselArea()
    server = create_server(
        catalog=catalog,
        client_factory=lambda: _Client(area),
        thread_client_calls=False,
    )

    async def check() -> None:
        resources = await server.list_resources()
        assert {str(item.uri) for item in resources} == {
            f"skill://{skill}/SKILL.md" for skill in EXPECTED_SKILLS
        }
        assert {item.name for item in await server.list_tools()} == TOOL_NAMES
        assert await server.list_prompts() == []
        content = await server.read_resource("skill://geonemo-sentinel-2-vessel-detection/SKILL.md")
        assert "Sentinel-2" in content[0].content
        reference = await server.read_resource(
            "skill://geonemo-sentinel-2-vessel-detection/references/tool-contracts.md"
        )
        assert "sentinel_2_vessel_detection_start" in reference[0].content
        script = await server.read_resource(
            "skill://geonemo-imagery-discovery/scripts/analyze_bbox_overlap.py"
        )
        assert "def main" in script[0].content
        started = await server.call_tool(
            "sentinel_1_vessel_detection_start",
            {
                "collection": "sentinel",
                "record_id": "record-1",
                "idempotency_key": "test-1",
            },
        )
        assert not started.is_error
        assert started.structured_content["id"] == "run-1"
        result = await server.call_tool("vessel_detection_get_result", {"run_id": "run-1"})
        assert not result.is_error
        assert result.structured_content["schema_version"] == "vessel-detection-result/v1"
        report = await server.call_tool("vessel_detection_render_report", {"run_id": "run-1"})
        assert not report.is_error
        assert report.structured_content["resources"][0]["resource_uri"] == (
            "vessel-report://run-1/overview.png"
        )
        artifact = await server.read_resource("vessel-report://run-1/overview.png")
        assert artifact[0].content == b"png"

    asyncio.run(check())
    assert [name for name, _ in area.calls] == ["s1", "result", "render", "artifact"]


def test_catalog_tools_list_search_and_exact_read_authoritative_records(
    catalog: SkillCatalog,
) -> None:
    catalog_area = _CatalogArea()
    server = create_server(
        catalog=catalog,
        client_factory=lambda: _Client(_VesselArea(), catalog_area),
        thread_client_calls=False,
    )

    async def check() -> None:
        collections = await server.call_tool("catalog_list_collections", {})
        assert not collections.is_error
        assert [item["name"] for item in collections.structured_content["items"]] == [
            "allowed",
            "denied",
        ]
        search = await server.call_tool(
            "catalog_search",
            {
                "collection": "allowed",
                "filters": {"product": "S2MSI2A", "filename": "requested.SAFE"},
                "bbox": [9.0, 19.0, 11.0, 21.0],
                "when_from": "2026-09-01T00:00:00Z",
                "limit": 25,
            },
        )
        assert not search.is_error
        assert search.structured_content["next_cursor"] == "next-page"
        assert search.structured_content["total"] == 2
        exact = await server.call_tool(
            "catalog_get_record",
            {"collection": "allowed", "record_id": "record-1"},
        )
        assert not exact.is_error
        assert exact.structured_content["id"] == "record-1"
        assert exact.structured_content["source_uri"] == "catalog://allowed/record-1"

    asyncio.run(check())
    request = catalog_area.calls[1][1]
    assert request.collection == "allowed"
    assert request.filters == {"product": "S2MSI2A", "filename": "requested.SAFE"}
    assert request.exact_filename == "requested.SAFE"
    assert request.bbox == (9.0, 19.0, 11.0, 21.0)
    assert request.limit == 25
    assert [name for name, _ in catalog_area.calls] == ["list", "search", "get"]


def test_catalog_exact_read_reports_missing_record(catalog: SkillCatalog) -> None:
    server = create_server(
        catalog=catalog,
        client_factory=lambda: _Client(_VesselArea()),
        thread_client_calls=False,
    )

    async def check() -> None:
        with pytest.raises(ToolError, match="catalog record was not found"):
            await server.call_tool(
                "catalog_get_record",
                {"collection": "allowed", "record_id": "missing"},
            )

    asyncio.run(check())


def test_catalog_inventory_is_derived_from_live_registrations(catalog: SkillCatalog) -> None:
    server = create_server(
        catalog=catalog,
        client_factory=lambda: _Client(_VesselArea()),
        thread_client_calls=False,
    )

    inventory = asyncio.run(catalog_inventory(server, catalog))

    assert inventory["status"] == "ready"
    assert inventory["catalog"] == {
        "digest": catalog.digest,
        "skill_count": 8,
        "tool_count": len(TOOL_NAMES),
        "resource_template_count": 2,
    }
    assert [item["name"] for item in inventory["resources"]] == sorted(EXPECTED_SKILLS)
    assert {item["name"] for item in inventory["tools"]} == TOOL_NAMES
    assert {item["uriTemplate"] for item in inventory["resource_templates"]} == {
        "skill://{skill}/{+path}",
        "vessel-report://{run_id}/{artifact}",
    }


def test_resources_remain_available_when_services_api_is_down(catalog: SkillCatalog) -> None:
    area = _VesselArea(unavailable=True)
    server = create_server(
        catalog=catalog,
        client_factory=lambda: _Client(area),
        thread_client_calls=False,
    )

    async def check() -> None:
        assert len(await server.list_resources()) == 8
        content = await server.read_resource("skill://geonemo-change-analysis/SKILL.md")
        assert content[0].content.startswith("---")
        try:
            await server.call_tool("vessel_detection_get_status", {"run_id": "run-1"})
        except ToolError as exc:
            assert "UNAVAILABLE" in str(exc)
            assert "http" not in str(exc).casefold()
        else:
            raise AssertionError("unavailable API did not fail the tool")

    asyncio.run(check())


def test_stdio_scope_is_closed_and_enforced(tmp_path: Path, catalog: SkillCatalog) -> None:
    scope_path = tmp_path / "scope.json"
    scope_path.write_text(
        json.dumps(
            {
                "services_endpoint": "http://services-api:8000",
                "project_id": "review",
                "allowed_collections": ["allowed"],
                "allowed_tools": ["sentinel_1_vessel_detection_start"],
            }
        )
    )
    scope = ToolScope.from_file(scope_path)
    area = _VesselArea()
    server = create_server(
        catalog=catalog,
        scope=scope,
        client_factory=lambda: _Client(area),
        thread_client_calls=False,
    )

    async def check() -> None:
        try:
            await server.call_tool(
                "sentinel_1_vessel_detection_start",
                {
                    "collection": "denied",
                    "record_id": "record-1",
                    "idempotency_key": "test-1",
                },
            )
        except ToolError as exc:
            assert "outside the deployment scope" in str(exc)
        else:
            raise AssertionError("collection scope was not enforced")
        try:
            await server.call_tool("vessel_detection_get_status", {"run_id": "run-1"})
        except ToolError:
            pass
        else:
            raise AssertionError("tool scope was not enforced")

    asyncio.run(check())
    assert not area.calls


def test_stdio_scope_empty_allowlists_deny_everything(catalog: SkillCatalog) -> None:
    area = _VesselArea()

    def scoped_server(scope: ToolScope):
        return create_server(
            catalog=catalog,
            scope=scope,
            client_factory=lambda: _Client(area),
            thread_client_calls=False,
        )

    no_tools = scoped_server(
        ToolScope(
            services_endpoint="http://services-api:8000",
            project_id="review",
            allowed_collections=frozenset({"allowed"}),
            allowed_tools=frozenset(),
        )
    )
    no_collections = scoped_server(
        ToolScope(
            services_endpoint="http://services-api:8000",
            project_id="review",
            allowed_collections=frozenset(),
            allowed_tools=frozenset({"sentinel_1_vessel_detection_start"}),
        )
    )

    async def check() -> None:
        arguments = {
            "collection": "allowed",
            "record_id": "record-1",
            "idempotency_key": "test-empty-scope",
        }
        for server in (no_tools, no_collections):
            with pytest.raises(ToolError, match="outside the deployment scope"):
                await server.call_tool("sentinel_1_vessel_detection_start", arguments)

    asyncio.run(check())
    assert not area.calls


def test_catalog_tools_preserve_tool_and_collection_scope(catalog: SkillCatalog) -> None:
    catalog_area = _CatalogArea()
    scope = ToolScope(
        services_endpoint="http://services-api:8000",
        project_id="review",
        allowed_collections=frozenset({"allowed"}),
        allowed_tools=frozenset(
            {"catalog_list_collections", "catalog_search", "catalog_get_record"}
        ),
    )
    server = create_server(
        catalog=catalog,
        scope=scope,
        client_factory=lambda: _Client(_VesselArea(), catalog_area),
        thread_client_calls=False,
    )

    async def check() -> None:
        collections = await server.call_tool("catalog_list_collections", {})
        assert [item["name"] for item in collections.structured_content["items"]] == ["allowed"]
        with pytest.raises(ToolError, match="outside the deployment scope"):
            await server.call_tool("catalog_search", {"collection": "denied", "limit": 20})
        with pytest.raises(ToolError, match="outside the deployment scope"):
            await server.call_tool(
                "catalog_get_record",
                {"collection": "denied", "record_id": "record-1"},
            )

    asyncio.run(check())
    assert catalog_area.calls == [("list", None)]


def test_gkb_publication_requires_host_authority_and_frozen_retries(catalog):
    from geonemo.client.artifacts import ArtifactDraft, KnowledgeArtifact, Source
    from geonemo.client.gkb import ContributionReceipt

    artifact = KnowledgeArtifact.from_draft(
        ArtifactDraft(
            kind="observation",
            title="Frozen",
            summary="Saved finding",
            source=Source("test"),
            confidence=1,
            finding="One saved result",
            project_id="ships",
            artifact_id="gkb_frozen",
            created_at=datetime(2026, 10, 1, tzinfo=UTC),
        )
    )
    calls = []

    def contribute(value, *, idempotency_key):
        calls.append((value.markdown, idempotency_key))
        return ContributionReceipt(
            artifact_id=value.artifact_id,
            artifact_uri="gkb://artifact/gkb_frozen",
            content_hash=value.content_hash,
            duplicate=len(calls) > 1,
        )

    client = SimpleNamespace(
        gkb=SimpleNamespace(contribute_artifact=contribute, get=lambda _id: artifact),
        close=lambda: None,
    )

    async def exercise():
        for authority, requested in ((False, True), (True, False)):
            scope = ToolScope(
                services_endpoint="http://services.test",
                project_id="ships",
                allowed_tools={"gkb_publish", "gkb_get_artifact"},
                capabilities={"gkb.write"} if authority else set(),
            )
            server = create_server(
                catalog=catalog,
                scope=scope,
                client_factory=lambda: client,
                thread_client_calls=False,
            )
            with pytest.raises(ToolError, match="host-granted"):
                await server.call_tool(
                    "gkb_publish",
                    {
                        "markdown": artifact.markdown,
                        "idempotency_key": "frozen",
                        "publication_requested": requested,
                    },
                )
        assert not calls
        scope = ToolScope(
            services_endpoint="http://services.test",
            project_id="ships",
            allowed_tools={"gkb_publish", "gkb_get_artifact"},
            capabilities={"gkb.write"},
        )
        server = create_server(
            catalog=catalog, scope=scope, client_factory=lambda: client, thread_client_calls=False
        )
        for _ in range(2):
            result = await server.call_tool(
                "gkb_publish",
                {
                    "markdown": artifact.markdown,
                    "idempotency_key": "frozen",
                    "publication_requested": True,
                },
            )
            assert result.structured_content["viewer_link"] == "/gkb/gkb_frozen"
        assert calls[0] == calls[1] == (artifact.markdown, "frozen")
        result = await server.call_tool("gkb_get_artifact", {"artifact_id": "gkb_frozen"})
        assert result.structured_content["content_hash"] == artifact.content_hash
        wrong = ToolScope(
            services_endpoint="http://services.test",
            project_id="other",
            allowed_tools={"gkb_get_artifact"},
        )
        server = create_server(
            catalog=catalog, scope=wrong, client_factory=lambda: client, thread_client_calls=False
        )
        with pytest.raises(ToolError, match="outside"):
            await server.call_tool("gkb_get_artifact", {"artifact_id": "gkb_frozen"})

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "projects,allowed",
    [(set(), False), ({"other"}, False), ({"ships"}, True), ({"*"}, True)],
)
def test_additional_gkb_projects_require_an_explicit_host_grant(catalog, projects, allowed):
    from geonemo.client.artifacts import ArtifactDraft, Source
    from geonemo.client.gkb import ContributionReceipt

    artifact = ArtifactDraft(
        kind="observation",
        title="Ship finding",
        summary="Exact result",
        source=Source("test"),
        confidence=1,
        finding="Saved result",
        project_id="ships",
        artifact_id="gkb_ships",
    ).to_artifact()
    calls = []

    def contribute(value, *, idempotency_key):
        calls.append((value.markdown, idempotency_key))
        return ContributionReceipt(
            artifact_id=value.artifact_id,
            artifact_uri="gkb://artifact/gkb_ships",
            content_hash=value.content_hash,
        )

    client = SimpleNamespace(
        gkb=SimpleNamespace(contribute_artifact=contribute, get=lambda _id: artifact),
        close=lambda: None,
    )
    scope = ToolScope(
        services_endpoint="http://services.test",
        project_id="default",
        allowed_tools={"gkb_get_artifact", "gkb_publish"},
        allowed_gkb_projects=projects,
        capabilities={"gkb.write"},
    )
    server = create_server(
        catalog=catalog,
        scope=scope,
        client_factory=lambda: client,
        thread_client_calls=False,
    )

    async def exercise():
        arguments = {
            "markdown": artifact.markdown,
            "idempotency_key": "cross-project-frozen",
            "publication_requested": True,
        }
        if allowed:
            published = await server.call_tool("gkb_publish", arguments)
            assert published.structured_content["receipt"]["content_hash"] == artifact.content_hash
            read = await server.call_tool("gkb_get_artifact", {"artifact_id": artifact.artifact_id})
            assert read.structured_content["metadata"]["project_id"] == "ships"
        else:
            for name, args in (
                ("gkb_publish", arguments),
                ("gkb_get_artifact", {"artifact_id": artifact.artifact_id}),
            ):
                with pytest.raises(ToolError, match="outside the deployment scope"):
                    await server.call_tool(name, args)

    asyncio.run(exercise())
    expected_calls = [(artifact.markdown, "cross-project-frozen")] if allowed else []
    assert calls == expected_calls


def test_production_scope_preserves_current_and_future_catalog_access(catalog):
    root = Path(__file__).resolve().parents[3]
    scope = ToolScope.from_file(root / "deploy/production/mcp-scope.json")
    assert scope.allowed_tools == (
        TOOL_NAMES - EXECUTION_TOOL_NAMES - RETRIEVAL_TOOL_NAMES - LAYER_TOOL_NAMES
    )
    assert scope.allows_gkb_project("a-future-gkb-project")
    assert "gkb.write" in scope.capabilities
    area = _VesselArea()
    catalog_area = _CatalogArea()
    server = create_server(
        catalog=catalog,
        scope=scope,
        client_factory=lambda: _Client(area, catalog_area),
        thread_client_calls=False,
    )

    async def exercise():
        result = await server.call_tool("catalog_list_collections", {})
        names = {item["name"] for item in result.structured_content["items"]}
        assert names == {"allowed", "denied"}
        result = await server.call_tool("catalog_search", {"collection": "a-future-collection"})
        assert result.structured_content["items"][0]["collection"] == "a-future-collection"
        await server.call_tool(
            "sentinel_2_vessel_detection_start",
            {
                "collection": "a-future-collection",
                "record_id": "record-1",
                "idempotency_key": "test",
            },
        )

    asyncio.run(exercise())
    assert area.calls[0][1][0].collection == "a-future-collection"


@pytest.mark.parametrize("project", ["../other", "all*", "", "project/name"])
def test_gkb_project_grants_reject_invalid_identifiers(project):
    with pytest.raises(ValueError, match="invalid project"):
        ToolScope(services_endpoint="http://services.test", allowed_gkb_projects={project})


def test_coordinated_catalog_exposes_execution_and_credential_resources(catalog):
    from geonemo.mcp.catalog import EXECUTION_CATALOG_SKILLS

    for skill in EXECUTION_CATALOG_SKILLS:
        (catalog.root / skill).mkdir()
        (catalog.root / skill / "SKILL.md").write_text(f"# {skill}\n")
    updated = SkillCatalog.load(catalog.root)
    assert set(updated.skills) == EXPECTED_SKILLS | EXECUTION_CATALOG_SKILLS
    assert updated.read("geonemo-agent-execution") == "# geonemo-agent-execution\n"
    with pytest.raises(FileNotFoundError):
        catalog.read("geonemo-agent-execution")


@pytest.mark.parametrize(
    "additions",
    [
        ["geonemo-agent-execution"],
        [
            "geonemo-agent-execution",
            "geonemo-api-credentials",
            "geonemo-mcp-credentials",
            "unknown",
        ],
    ],
)
def test_catalog_rejects_partial_or_unreviewed_coordinated_resources(catalog, additions):
    for skill in additions:
        (catalog.root / skill).mkdir()
        (catalog.root / skill / "SKILL.md").write_text(f"# {skill}\n")
    with pytest.raises(RuntimeError, match="invalid skill catalog artifact"):
        SkillCatalog.load(catalog.root)


def test_layer_tools_enforce_scope_before_reads_and_preserve_exact_evidence(catalog):
    from geonemo.client.layers import LayerPage, OntologyView
    from test_collection_layer_ontology import setup_ontology

    layers, descriptor, _, ontology, document = setup_ontology()
    ontology.propose("alice", document)
    ontology.publish("alice", document.version_id)
    calls = []

    def listing(collection, **kwargs):
        calls.append(collection)
        return LayerPage(items=layers.layers("alice", collection))

    published = ontology.get("alice", document.version_id, published=True)
    assert isinstance(published, OntologyView) and published.status == "published"
    # Same published view, but one exact mapping targets a collection outside the grant.
    denied = published.model_copy(
        update={
            "document": published.document.model_copy(
                update={
                    "mappings": [
                        *published.document.mappings,
                        published.document.mappings[0].model_copy(
                            update={"collection_id": "denied"}
                        ),
                    ]
                }
            )
        }
    )
    views = {document.version_id: published, "denied-version": denied}
    searches = []

    client = SimpleNamespace(
        layers=SimpleNamespace(
            list=listing,
            ontology=lambda version: views[version],
            search=lambda query: searches.append(query),
        ),
        close=lambda: None,
    )
    scope = ToolScope(
        services_endpoint="https://example.invalid",
        allowed_collections={descriptor.collection_id},
        allowed_tools={"collection_layers_list", "ontology_get", "ontology_search"},
    )
    server = create_server(
        catalog=catalog, scope=scope, client_factory=lambda: client, thread_client_calls=False
    )

    async def check():
        found = await server.call_tool(
            "collection_layers_list", {"collection": descriptor.collection_id}
        )
        assert found.structured_content["items"][0]["data_schema"] == descriptor.data_schema
        view = await server.call_tool("ontology_get", {"version_id": document.version_id})
        assert view.structured_content["reviewed_by"] == "alice"
        with pytest.raises(ToolError, match="outside"):
            await server.call_tool("collection_layers_list", {"collection": "denied"})
        with pytest.raises(ToolError, match="collection is outside"):
            await server.call_tool(
                "ontology_search",
                {"query": {"ontology_version": "denied-version", "concept": "Reading"}},
            )

    asyncio.run(check())
    assert calls == [descriptor.collection_id]
    assert searches == []


def test_the_toolkit_tools_serve_without_any_tool_family(catalog, monkeypatch):
    from geonemo.mcp import server as mcp_server

    monkeypatch.setattr(mcp_server, "load_families", lambda: ())
    server = mcp_server.create_server(catalog=catalog, thread_client_calls=False)
    names = {item.name for item in asyncio.run(server.list_tools())}
    assert "catalog_search" in names and "catalog_scan" in names
    assert not names & mcp_server.FAMILY_TOOL_NAMES
    templates = asyncio.run(server.list_resource_templates())
    assert not [item for item in templates if str(item.uri_template).startswith("vessel-report")]
