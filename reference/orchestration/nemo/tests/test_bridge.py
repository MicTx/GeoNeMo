# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import TEST_COMMIT

from ci.validate_agent_catalog import agent_definitions
from geonemo_agents.bridge import BridgeScope, GeoNemoBridge
from geonemo_agents.mcp_server import create_mcp_server
from geonemo_agents.services import MediaAsset
from geonemo_agents.skills import ScriptArtifact, ScriptResult, SkillCatalog

ROOT = Path(__file__).parents[1]
AGENTS = {
    payload["name"]: {
        "tools": tuple(payload["mcp"]["servers"]["geonemo"]["allowed_tools"]),
        "skills": tuple(Path(path).name for path in payload["skills"]["paths"]),
    }
    for payload in (
        yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in (directory / "agent.yaml" for directory in agent_definitions())
    )
}


class _Services:
    def __init__(self, modality: str = "eo") -> None:
        self.published: list[tuple[str, dict[str, Any]]] = []
        self.modality = modality

    async def catalog_search(self, project_id: str, **kwargs: Any) -> dict[str, Any]:
        collection = kwargs["collection"]
        return {
            "project_id": project_id,
            "collection": collection,
            "items": [
                {
                    "collection": collection,
                    "id": "record-a",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [[55.0, 25.0], [56.0, 25.0], [56.0, 26.0], [55.0, 25.0]]
                        ],
                    },
                    "metadata": {"modality": "multispectral", "sensor": "msi"},
                },
                {
                    "collection": collection,
                    "id": "record-b",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [[55.5, 25.5], [56.5, 25.5], [56.5, 26.5], [55.5, 25.5]]
                        ],
                    },
                    "metadata": {"modality": "sar", "sensor": "sar"},
                },
            ],
        }

    async def catalog_summary(self, project_id: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "project_id": project_id,
            "statistics": {
                "collection": kwargs["collection"],
                "record_count": 592,
                "bounds": [44.503231, 20.666439116955395, 64.930779, 31.770567],
            },
            "source_facets": {"matched": 592, "facets": {}},
        }

    async def catalog_record(self, project_id: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "id": kwargs["record_id"],
            "collection": kwargs["collection"],
            "acquired_at": "2026-08-20T00:00:00Z",
            "metadata": {
                "product": "synthetic",
                "sensor": "test-sensor",
                "modality": self.modality,
            },
        }

    async def media_inspect(self, project_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"contract_version": "2.0", "assets": [{"id": "rgb"}]}

    async def media_raster(self, project_id: str, **kwargs: Any) -> MediaAsset:
        return _media(kwargs["collection"], kwargs["record_id"], kwargs["asset_id"])

    async def gkb_search(self, project_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"project_id": project_id, "hits": []}

    async def gkb_read(self, project_id: str, artifact_id: str) -> dict[str, Any]:
        return {"project_id": project_id, "artifact_id": artifact_id}

    async def gkb_publish(self, project_id: str, artifact: dict[str, Any]) -> dict[str, Any]:
        self.published.append((project_id, artifact))
        digest = hashlib.sha256(repr(sorted(artifact.items())).encode()).hexdigest()
        return {
            "artifact_id": artifact.get("artifact_id", "generated"),
            "idempotency_key": f"gkb-artifact:{digest}",
        }


class _Provider:
    vision_revision = "fake-vision/v1"
    detector_revision = "fake-detector/v1"
    vision_model_alias = "fake-detector"

    async def detect_ships(self, images, **kwargs):
        assert len(images) == 1
        return {
            "protocol_revision": "geonemo-ship-detector/v2",
            "detections": [{"box": [0.1, 0.1, 0.2, 0.2], "confidence": 0.9}],
            "limitations": [],
        }


class _Scripts:
    def run(self, skill, name, payload, *, subcommand=None, staged_files=None):
        if subcommand == "extent":
            assert payload["bounds"] == [
                44.503231,
                20.666439116955395,
                64.930779,
                31.770567,
            ]
            return ScriptResult(
                data={
                    "bbox": payload["bounds"],
                    "bbox_order": ["west", "south", "east", "north"],
                    "named_bounds": {
                        "west": 44.503231,
                        "south": 20.666439116955395,
                        "east": 64.930779,
                        "north": 31.770567,
                    },
                    "coverage_semantics": "envelope_only_not_continuous_coverage",
                },
                provenance={"implementation": "analyze_bbox_overlap.py/2.1.0"},
            )
        if subcommand in {"hotspots", "aligned-sets"}:
            assert len(payload["records"]) == 2
            assert payload["records"][0]["geometry"]["type"] == "Polygon"
            return ScriptResult(
                data={"geometry_basis": "catalog_bbox", "exactness": "exact_within_candidates"},
                provenance={"implementation": "analyze_bbox_overlap.py/2.1.0"},
            )
        if subcommand == "prepare":
            artifact = ScriptArtifact("tile.png", "image/png", "b" * 64, b"tile")
            return ScriptResult(
                data={
                    "preparation_digest": "c" * 64,
                    "tiles": [
                        {"tile_id": "tile-0000", "file": "output/tile.png", "sha256": "b" * 64}
                    ],
                },
                artifacts=(artifact,),
            )
        if subcommand == "finalize":
            assert payload["tile_results"][0]["detections"][0]["confidence"] == 0.9
            return ScriptResult(
                data={
                    "status": "complete",
                    "count": 1,
                    "count_semantics": "point_estimate",
                    "planned_windows": 1,
                    "successful_windows": 1,
                    "analyzed_fraction": 1.0,
                    "observable_fraction": 1.0,
                    "reason": None,
                    "analysis_digest": "d" * 64,
                    "valid_time": {"from": "2026-08-20T00:00:00Z", "to": None},
                }
            )
        if subcommand == "build-observation":
            return ScriptResult(
                data={
                    "analysis_digest": "d" * 64,
                    "draft_sha256": "e" * 64,
                    "draft": {
                        "artifact_id": "ship-observation-1",
                        "kind": "observation",
                        "title": "One ship",
                        "summary": "One ship",
                        "confidence": 0.9,
                        "finding": "One ship detected.",
                        "valid_time": {"from": "2026-08-20T00:00:00Z", "to": None},
                    },
                }
            )
        if subcommand == "render":
            content = b"# Bounded report\n"
            artifact = ScriptArtifact(
                "report.md", "text/markdown", hashlib.sha256(content).hexdigest(), content
            )
            return ScriptResult(data={"manifest_sha256": "f" * 64}, artifacts=(artifact,))
        raise AssertionError((name, subcommand))


def _media(collection: str, record_id: str, asset_id: str) -> MediaAsset:
    return MediaAsset(
        collection,
        record_id,
        b"raster",
        "image/tiff",
        "a" * 64,
        "source.tif",
        "manifest",
        asset_id,
        "2.0",
        "affine_crs",
        {},
    )


def _bridge(skills_root, name="eo-vessel-observer", *, legacy=False):
    definition = AGENTS[name]
    if legacy:
        definition = {
            "tools": (
                "catalog_search",
                "catalog_record",
                "stage_raster",
                "ship_analyze",
                "ship_finalize",
                "ship_publish",
                "gkb_publish",
            ),
            "skills": (
                "geonemo-imagery-discovery",
                "geonemo-ship-analysis",
                "geonemo-gkb-publish",
            ),
        }
    modality = "sar" if name == "sar-vessel-observer" else "eo"
    services = _Services(modality)
    managed = "collection_work_get" in definition["tools"]
    durable = "agent_task_get" in definition["tools"]
    bridge = GeoNemoBridge(
        scope=BridgeScope(
            project_id="project-a",
            collections=("allowed",) if name != "report-generator" else (),
            allowed_tools=definition["tools"],
            skills=definition["skills"],
            run_id="run-123",
            skills_commit=TEST_COMMIT,
            agent_name=name,
            agent_revision="0.1.0",
            instance_id="instance" if managed or durable else None,
            execution_contract="geonemo-agent-execution/v1" if durable else None,
            workflow_id="workflow" if managed else None,
            capabilities=("gkb.write",) if managed or durable else (),
        ),
        catalog=SkillCatalog(skills_root, TEST_COMMIT),
        scripts=_Scripts(),
        services=services,
        provider=_Provider() if "ship_analyze" in definition["tools"] else None,
        max_media_bytes=1024,
    )
    return bridge, services


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_mcp_exposes_exact_native_tool_surface(skills_root, name) -> None:
    bridge, _ = _bridge(skills_root, name)

    async def exercise() -> None:
        tools = await create_mcp_server(bridge).list_tools()
        assert {tool.name for tool in tools} == set(AGENTS[name]["tools"])

    asyncio.run(exercise())


def test_mcp_tells_observer_to_use_exact_creation_time_collection(skills_root) -> None:
    bridge, _ = _bridge(skills_root)

    async def exercise() -> None:
        tools = await create_mcp_server(bridge).list_tools()
        catalog_search = next(tool for tool in tools if tool.name == "catalog_search")
        assert '["allowed"]' in catalog_search.description
        assert "not-allowed" not in catalog_search.description

    asyncio.run(exercise())


@pytest.mark.parametrize("next_cursor", ["NA", "Mw", None])
def test_catalog_pagination_preserves_opaque_cursors(
    skills_root, monkeypatch, next_cursor
) -> None:
    bridge, services = _bridge(skills_root)
    calls = []

    async def search(project_id, **kwargs):
        calls.append((project_id, kwargs))
        return {"items": [], "next_cursor": next_cursor}

    monkeypatch.setattr(services, "catalog_search", search)
    result = asyncio.run(bridge.catalog_search("allowed", cursor="NA", limit=1))

    assert calls == [
        (
            "project-a",
            {
                "collection": "allowed",
                "text": None,
                "filters": {},
                "bbox": None,
                "limit": 1,
                "cursor": "NA",
            },
        )
    ]
    assert result["next_cursor"] == next_cursor
    assert result["has_more"] is (next_cursor is not None)


def test_scope_cannot_be_overridden_by_tool_arguments(skills_root) -> None:
    bridge, _ = _bridge(skills_root)
    result = asyncio.run(bridge.catalog_search("allowed"))
    assert result["project_id"] == "project-a"
    assert result["geometry_semantics"] == {
        "bbox_order": ["west", "south", "east", "north"],
        "coverage_analysis": (
            "not_calculated; call catalog_overlap for hotspots or aligned sets"
        ),
        "envelope_warning": (
            "record and collection bboxes are envelopes, not continuous coverage"
        ),
    }
    summary = asyncio.run(bridge.catalog_summary("allowed"))
    assert summary["statistics"]["record_count"] == 592
    extent = asyncio.run(bridge.catalog_extent("allowed"))
    assert extent["extent"]["named_bounds"]["west"] == 44.503231
    assert extent["extent"]["named_bounds"]["south"] == 20.666439116955395
    overlap = asyncio.run(
        bridge.catalog_overlap(
            "allowed",
            "hotspots",
            options={"minimum_count": 2, "limit": 5},
        )
    )
    assert overlap["candidate_count"] == 2
    assert overlap["analysis"]["exactness"] == "exact_within_candidates"
    with pytest.raises(ValueError, match="immutable"):
        asyncio.run(bridge.catalog_search("not-allowed"))
    with pytest.raises(PermissionError, match="unavailable"):
        asyncio.run(_bridge(skills_root, "vessel-fusion-analyst")[0].catalog_search("allowed"))


def test_missing_detector_is_an_honest_bounded_capability_result(skills_root) -> None:
    bridge, _ = _bridge(skills_root, legacy=True)
    bridge._provider = None

    result = asyncio.run(bridge.ship_analyze("opaque-handle"))

    assert result == {
        "status": "unavailable",
        "reason": "no host detector provider is configured for this agent deployment",
        "planned_tiles": 0,
        "successful_tiles": 0,
    }


def test_observer_keeps_detector_state_opaque_and_injects_publication_provenance(
    skills_root,
) -> None:
    bridge, services = _bridge(skills_root, legacy=True)

    async def exercise() -> None:
        staged = await bridge.stage_raster("allowed", "record-1", "rgb")
        assert set(staged) == {"raster_id", "source"}
        detected = await bridge.ship_analyze(staged["raster_id"], max_tiles=1)
        assert set(detected) >= {"detector_run_id", "planned_tiles", "successful_tiles"}
        assert "tile_results" not in detected
        finalized = await bridge.ship_finalize(detected["detector_run_id"])
        assert finalized["count"] == 1
        assert finalized["count_semantics"] == "point_estimate"
        replay = await bridge.ship_finalize(detected["detector_run_id"])
        assert replay["analysis_id"] == finalized["analysis_id"]
        published = await bridge.ship_publish(
            finalized["analysis_id"], "campaign", "work", "harbor"
        )
        assert published["receipt"]["idempotency_key"].startswith("gkb-artifact:")

    asyncio.run(exercise())
    project, draft = services.published[0]
    assert project == "project-a"
    assert draft["project_id"] == "project-a"
    assert draft["visibility"] == "private"
    assert draft["run"] == {
        "run_id": "run-123",
        "agent_name": "eo-vessel-observer",
        "agent_revision": "0.1.0",
        "skills_commit": TEST_COMMIT,
        "provider_revision": "fake-vision/v1",
    }
    assert draft["source"] == {"name": "geonemo-agents", "version": bridge.skill_digest}


def test_report_role_renders_without_accepting_paths(skills_root) -> None:
    bridge, _ = _bridge(skills_root, "report-generator")
    result = asyncio.run(
        bridge.render_report({"schema_version": "geo_change.v3", "status": "complete"})
    )
    assert result["artifacts"][0]["content"] == "# Bounded report\n"
    assert "staging_dir" not in str(result)


def test_sar_observer_rejects_asset_without_polarization_metadata(skills_root) -> None:
    bridge, _ = _bridge(skills_root, "sar-vessel-observer", legacy=True)

    async def exercise() -> None:
        staged = await bridge.stage_raster("allowed", "record-1", "rgb")
        await bridge.ship_analyze(staged["raster_id"])

    with pytest.raises(ValueError, match="polarization"):
        asyncio.run(exercise())


def test_publication_overrides_caller_scope_and_is_retry_stable(skills_root) -> None:
    bridge, services = _bridge(skills_root, "vessel-fusion-analyst")
    draft = {
        "kind": "inference",
        "title": "Fused finding",
        "summary": "Summary",
        "confidence": 0.7,
        "finding": "Finding",
        "created_at": "2026-08-20T00:00:00Z",
        "project_id": "caller-project",
        "visibility": "public",
        "source": {"name": "caller"},
        "run": {"run_id": "caller-run"},
    }

    async def exercise() -> tuple[dict[str, Any], dict[str, Any]]:
        return await bridge.gkb_publish(draft), await bridge.gkb_publish(draft)

    first, second = asyncio.run(exercise())
    assert first == second
    assert services.published[0][1]["artifact_id"] == services.published[1][1]["artifact_id"]
    assert services.published[0][1]["project_id"] == "project-a"
    assert services.published[0][1]["visibility"] == "private"
    assert services.published[0][1]["run"]["run_id"] == "run-123"


def test_layer_and_ontology_tools_preserve_fixed_scope(skills_root):
    from dataclasses import replace

    bridge, services = _bridge(skills_root)
    bridge.scope = replace(
        bridge.scope, allowed_tools=("collection_layers_list", "ontology_search")
    )
    bridge.tools = frozenset(bridge.scope.allowed_tools)
    calls = []

    async def listing(project, **kwargs):
        calls.append((project, kwargs))
        return {"items": []}

    mapped = {"collection_id": "allowed"}

    async def ontology(project, **kwargs):
        return {"document": {"mappings": [mapped]}}

    searches = []

    async def search(project, **kwargs):
        searches.append((project, kwargs))
        return {"evidence": [{"id": "scene-1"}]}

    services.collection_layers_list = listing
    services.ontology_get = ontology
    services.ontology_search = search
    assert asyncio.run(bridge.collection_layers_list("allowed")) == {"items": []}
    with pytest.raises(ValueError, match="immutable server scope"):
        asyncio.run(bridge.collection_layers_list("denied"))
    query = {"ontology_version": "ontology_fixture", "concept": "Scene"}
    assert asyncio.run(bridge.ontology_search(query)) == {"evidence": [{"id": "scene-1"}]}
    assert searches == [("project-a", {"query": query})]
    mapped["collection_id"] = "denied"
    with pytest.raises(ValueError, match="immutable server scope"):
        asyncio.run(bridge.ontology_search(query))
    assert len(searches) == 1
    assert calls == [("project-a", {"collection": "allowed", "after": ""})]
