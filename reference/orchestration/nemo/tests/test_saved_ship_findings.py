# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline integration of the released sensor bridge and pinned knowledge scripts."""

from __future__ import annotations

import asyncio
import copy
import os
import shutil
from pathlib import Path

import pytest
from geonemo_services_client import KnowledgeArtifact, draft_from_dict

from geonemo_agents.bridge import BridgeScope, GeoNemoBridge
from geonemo_agents.config import APPROVED_SKILLS_COMMIT
from geonemo_agents.native import load_native_agent
from geonemo_agents.skills import ScriptRunner, SkillCatalog, SkillError

ROOT = Path(__file__).parents[1]
FILENAME = "S2A_MSIL2A_20260807T065321_N0512_R020_T39RZH_20260807T120617.SAFE"


def test_regional_scan_preserves_authoritative_cursor_and_unknown_footprints(make_bridge):
    bridge, services = make_bridge(count=0, regional=True)
    region = {"type": "Polygon", "coordinates": [[[0, 0], [4, 0], [0, 4], [0, 0]]]}
    outside = {"type": "Polygon", "coordinates": [[[8, 8], [9, 8], [8, 9], [8, 8]]]}

    async def scan(project, *, collection, cursor, filters):
        assert (project, collection, cursor) == ("project", "scenes", "opaque-cursor")
        return {
            "next_cursor": "opaque-next",
            "items": [
                {"id": "inside", "collection": collection, "geometry": region},
                {"id": "outside", "collection": collection, "geometry": outside},
                {"id": "unknown", "collection": collection, "geometry": None},
            ],
        }

    services.catalog_scan = scan
    result = asyncio.run(bridge.catalog_scan("scenes", "opaque-cursor", region=region))
    assert [item["id"] for item in result["items"]] == ["inside"]
    assert result["next_cursor"] == "opaque-next"
    assert result["unresolved"][0]["record_id"] == "unknown"


def test_generic_regional_report_preserves_exact_findings_and_missing_observations(make_bridge):
    seed, seed_services = make_bridge(count=205, run_scope="regional-seed")
    asyncio.run(seed.ship_finding_publish("detector-run", True))
    canonical = KnowledgeArtifact.parse(seed_services.published[0][0])
    bridge, services = make_bridge(count=0, regional=True, run_scope="regional-report")
    reads = []

    async def read(project, artifact_id):
        reads.append((project, artifact_id))
        return {**dict(canonical.metadata), "artifact_id": canonical.artifact_id}

    services.gkb_read = read
    services.fail_publish = True
    criteria = {
        "region": {"type": "Polygon", "coordinates": [[[0, 0], [4, 0], [0, 4], [0, 0]]]}
    }
    missing = [
        {
            "collection": "scenes",
            "record_id": "failed-record",
            "status": "failed",
            "artifact_id": None,
            "error_code": "DETECTOR_FAILED",
        }
    ]
    arguments = (
        [canonical.artifact_id],
        criteria,
        "regional-report-key",
        "2026-10-01T00:00:00Z",
    )
    with pytest.raises(TimeoutError):
        asyncio.run(
            bridge.regional_assessment_publish(*arguments, checkpoint_epoch=2, outcomes=missing)
        )
    result = asyncio.run(
        bridge.regional_assessment_publish(*arguments, checkpoint_epoch=2, outcomes=missing)
    )
    report = KnowledgeArtifact.parse(services.published[0][0])
    evidence = report.metadata["extensions"]["geonemo.regional-ship-assessment/v1"]
    assert evidence["series"][0]["retained_candidate_count"] == 205
    assert evidence["series"][0]["acquired_at"] == "2026-08-07T06:53:21+00:00"
    assert evidence["outcomes"] == missing and not evidence["changes"]
    assert report.metadata["derived_from"] == [canonical.artifact_id]
    assert services.published[0] == services.published[1]
    assert result["receipt"]["artifact_id"] == report.artifact_id
    assert not services.starts and not services.reads


def detector_bundle(sensor: str, count: int) -> dict:
    source = {
        "collection": "scenes",
        "record_id": "opaque-record",
        "product_type": "S2MSI2A" if sensor == "sentinel-2" else "IW_GRDH_1S",
        "canonical_product_name": FILENAME,
        "inventory_sha256": "a" * 64,
        "tree_sha256": "b" * 64,
    }
    completed = "2026-09-11T12:00:00Z"
    run = {
        "schema_version": "vessel-detection-run/v1",
        "id": "detector-run",
        "sensor": sensor,
        "source": {k: source[k] for k in ("collection", "record_id")},
        "status": "succeeded",
        "phase": "complete",
        "cancel_requested": False,
        "created_at": "2026-09-11T11:55:00Z",
        "started_at": "2026-09-11T11:56:00Z",
        "completed_at": completed,
        "result_available": True,
        "error": None,
    }
    detections = [
        {
            "id": f"candidate-{i}",
            "classification": "vessel_candidate",
            "geometry": {"type": "Point", "coordinates": [4.49, 51.91]},
            "confidence": 0.82,
            "score_type": "uncalibrated_model_score",
            "calibrated": False,
        }
        for i in range(count)
    ]
    pages = []
    for start in range(0, max(1, count), 200):
        pages.append(
            {
                "schema_version": "vessel-detection-result/v1",
                "run_id": run["id"],
                "sensor": sensor,
                "source": source,
                "detections": detections[start : start + 200],
                "total": count,
                "next_cursor": str(start + 200) if start + 200 < count else None,
                "limitations": ["Human review required."],
                "provenance": {
                    "service_version": "1.0.0",
                    "tool_version": "1.0.0",
                    "preprocessing_profile": "validated-v1",
                    "model": "detector",
                    "model_revision": "2026-09",
                    "checkpoint_sha256": "c" * 64,
                    "worker_image": "registry.example/worker@sha256:" + "d" * 64,
                },
                "completed_at": completed,
            }
        )
    return {"run": run, "pages": pages}


class Services:
    def __init__(self, bundle):
        self.bundle = bundle
        self.starts = []
        self.reads = []
        self.published = []
        self.fail_publish = False
        self.reports = []
        self.report = {
            "run_id": bundle["run"]["id"],
            "cached": True,
            "manifest": {
                "run_id": bundle["run"]["id"],
                "sensor": bundle["run"]["sensor"],
                "source": copy.deepcopy(bundle["run"]["source"]),
            },
            "resources": [
                {"name": name, "resource_uri": f"vessel-report://detector-run/{name}"}
                for name in ("report.html", "overview.png")
            ],
        }

    async def catalog_search(self, project_id, **kwargs):
        self.search = kwargs
        return {
            "items": [
                {
                    "id": "opaque-record",
                    "collection": "scenes",
                    "metadata": {"filename": FILENAME},
                }
            ],
            "next_cursor": None,
        }

    async def catalog_record(self, project_id, **kwargs):
        return {
            "id": "opaque-record",
            "collection": "scenes",
            "acquired_at": "2026-08-07T06:53:21Z",
            "metadata": {"filename": FILENAME, "cloud_cover": 12},
        }

    async def vessel_start(self, project_id, **kwargs):
        self.starts.append(kwargs)
        return copy.deepcopy(self.bundle["run"])

    async def vessel_status(self, project_id, run_id):
        return copy.deepcopy(self.bundle["run"])

    async def vessel_report(self, project_id, run_id):
        self.reports.append((project_id, run_id))
        return copy.deepcopy(self.report)

    async def vessel_result(self, project_id, run_id, *, limit, cursor):
        self.reads.append(cursor)
        return copy.deepcopy(self.bundle["pages"][int(cursor or 0) // 200])

    async def publish_ship_finding(self, project_id, draft, *, idempotency_key):
        canonical = KnowledgeArtifact.from_draft(draft_from_dict(draft))
        self.published.append((canonical.markdown, idempotency_key))
        if self.fail_publish:
            self.fail_publish = False
            raise TimeoutError("receipt lost")
        return {
            "artifact_id": canonical.artifact_id,
            "content_hash": canonical.content_hash,
            "idempotency_key": idempotency_key,
        }


@pytest.fixture
def make_bridge(tmp_path):
    source = os.environ.get("GEONEMO_TEST_SKILLS_SOURCE")
    if not source:
        if os.environ.get("GEONEMO_REQUIRE_TEST_INPUTS"):
            pytest.fail("required pinned skills source is missing")
        pytest.skip(
            "set GEONEMO_TEST_SKILLS_SOURCE to the exact skills checkout; required in CI"
        )

    def make(sensor="sentinel-2", count=478, *, run_scope="chat-run", regional=False):
        role = "eo" if sensor == "sentinel-2" else "sar"
        definition = load_native_agent(
            ROOT
            / (
                "../maritime/agents/regional-eo-observer-spec"
                if regional
                else f"../maritime/agents/{role}-vessel-observer-spec"
            )
        )
        base = tmp_path / f"{role}-{run_scope}"
        base.mkdir()
        (base / "REVISION").write_text(APPROVED_SKILLS_COMMIT)
        library = base / "skills"
        library.mkdir()
        for name in definition.skills:
            shutil.copytree(
                Path(source) / "skills" / name,
                library / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        scope = BridgeScope(
            "project",
            ("scenes",),
            definition.allowed_tools,
            definition.skills,
            run_scope,
            APPROVED_SKILLS_COMMIT,
            definition.name,
            "agent-release",
            instance_id="instance" if regional else None,
            workflow_id=None,
            execution_contract="geonemo-agent-execution/v1" if regional else None,
            capabilities=("gkb.write",) if regional else (),
        )
        services = Services(detector_bundle(sensor, count))
        scripts = ScriptRunner(
            timeout_seconds=30,
            memory_bytes=1_073_741_824,
            stdin_bytes=4_194_304,
            stdout_bytes=4_194_304,
            stderr_bytes=1_048_576,
            staged_file_bytes=1_048_576,
            staged_total_bytes=1_048_576,
            artifact_bytes=1_048_576,
            artifact_count=10,
        )
        bridge = GeoNemoBridge(
            scope=scope,
            catalog=SkillCatalog(library, APPROVED_SKILLS_COMMIT, definition.skills),
            scripts=scripts,
            services=services,
            provider=None,
            max_media_bytes=1_048_576,
        )
        return bridge, services

    return make


@pytest.mark.parametrize("count", [0, 478])
def test_hosted_sar_report_reuses_completed_run_without_publication(make_bridge, count):
    bridge, services = make_bridge("sentinel-1", count)
    first = asyncio.run(bridge.vessel_detection_render_report("detector-run"))
    second = asyncio.run(bridge.vessel_detection_render_report("detector-run"))
    assert first == second and first["cached"]
    assert first["viewer_path"] == "/vessel-reports/project/detector-run/report.html"
    assert {
        key: value for key, value in first.items() if key != "viewer_path"
    } == services.report
    assert services.reports == [("project", "detector-run")] * 2
    assert not services.starts and not services.published and not services.reads


@pytest.mark.parametrize("violation", ["collection", "sensor", "pending", "failed"])
def test_sar_report_rejects_out_of_scope_or_nonterminal_run_before_render(
    make_bridge, violation
):
    bridge, services = make_bridge("sentinel-1")
    if violation == "collection":
        services.bundle["run"]["source"]["collection"] = "foreign"
    elif violation == "sensor":
        services.bundle["run"]["sensor"] = "sentinel-2"
    else:
        services.bundle["run"]["status"] = violation
    with pytest.raises((PermissionError, SkillError, ValueError)):
        asyncio.run(bridge.vessel_detection_render_report("detector-run"))
    assert not services.reports and not services.starts and not services.published


@pytest.mark.parametrize("violation", ["run", "source", "sensor", "resource", "missing"])
def test_sar_report_rejects_conflicting_report_identity(make_bridge, violation):
    bridge, services = make_bridge("sentinel-1")
    if violation == "run":
        services.report["run_id"] = "foreign-run"
    elif violation == "source":
        services.report["manifest"]["source"]["record_id"] = "foreign-record"
    elif violation == "sensor":
        services.report["manifest"]["sensor"] = "sentinel-2"
    elif violation == "resource":
        services.report["resources"][0]["resource_uri"] = "vessel-report://foreign/report.html"
    else:
        services.report["resources"] = []
    with pytest.raises(SkillError, match=r"report|resources"):
        asyncio.run(bridge.vessel_detection_render_report("detector-run"))
    assert not services.starts and not services.published


def test_eo_role_does_not_gain_sar_or_report_permission(make_bridge):
    bridge, services = make_bridge("sentinel-2")
    with pytest.raises(PermissionError, match="unavailable"):
        asyncio.run(bridge.vessel_detection_render_report("detector-run"))
    assert not services.reports


@pytest.mark.parametrize("sensor", ["sentinel-1", "sentinel-2"])
@pytest.mark.parametrize("count", [0, 478])
def test_complete_saved_finding_uses_exact_pages_without_inference(make_bridge, sensor, count):
    bridge, services = make_bridge(sensor, count)
    result = asyncio.run(bridge.ship_finding_publish("detector-run", True))
    assert result["retained_count"] == count
    assert len(services.reads) == max(1, (count + 199) // 200)
    assert not services.starts
    canonical = KnowledgeArtifact.parse(services.published[0][0])
    metadata = canonical.metadata
    assert len(metadata["extensions"]["geonemo.ship-detection/v4"]["detections"]) == count
    assert metadata["valid_time"]["from"].startswith("2026-08-07")
    assert "geonemo.ship-observation/v4" not in metadata["extensions"]
    assert result["viewer_path"] == f"/gkb/{canonical.artifact_id}"


def test_lost_receipt_retry_preserves_bytes_key_and_does_not_read_again(make_bridge):
    bridge, services = make_bridge()
    services.fail_publish = True
    with pytest.raises(TimeoutError):
        asyncio.run(bridge.ship_finding_publish("detector-run", True))
    before = list(services.reads)
    asyncio.run(bridge.ship_finding_publish("detector-run", True))
    assert services.published[0] == services.published[1]
    assert services.reads == before


def test_process_restart_keeps_canonical_identity_without_new_inference(make_bridge):
    first, a = make_bridge(run_scope="first")
    second, b = make_bridge(run_scope="second")
    asyncio.run(first.ship_finding_publish("detector-run", True))
    asyncio.run(second.ship_finding_publish("detector-run", True))
    assert a.published == b.published
    assert not a.starts and not b.starts


@pytest.mark.parametrize(
    "mutation", ["failed", "duplicate", "count", "source", "cursor", "sensor"]
)
def test_bad_result_never_publishes(make_bridge, mutation):
    bridge, services = make_bridge()
    if mutation == "failed":
        services.bundle["run"]["status"] = "failed"
    elif mutation == "duplicate":
        services.bundle["pages"][1]["detections"][0]["id"] = "candidate-0"
    elif mutation == "count":
        services.bundle["pages"][0]["total"] = 479
    elif mutation == "source":
        services.bundle["run"]["source"]["collection"] = "other"
    elif mutation == "cursor":
        services.bundle["pages"][1]["next_cursor"] = "200"
    elif mutation == "sensor":
        services.bundle["run"]["sensor"] = "sentinel-1"
    with pytest.raises((SkillError, PermissionError, ValueError)):
        asyncio.run(bridge.ship_finding_publish("detector-run", True))
    assert not services.published and not services.starts


def test_request_required_and_exact_search_preserves_filename(make_bridge):
    bridge, services = make_bridge()
    with pytest.raises(PermissionError):
        asyncio.run(bridge.ship_finding_publish("detector-run"))
    asyncio.run(
        bridge.catalog_search("scenes", filters={"filename": FILENAME}, cursor="cursor")
    )
    assert services.search["filters"]["filename"] == FILENAME
    assert services.search["text"] is None
    assert services.search["cursor"] == "cursor"
    assert not services.reads and not services.published


REGION = {"type": "Polygon", "coordinates": [[[0, 0], [4, 0], [0, 4], [0, 0]]]}


def regional_record(identifier, coordinates):
    return {
        "id": identifier,
        "collection": "scenes",
        "geometry": {"type": "Polygon", "coordinates": [coordinates]},
        "metadata": {
            "filename": FILENAME,
            "sensor": "msi",
            "product": "S2MSI2A",
            "acquired_start": "2026-08-07T06:53:21.024000Z",
            "provider_metadata": {"large_inventory": "omit from region shortlist"},
        },
    }


def test_region_search_selects_actual_polygons_and_keeps_opaque_cursor(
    make_bridge, monkeypatch
):
    bridge, services = make_bridge()
    inside = regional_record("opaque:inside", [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]])
    outside = regional_record("opaque:outside", [[3, 3], [4, 3], [4, 4], [3, 4], [3, 3]])
    calls = []

    async def search(project_id, **kwargs):
        calls.append((project_id, kwargs))
        return {"items": [inside, outside], "next_cursor": "NA", "total": 44}

    monkeypatch.setattr(services, "catalog_search", search)
    result = asyncio.run(
        bridge.catalog_search(
            "scenes",
            region=REGION,
            cursor="Mw",
            filters={"product": "S2MSI2A"},
            limit=2,
        )
    )
    assert calls == [
        (
            "project",
            {
                "collection": "scenes",
                "text": None,
                "filters": {"product": "S2MSI2A"},
                "bbox": (0.0, 0.0, 4.0, 4.0),
                "limit": 2,
                "cursor": "Mw",
            },
        )
    ]
    assert [item["id"] for item in result["items"]] == ["opaque:inside"]
    assert result["items"][0]["acquired_at"] == "2026-08-07T06:53:21.024000Z"
    assert "provider_metadata" not in result["items"][0]["metadata"]
    assert result["next_cursor"] == "NA" and result["has_more"] is True
    assert result["spatial_selection"]["excluded_count"] == 1
    assert result["spatial_selection"]["geometry_basis"] == "catalog_footprint"
    assert result["footprints_verified"] is True
    assert result["total_semantics"] == "bounding_box_candidates_not_polygon_matches"
    assert not services.starts and not services.published


@pytest.mark.parametrize("cursor", ["NA", None])
def test_empty_selected_region_page_preserves_original_candidate_pagination(
    make_bridge,
    monkeypatch,
    cursor,
):
    bridge, services = make_bridge()
    outside = regional_record("outside", [[3, 3], [4, 3], [4, 4], [3, 4], [3, 3]])

    async def search(project_id, **kwargs):
        return {"items": [outside], "next_cursor": cursor, "total": 44}

    monkeypatch.setattr(services, "catalog_search", search)
    result = asyncio.run(bridge.catalog_search("scenes", region=REGION))
    assert result["items"] == []
    assert result["next_cursor"] == cursor
    assert result["has_more"] is (cursor is not None)
    assert result["spatial_selection"]["candidate_count"] == 1


def test_missing_region_source_footprint_is_unknown_not_absent(make_bridge, monkeypatch):
    bridge, services = make_bridge()

    async def search(project_id, **kwargs):
        return {"items": [{"id": "unknown", "collection": "scenes"}], "next_cursor": None}

    monkeypatch.setattr(services, "catalog_search", search)
    result = asyncio.run(bridge.catalog_search("scenes", region=REGION))
    assert result["items"] == []
    assert result["footprints_verified"] is False
    assert result["spatial_selection"]["unverified"][0]["record_id"] == "unknown"
    assert result["spatial_selection"]["excluded_count"] == 0


def test_region_search_rejects_conflicting_bounds_and_foreign_records(make_bridge, monkeypatch):
    bridge, services = make_bridge()
    with pytest.raises(ValueError, match="mutually exclusive"):
        asyncio.run(bridge.catalog_search("scenes", region=REGION, bbox=[0, 0, 4, 4]))

    async def search(project_id, **kwargs):
        return {
            "items": [{"id": "foreign", "collection": "other", "geometry": REGION}],
            "next_cursor": None,
        }

    monkeypatch.setattr(services, "catalog_search", search)
    with pytest.raises(PermissionError, match="authorized collection"):
        asyncio.run(bridge.catalog_search("scenes", region=REGION))
    assert not services.starts and not services.published


def managed(bridge, services, *, stage="publish_finding", grant=True):
    from dataclasses import replace

    from geonemo_services_client import stable_artifact_id

    bridge.scope = replace(
        bridge.scope,
        instance_id="instance",
        workflow_id="workflow",
        capabilities=("gkb.write",) if grant else (),
    )
    work = {
        "id": "work",
        "instance_id": "instance",
        "workflow_id": "workflow",
        "project_id": "project",
        "collection": "scenes",
        "record_id": "opaque-record",
        "sensor": services.bundle["run"]["sensor"],
        "stage": stage,
        "run_id": "detector-run",
        "publication_key": "managed-publication",
        "artifact_id": stable_artifact_id("managed-publication"),
        "artifact_created_at": "2026-09-11T12:00:00Z",
        "supersedes": [],
        "inventory_sha256": "a" * 64,
        "tree_sha256": "b" * 64,
        "lease_epoch": 7,
        "frozen_markdown": None,
    }
    services.work = work
    services.freezes = []
    services.receipt_lost = False

    async def get(*args):
        return copy.deepcopy(services.work)

    async def start(*args, sensor, lease_epoch, assignment_token):
        assert assignment_token == "t" * 64
        assert lease_epoch == 7 and sensor == work["sensor"]
        services.starts.append((args, sensor, lease_epoch))
        return copy.deepcopy(services.bundle["run"])

    async def freeze(*args, markdown, lease_epoch, assignment_token):
        assert assignment_token == "t" * 64
        assert lease_epoch == 7
        if services.work["frozen_markdown"] is not None:
            assert markdown == services.work["frozen_markdown"]
        services.work["frozen_markdown"] = markdown
        services.freezes.append(markdown)
        return copy.deepcopy(services.work)

    async def publish(*args, lease_epoch, assignment_token):
        assert assignment_token == "t" * 64
        assert lease_epoch == 7
        canonical = KnowledgeArtifact.parse(services.work["frozen_markdown"])
        services.published.append((canonical.markdown, services.work["publication_key"]))
        if services.receipt_lost:
            services.work["stage"] = "wait_visualization"
            services.work["receipt"] = {
                "artifact_id": canonical.artifact_id,
                "content_hash": canonical.content_hash,
            }
            services.receipt_lost = False
            raise TimeoutError("receipt lost after server commit")
        return {"artifact_id": canonical.artifact_id, "content_hash": canonical.content_hash}

    services.collection_work_get = get
    services.collection_work_start = start
    services.collection_work_freeze = freeze
    services.collection_work_publish = publish
    return work


@pytest.mark.parametrize("sensor", ["sentinel-1", "sentinel-2"])
@pytest.mark.parametrize("count", [0, 478])
def test_managed_publication_freezes_all_pages_with_server_identity(make_bridge, sensor, count):
    bridge, services = make_bridge(sensor, count)
    work = managed(bridge, services)
    result = asyncio.run(bridge.ship_finding_publish("detector-run", True, "work", "t" * 64))
    artifact = KnowledgeArtifact.parse(services.freezes[0])
    assert artifact.artifact_id == work["artifact_id"]
    assert (
        len(artifact.metadata["extensions"]["geonemo.ship-detection/v4"]["detections"]) == count
    )
    assert services.published[0][1] == work["publication_key"]
    assert not services.starts
    assert result["visualization_status"] == "pending_services_verification"


def test_managed_restart_uses_server_frozen_bytes_without_result_reads(make_bridge):
    first, a = make_bridge(run_scope="managed-first")
    managed(first, a)
    a.receipt_lost = True
    with pytest.raises(TimeoutError):
        asyncio.run(first.ship_finding_publish("detector-run", True, "work", "t" * 64))
    second, b = make_bridge(run_scope="managed-restart")
    managed(second, b)
    b.work = copy.deepcopy(a.work)
    asyncio.run(second.ship_finding_publish("detector-run", True, "work", "t" * 64))
    assert not b.published
    assert not b.reads and not b.starts and not b.freezes


@pytest.mark.parametrize(
    "fault", ["scope", "stage", "sensor", "source", "run", "hash", "grant"]
)
def test_managed_publication_rejects_wrong_assignment(make_bridge, fault):
    bridge, services = make_bridge()
    work = managed(bridge, services, grant=fault != "grant")
    if fault == "scope":
        work["workflow_id"] = "another"
    elif fault == "stage":
        work["stage"] = "start_detection"
    elif fault == "sensor":
        work["sensor"] = "sentinel-1"
    elif fault == "source":
        work["record_id"] = "other-record"
    elif fault == "run":
        work["run_id"] = "other-run"
    elif fault == "hash":
        work["tree_sha256"] = "c" * 64
    with pytest.raises((PermissionError, SkillError)):
        asyncio.run(bridge.ship_finding_publish("detector-run", True, "work", "t" * 64))
    assert not services.freezes and not services.published and not services.starts


@pytest.mark.parametrize("sensor", ["sentinel-1", "sentinel-2"])
def test_managed_start_uses_server_identity_and_fencing(make_bridge, sensor):
    bridge, services = make_bridge(sensor)
    work = managed(bridge, services, stage="start_detection")
    operation = getattr(bridge, sensor.replace("-", "_") + "_vessel_detection_start")
    asyncio.run(operation("scenes", "opaque-record", "work", "t" * 64))
    assert services.starts[0][0][-1] == "work"
    with pytest.raises(PermissionError):
        asyncio.run(operation("scenes", "other-record", "work", "t" * 64))
    work["stage"] = "publish_finding"
    with pytest.raises(PermissionError):
        asyncio.run(operation("scenes", "opaque-record", "work", "t" * 64))


@pytest.mark.parametrize("token", [None, "short"])
def test_managed_tools_fail_closed_without_task_assignment_token(make_bridge, token):
    bridge, services = make_bridge()
    managed(bridge, services)
    with pytest.raises(PermissionError, match="assigned task token"):
        asyncio.run(bridge.ship_finding_publish("detector-run", True, "work", token))
    services.work["stage"] = "start_detection"
    with pytest.raises(PermissionError, match="assigned task token"):
        asyncio.run(
            bridge.sentinel_2_vessel_detection_start("scenes", "opaque-record", "work", token)
        )
    assert not services.starts and not services.freezes and not services.published
