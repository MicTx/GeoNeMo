# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills/geonemo-ship-knowledge"
SCRIPTS = SKILL / "scripts"


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def invoke(script: str, command: str, payload: dict[str, Any], expected: int = 0) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, str(SCRIPTS / script), command],
        input=canonical(payload),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert completed.returncode == expected, completed.stderr
    result = json.loads(completed.stdout)
    assert result["ok"] is (expected == 0)
    return result


def candidate(identifier: str, longitude: float = 4.49) -> dict[str, Any]:
    return {
        "id": identifier,
        "classification": "vessel_candidate",
        "geometry": {"type": "Point", "coordinates": [longitude, 51.91]},
        "confidence": 0.82,
        "score_type": "uncalibrated_model_score",
        "calibrated": False,
        "estimated_length_m": 42.0,
    }


def source(sensor: str) -> dict[str, Any]:
    is_s2 = sensor == "sentinel-2"
    return {
        "collection": "sentinel-2-l2a" if is_s2 else "sentinel-1-grd",
        "record_id": "S2A-L2A-PRODUCT" if is_s2 else "S1A-IW-GRD-PRODUCT",
        "product_type": "S2MSI2A" if is_s2 else "IW_GRDH_1S",
        "canonical_product_name": "PRODUCT.SAFE",
        "inventory_sha256": "a" * 64,
        "tree_sha256": "b" * 64,
    }


def provenance(sensor: str) -> dict[str, Any]:
    suffix = "s2" if sensor == "sentinel-2" else "s1"
    return {
        "service_version": "1.0.0",
        "tool_version": "1.0.0",
        "preprocessing_profile": f"{suffix}-validated-v1",
        "model": f"{suffix}-vessel-detector",
        "model_revision": "2026-09",
        "checkpoint_sha256": "c" * 64,
        "worker_image": f"registry.example/{suffix}-worker@sha256:{'d' * 64}",
    }


def bundle(sensor: str = "sentinel-2", detections: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    detections = detections if detections is not None else [candidate("candidate-001")]
    run_id = "run-s2-001" if sensor == "sentinel-2" else "run-s1-001"
    completed_at = "2026-09-11T12:00:00Z"
    exact_source = source(sensor)
    run = {
        "schema_version": "vessel-detection-run/v1",
        "id": run_id,
        "sensor": sensor,
        "source": {key: exact_source[key] for key in ("collection", "record_id")},
        "status": "succeeded",
        "phase": "complete",
        "cancel_requested": False,
        "created_at": "2026-09-11T11:55:00Z",
        "started_at": "2026-09-11T11:56:00Z",
        "completed_at": completed_at,
        "result_available": True,
        "error": None,
    }
    page = {
        "schema_version": "vessel-detection-result/v1",
        "run_id": run_id,
        "sensor": sensor,
        "source": exact_source,
        "detections": detections,
        "total": len(detections),
        "next_cursor": None,
        "limitations": ["Cloud clutter may cause false positives."] if sensor == "sentinel-2" else [],
        "provenance": provenance(sensor),
        "completed_at": completed_at,
    }
    return {"run": run, "result_pages": [page]}


def build_payload(sensor: str = "sentinel-2") -> dict[str, Any]:
    return {
        "bundle": bundle(sensor),
        "campaign_id": "campaign-2026q3",
        "work_key": f"work-{sensor}",
        "region_id": "harbor-a",
        "limitations": ["Human review required."],
        "idempotency_key": f"ship-{sensor}-v1",
    }


def draft(sensor: str = "sentinel-2") -> dict[str, Any]:
    return invoke("build_ship_observation.py", "build", build_payload(sensor))["data"]["draft"]


def test_validates_cursor_exhausted_service_bundle() -> None:
    result = invoke("validate_ship_artifact.py", "validate-service-bundle", bundle())["data"]
    assert result["analysis"]["source"]["product_type"] == "S2MSI2A"
    assert result["analysis"]["total"] == 1
    assert len(result["analysis_digest"]) == 64


def test_rejects_incomplete_or_duplicate_pages() -> None:
    value = bundle(detections=[candidate("candidate-001"), candidate("candidate-002", 4.5)])
    first = copy.deepcopy(value["result_pages"][0])
    second = copy.deepcopy(first)
    first["detections"] = [first["detections"][0]]
    first["next_cursor"] = "cursor-2"
    second["detections"] = [second["detections"][1]]
    value["result_pages"] = [first]
    failed = invoke("validate_ship_artifact.py", "validate-service-bundle", value, expected=2)
    assert "cursor-exhausted" in failed["error"]["message"]
    value["result_pages"] = [first, second]
    assert invoke("validate_ship_artifact.py", "validate-service-bundle", value)["data"]["analysis"]["total"] == 2
    value["result_pages"][1]["detections"][0]["id"] = "candidate-001"
    failed = invoke("validate_ship_artifact.py", "validate-service-bundle", value, expected=2)
    assert "duplicate" in failed["error"]["message"]


def test_rejects_failed_run_and_run_result_mismatch() -> None:
    value = bundle()
    value["run"]["status"] = "failed"
    failed = invoke("validate_ship_artifact.py", "validate-service-bundle", value, expected=2)
    assert "succeeded" in failed["error"]["message"]
    value = bundle()
    value["result_pages"][0]["sensor"] = "sentinel-1"
    failed = invoke("validate_ship_artifact.py", "validate-service-bundle", value, expected=2)
    assert "identity mismatch" in failed["error"]["message"]


def test_builds_l2a_observation_without_inventing_domain_or_coverage() -> None:
    result = invoke("build_ship_observation.py", "build", build_payload())["data"]
    observation = result["draft"]["extensions"]["geonemo.ship-observation/v4"]
    assert observation["source"]["product_type"] == "S2MSI2A"
    assert observation["count_semantics"] == "retained_candidates"
    assert "coverage" not in observation and "domain_shift_unvalidated" not in canonical(result)
    assert "valid_time" not in result["draft"] and "geometry" not in result["draft"]


def test_catalog_context_is_same_source_and_accepts_polygon() -> None:
    payload = build_payload()
    payload["catalog_context"] = {
        "collection": "sentinel-2-l2a",
        "record_id": "S2A-L2A-PRODUCT",
        "acquired_at": "2026-09-11T10:00:00Z",
        "source_geometry": {
            "type": "Polygon",
            "coordinates": [[[4.0, 51.0], [5.0, 51.0], [5.0, 52.0], [4.0, 51.0]]],
        },
    }
    result = invoke("build_ship_observation.py", "build", payload)["data"]["draft"]
    assert result["valid_time"]["from"] == "2026-09-11T10:00:00Z"
    payload["catalog_context"]["record_id"] = "OTHER"
    failed = invoke("build_ship_observation.py", "build", payload, expected=2)
    assert "does not identify" in failed["error"]["message"]


def test_artifact_validation_detects_tamper_and_preserves_opaque_extension() -> None:
    artifact = draft()
    artifact["extensions"]["vendor.example/review-v7"] = {"quality": "reviewed", "flags": [1, 2]}
    result = invoke("validate_ship_artifact.py", "validate", artifact)["data"]
    assert result["opaque_extensions"] == {"vendor.example/review-v7": {"quality": "reviewed", "flags": [1, 2]}}
    artifact["extensions"]["geonemo.ship-detection/v4"]["detections"][0]["confidence"] = 0.1
    failed = invoke("validate_ship_artifact.py", "validate", artifact, expected=2)
    assert "analysis_digest" in failed["error"]["message"] or "disagree" in failed["error"]["message"]


def test_exact_read_validation_requires_and_matches_artifact_id() -> None:
    artifact = draft()
    result = invoke(
        "validate_ship_artifact.py",
        "validate-exact-read",
        {"artifact_id": "ship-observation-001", "artifact": artifact},
    )["data"]
    assert result["artifact_id"] == "ship-observation-001"
    artifact["artifact_id"] = "ship-observation-other"
    failed = invoke(
        "validate_ship_artifact.py",
        "validate-exact-read",
        {"artifact_id": "ship-observation-001", "artifact": artifact},
        expected=2,
    )
    assert "does not match" in failed["error"]["message"]


def report_payload() -> dict[str, Any]:
    s1 = draft("sentinel-1")
    s2 = draft("sentinel-2")
    return {
        "observations": [
            {"artifact_id": "ship-obs-s2", "artifact": s2},
            {"artifact_id": "ship-obs-s1", "artifact": s1},
        ],
        "query": {"region_id": "harbor-a"},
        "limitations": ["Two provided observations only."],
        "idempotency_key": "campaign-2026q3-report-v1",
    }


def test_report_is_deterministic_and_derives_series_coverage_and_lineage() -> None:
    payload = report_payload()
    first = invoke("build_ship_report.py", "build", payload)["data"]
    second = invoke("build_ship_report.py", "build", payload)["data"]
    assert first == second
    assert first["source_artifact_ids"] == ["ship-obs-s1", "ship-obs-s2"]
    assert first["candidate_summary"]["sum_retained_candidates"] == 2
    assert first["coverage"]["campaign_completeness"] == "unknown"
    assert len(first["provenance_strata"]) == 2
    report_extension = first["commit_plan"][-1]["draft"]["extensions"]["geonemo.ship-report/v1"]
    assert report_extension["watermark_time_basis"] == "detector_processing_completion"
    assert [item["artifact_id"] for item in first["series"]] == ["ship-obs-s1", "ship-obs-s2"]
    assert first["commit_plan"][-1]["idempotency_key"] == payload["idempotency_key"]
    report = first["commit_plan"][-1]["draft"]
    assert invoke("validate_ship_artifact.py", "validate", report)["ok"] is True


def test_report_rejects_caller_authored_series_and_duplicate_ids() -> None:
    payload = report_payload()
    payload["series"] = []
    failed = invoke("build_ship_report.py", "build", payload, expected=2)
    assert "unknown fields" in failed["error"]["message"]
    payload = report_payload()
    payload["observations"].append(copy.deepcopy(payload["observations"][0]))
    failed = invoke("build_ship_report.py", "build", payload, expected=2)
    assert "unique" in failed["error"]["message"]


def test_report_rejects_mixed_campaigns() -> None:
    payload = report_payload()
    payload["observations"][1]["artifact"]["extensions"]["geonemo.ship-observation/v4"]["campaign_id"] = "other"
    failed = invoke("build_ship_report.py", "build", payload, expected=2)
    assert "one campaign_id" in failed["error"]["message"]


def test_validator_recomputes_report_totals_and_lineage_hash() -> None:
    report = invoke("build_ship_report.py", "build", report_payload())["data"]["commit_plan"][-1]["draft"]
    tampered = copy.deepcopy(report)
    tampered["extensions"]["geonemo.ship-report/v1"]["candidate_summary"]["sum_retained_candidates"] = 999
    failed = invoke("validate_ship_artifact.py", "validate", tampered, expected=2)
    assert "candidate_summary" in failed["error"]["message"]
    tampered = copy.deepcopy(report)
    tampered["extensions"]["geonemo.ship-lineage/v1"]["source_set_sha256"] = "0" * 64
    failed = invoke("validate_ship_artifact.py", "validate", tampered, expected=2)
    assert "source_set_sha256" in failed["error"]["message"]


def test_validator_rejects_report_content_address_tamper() -> None:
    report = invoke("build_ship_report.py", "build", report_payload())["data"]["commit_plan"][-1]["draft"]
    report["finding"] = "A different finding."
    failed = invoke("validate_ship_artifact.py", "validate", report, expected=2)
    assert "finding" in failed["error"]["message"]


def test_validator_checks_complete_commit_plan() -> None:
    result = invoke("build_ship_report.py", "build", report_payload())["data"]
    validated = invoke(
        "validate_ship_artifact.py",
        "validate-commit-plan",
        {"commit_plan": result["commit_plan"]},
    )["data"]
    assert validated["commit_plan_sha256"] == result["commit_plan_sha256"]
    tampered = copy.deepcopy(result["commit_plan"])
    tampered[-1]["idempotency_key"] = ""
    failed = invoke(
        "validate_ship_artifact.py",
        "validate-commit-plan",
        {"commit_plan": tampered},
        expected=2,
    )
    assert "idempotency_key" in failed["error"]["message"]


def test_builder_rejects_non_ascii_idempotency_key() -> None:
    payload = build_payload()
    payload["idempotency_key"] = "ship-étude"
    failed = invoke("build_ship_observation.py", "build", payload, expected=2)
    assert "visible ASCII" in failed["error"]["message"]


def test_standalone_finding_freezes_identity_and_keeps_all_478_candidates():
    payload = {"bundle": bundle(detections=[candidate(f"candidate-{i:04}") for i in range(478)]),
               "limitations": [], "idempotency_key": "standalone-478", "artifact_id": "gkb_standalone478",
               "created_at": "2026-10-01T20:00:00Z", "project_id": "ships"}
    payload["catalog_context"] = {"collection": "sentinel-2-l2a", "record_id": "S2A-L2A-PRODUCT",
                                  "acquired_at": "2026-08-13T07:13:21.024Z", "cloud_cover": 12.5}
    first = invoke("build_ship_observation.py", "build-finding", payload)["data"]
    assert first == invoke("build_ship_observation.py", "build-finding", payload)["data"]
    finding = first["draft"]
    assert set(finding["extensions"]) == {"geonemo.ship-detection/v4"}
    assert finding["artifact_id"] == payload["artifact_id"]
    assert finding["created_at"] != finding["valid_time"]["from"]
    assert finding["measures"]["retained_candidates"]["value"] == 478
    assert finding["measures"]["catalog_cloud_cover"]["value"] == 12.5
    assert len(finding["extensions"]["geonemo.ship-detection/v4"]["detections"]) == 478
    assert "uncalibrated" in finding["finding"]
    invoke("validate_ship_artifact.py", "validate", finding)
    payload["bundle"]["run"]["status"] = "failed"
    invoke("build_ship_observation.py", "build-finding", payload, expected=2)


def regional_row(identity, acquired, count, *, geometry=True):
    payload = {
        "bundle": bundle(detections=[candidate(f"candidate-{i}") for i in range(count)]),
        "limitations": [], "idempotency_key": identity, "artifact_id": identity,
        "created_at": "2026-10-01T20:00:00Z", "project_id": "ships",
        "catalog_context": {
            "collection": "sentinel-2-l2a", "record_id": "S2A-L2A-PRODUCT",
        },
    }
    if acquired:
        payload["catalog_context"]["acquired_at"] = acquired
    if geometry:
        payload["catalog_context"]["source_geometry"] = {
            "type": "Polygon", "coordinates": [[[0, 0], [1, 0], [0, 1], [0, 0]]],
        }
    artifact = invoke("build_ship_observation.py", "build-finding", payload)["data"]["draft"]
    return invoke("build_regional_ship_report.py", "summarize", {
        "artifact_id": identity, "artifact": artifact,
    })["data"]


def regional_report(rows):
    return invoke("build_regional_ship_report.py", "build", {
        "rows": rows, "outcomes": [], "criteria": {"region": "offline"},
        "checkpoint_epoch": 2, "artifact_id": "gkb_regional", "project_id": "ships",
        "created_at": "2026-10-01T20:00:00Z",
    })["data"]["draft"]


def test_regional_assessment_uses_acquisition_time_includes_zero_and_qualifies_delta():
    later = regional_row("gkb_later", "2026-09-02T07:00:00Z", 3)
    earlier = regional_row("gkb_earlier", "2026-09-01T07:00:00+00:00", 0)
    draft = regional_report([later, earlier])
    extension = draft["extensions"]["geonemo.regional-ship-assessment/v1"]
    assert [row["artifact_id"] for row in extension["series"]] == ["gkb_earlier", "gkb_later"]
    assert extension["changes"][0]["candidate_count_delta"] == 3
    assert extension["ordering_time_basis"] == "source_acquisition_time"
    assert "increased (+3)" in draft["finding"]
    assert "observable coverage remains unknown" in draft["finding"]
    assert not any("sum" in key for key in extension)
    assert draft == regional_report([earlier, later])


def test_regional_assessment_does_not_compare_missing_or_ambiguous_coverage():
    first = regional_row("gkb_first", "2026-09-01T07:00:00Z", 2)
    second = regional_row("gkb_second", "2026-09-01T07:00:00Z", 4)
    later = regional_row("gkb_later", "2026-09-02T07:00:00Z", 1)
    unknown = regional_row("gkb_unknown", None, 0, geometry=False)
    draft = regional_report([later, unknown, first, second])
    assert not draft["extensions"]["geonemo.regional-ship-assessment/v1"]["changes"]
    assert "No direct temporal change" in draft["finding"]
    later["detector_profile_sha256"] = "a" * 64
    assert not regional_report([first, later])["extensions"]["geonemo.regional-ship-assessment/v1"]["changes"]


def test_regional_summary_rejects_incomplete_or_changed_detection_evidence():
    payload = build_payload()
    artifact = invoke("build_ship_observation.py", "build", payload)["data"]["draft"]
    artifact["artifact_id"] = "gkb_tampered"
    artifact["document_type"] = "finding"
    artifact["extensions"]["geonemo.ship-detection/v4"]["total"] += 1
    invoke("build_regional_ship_report.py", "summarize", {
        "artifact_id": "gkb_tampered", "artifact": artifact,
    }, expected=2)
