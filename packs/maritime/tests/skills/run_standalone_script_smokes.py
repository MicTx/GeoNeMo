# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the maritime pack's skill scripts from copied standalone packages.

Uses the toolkit's standalone smoke runner (skills/tests/run_standalone_script_smokes.py),
so ``skills/tests/skill_contracts.py --script-smoke`` can run it the same way.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

REPOSITORY = Path(__file__).resolve().parents[4]
_SPEC = importlib.util.spec_from_file_location(
    "geonemo_toolkit_script_smokes", REPOSITORY / "skills/tests/run_standalone_script_smokes.py"
)
assert _SPEC is not None and _SPEC.loader is not None
toolkit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(toolkit)
invoke = toolkit.invoke

EXPECTED_SCRIPTS = {
    "geonemo-sentinel-1-vessel-detection": {"render_vessel_report.py", "vessel_report_common.py"},
    "geonemo-sentinel-2-vessel-detection": {"render_vessel_report.py", "vessel_report_common.py"},
    "geonemo-ship-knowledge": {
        "build_regional_ship_report.py",
        "build_ship_observation.py",
        "build_ship_report.py",
        "validate_ship_artifact.py",
    },
}


def smoke_sentinel_2_visual_report(skill: Path, uv: str, *, sensor="sentinel-2") -> None:
    s1 = sensor == "sentinel-1"
    collection = "sentinel-1-iw-grd" if s1 else "sentinel-2-l2a"
    record_id = "S1A-SMOKE" if s1 else "S2A-SMOKE"
    staging = skill / ".script-smoke-staging"
    output = staging / "output"
    output.mkdir(parents=True)
    rows, columns = np.indices((64, 64))
    band_descriptors = []
    for band, offset in ((("VV", 100),) if s1 else (("B04", 100), ("B03", 200), ("B02", 300))):
        filename = f"{band}.tif"
        path = staging / filename
        values = (rows * 4 + columns * 3 + offset).astype(np.uint16)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            dtype="uint16",
            count=1,
            width=64,
            height=64,
            crs="EPSG:4326",
            transform=from_origin(4.0, 52.0, 0.001, 0.001),
            nodata=0,
        ) as dataset:
            dataset.write(values, 1)
        band_descriptors.append({
            "band": band,
            "collection": collection,
            "record_id": record_id,
            "asset_id": f"smoke-{band.lower()}",
            "media_contract_version": "2.1" if s1 else "2.0",
            "media_type": "image/tiff",
            "media_role": "source",
            "georeferencing_method": "affine_crs",
            "file": filename,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    result = invoke(
        skill,
        "render_vessel_report.py",
        ["render", "--staging-dir", str(staging), "--output-dir", "output"],
        {
            "result_pages": [{
                "schema_version": "vessel-detection-result/v1",
                "run_id": "run-s2-visual-smoke",
                "sensor": sensor,
                "source": {
                    "collection": collection,
                    "record_id": record_id,
                    "product_type": "GRD" if s1 else "S2MSI2A",
                    "canonical_product_name": record_id + ".SAFE",
                    "inventory_sha256": "a" * 64,
                    "tree_sha256": "b" * 64,
                },
                "detections": [{
                    "id": "candidate-001",
                    "classification": "vessel_candidate",
                    "geometry": {"type": "Point", "coordinates": [4.032, 51.968]},
                    "confidence": 0.82,
                    "score_type": "uncalibrated_model_score",
                    "calibrated": False,
                }],
                "total": 1,
                "next_cursor": None,
                "limitations": ["Synthetic fixture only."],
                "provenance": {
                    "service_version": "1.0.0",
                    "tool_version": "1.0.0",
                    "preprocessing_profile": "s2-nine-band-l2a-v1",
                    "model": "s2-vessel-detector",
                    "model_revision": "2026-09",
                    "checkpoint_sha256": "c" * 64,
                    "worker_image": f"registry.example/s2-worker@sha256:{'d' * 64}",
                },
                "completed_at": "2026-09-18T12:00:00Z",
            }],
            "bands": band_descriptors,
        },
        uv,
    )
    assert result["data"]["manifest"]["schema_version"] == "vessel-detection-visual-report/v1"
    assert (output / "overview.png").is_file()
    assert (output / "candidate-sheet-001.png").is_file()
    assert (output / "manifest.json").is_file()


def smoke_ship_knowledge(skill: Path, uv: str) -> None:
    source = {
        "collection": "sentinel-2-l2a",
        "record_id": "S2A-SMOKE",
        "product_type": "S2MSI2A",
        "canonical_product_name": "S2A-SMOKE.SAFE",
        "inventory_sha256": "a" * 64,
        "tree_sha256": "b" * 64,
    }
    completed_at = "2026-09-12T00:02:00Z"
    bundle = {
        "run": {
            "schema_version": "vessel-detection-run/v1",
            "id": "run-s2-smoke",
            "sensor": "sentinel-2",
            "source": {"collection": source["collection"], "record_id": source["record_id"]},
            "status": "succeeded",
            "phase": "complete",
            "cancel_requested": False,
            "created_at": "2026-09-12T00:00:00Z",
            "started_at": "2026-09-12T00:00:01Z",
            "completed_at": completed_at,
            "result_available": True,
            "error": None,
        },
        "result_pages": [{
            "schema_version": "vessel-detection-result/v1",
            "run_id": "run-s2-smoke",
            "sensor": "sentinel-2",
            "source": source,
            "detections": [{
                "id": "candidate-001",
                "classification": "vessel_candidate",
                "geometry": {"type": "Point", "coordinates": [4.49, 51.91]},
                "confidence": 0.82,
                "score_type": "uncalibrated_model_score",
                "calibrated": False,
            }],
            "total": 1,
            "next_cursor": None,
            "limitations": [],
            "provenance": {
                "service_version": "1.0.0",
                "tool_version": "1.0.0",
                "preprocessing_profile": "s2-l2a-nine-band-v1",
                "model": "s2-vessel-detector",
                "model_revision": "2026-09",
                "checkpoint_sha256": "c" * 64,
                "worker_image": f"registry.example/s2-worker@sha256:{'d' * 64}",
            },
            "completed_at": completed_at,
        }],
    }
    validated = invoke(
        skill,
        "validate_ship_artifact.py",
        ["validate-service-bundle"],
        bundle,
        uv,
    )
    assert validated["data"]["analysis"]["total"] == 1
    built = invoke(
        skill,
        "build_ship_observation.py",
        ["build"],
        {
            "bundle": bundle,
            "campaign_id": "smoke-campaign",
            "work_key": "S2A-SMOKE",
            "region_id": "harbor-a",
            "limitations": [],
            "idempotency_key": "smoke-observation-v1",
        },
        uv,
    )
    draft = built["data"]["draft"]
    assert invoke(skill, "validate_ship_artifact.py", ["validate"], draft, uv)["ok"] is True
    report = invoke(
        skill,
        "build_ship_report.py",
        ["build"],
        {
            "observations": [{"artifact_id": "ship-observation-smoke", "artifact": draft}],
            "query": {"region_id": "harbor-a"},
            "limitations": [],
            "idempotency_key": "smoke-report-v1",
        },
        uv,
    )
    assert report["data"]["candidate_summary"]["sum_retained_candidates"] == 1
    finding = invoke(skill, "build_ship_observation.py", ["build-finding"], {
        "bundle": bundle, "limitations": [], "idempotency_key": "regional-smoke-finding",
        "artifact_id": "gkb_regional_source", "project_id": "smoke",
        "created_at": "2026-10-01T20:00:00Z",
    }, uv)["data"]["draft"]
    row = invoke(skill, "build_regional_ship_report.py", ["summarize"], {
        "artifact_id": "gkb_regional_source", "artifact": finding,
    }, uv)["data"]
    regional = invoke(skill, "build_regional_ship_report.py", ["build"], {
        "rows": [row], "outcomes": [], "criteria": {}, "checkpoint_epoch": 2,
        "artifact_id": "gkb_regional_smoke", "project_id": "smoke",
        "created_at": "2026-10-01T20:00:00Z",
    }, uv)
    assert regional["data"]["source_count"] == 1
    assert regional["data"]["comparison_count"] == 0


SMOKES = (
    lambda skills, uv: smoke_sentinel_2_visual_report(
        skills / "geonemo-sentinel-2-vessel-detection", uv
    ),
    lambda skills, uv: smoke_sentinel_2_visual_report(
        skills / "geonemo-sentinel-1-vessel-detection", uv, sensor="sentinel-1"
    ),
    lambda skills, uv: smoke_ship_knowledge(skills / "geonemo-ship-knowledge", uv),
)


if __name__ == "__main__":
    toolkit.main(EXPECTED_SCRIPTS, SMOKES)
