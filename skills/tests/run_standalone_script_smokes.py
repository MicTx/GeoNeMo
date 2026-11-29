# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise every retained toolkit skill script from copied standalone packages.

Optional parts run their own skills' smokes through ``main(expected, smokes)``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import from_origin

EXPECTED_SCRIPTS = {
    "geonemo-api-credentials": set(),
    "geonemo-mcp-credentials": set(),
    "geonemo-change-analysis": {"analyze_change.py"},
    "geonemo-gkb-publish": {"assess_measurements.py"},
    "geonemo-gkb-research": set(),
    "geonemo-imagery-discovery": {
        "analyze_bbox_overlap.py",
        "select_region_footprints.py",
        "verify_raster_overlap.py",
    },
    "geonemo-report-generation": {"render_report.py"},
}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def media_source(record_id: str, filename: str) -> dict[str, str]:
    media_type = "image/jp2" if Path(filename).suffix.casefold() in {".jp2", ".j2k"} else "image/tiff"
    return {
        "collection": "synthetic",
        "record_id": record_id,
        "file": filename,
        "asset_id": f"{record_id}-asset",
        "media_contract_version": "2.0",
        "media_type": media_type,
        "media_role": "manifest",
        "georeferencing_method": "affine_crs",
    }


def script_command(skill: Path, script_name: str, arguments: list[str], uv: str) -> list[str]:
    script = skill / "scripts" / script_name
    source = script.read_text(encoding="utf-8")
    if "# /// script" in source:
        return [uv, "run", "--locked", "--script", str(script), *arguments]
    return [sys.executable, str(script), *arguments]


def invoke(
    skill: Path,
    script_name: str,
    arguments: list[str],
    payload: dict[str, Any],
    uv: str,
) -> dict[str, Any]:
    command = script_command(skill, script_name, arguments, uv)
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        command,
        cwd=skill,
        env=environment,
        input=canonical(payload) + "\n",
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    label = f"{skill.name}/{script_name} {' '.join(arguments)}"
    if completed.returncode != 0:
        raise AssertionError(
            f"{label} exited {completed.returncode}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"{label} did not emit exactly one JSON value: {completed.stdout!r}") from exc
    required = {"ok", "status", "data", "warnings", "truncated", "provenance"}
    if not isinstance(result, dict) or not required <= set(result) or result["ok"] is not True:
        raise AssertionError(f"{label} emitted an invalid success envelope: {result!r}")
    if not isinstance(result["warnings"], list) or not isinstance(result["truncated"], bool):
        raise TypeError(f"{label} emitted invalid warning/truncation fields")
    return result


def invoke_failure(
    skill: Path,
    script_name: str,
    arguments: list[str],
    payload: dict[str, Any],
    uv: str,
) -> dict[str, Any]:
    command = script_command(skill, script_name, arguments, uv)
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        command,
        cwd=skill,
        env=environment,
        input=canonical(payload) + "\n",
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    label = f"{skill.name}/{script_name} {' '.join(arguments)}"
    if completed.returncode != 2:
        raise AssertionError(
            f"{label} should exit 2 for invalid input, got {completed.returncode}"
            f"\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"{label} failure did not emit one JSON value") from exc
    if result.get("ok") is not False or result.get("status") != "error" or not result.get("error"):
        raise AssertionError(f"{label} emitted an invalid error envelope: {result!r}")
    return result


def write_rasters(staging: Path) -> tuple[str, str]:
    height = width = 64
    rows, columns = np.indices((height, width))
    base = ((rows * 3 + columns * 2) % 200 + 20).astype(np.uint8)
    before = np.stack((base, np.roll(base, 3, axis=0), np.roll(base, 5, axis=1)))
    after = before.copy()
    after[:, 20:44, 24:48] = np.clip(after[:, 20:44, 24:48].astype(np.int16) + 45, 1, 255)
    profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 3,
        "width": width,
        "height": height,
        "crs": "EPSG:4326",
        "transform": from_origin(4.0, 52.0, 0.001, 0.001),
        "nodata": 0,
    }
    for name, values in (("before.tif", before), ("after.tif", after)):
        with rasterio.open(staging / name, "w", **profile) as dataset:
            dataset.write(values)
    return "before.tif", "after.tif"


def smoke_imagery(skill: Path, uv: str) -> None:
    target = {"type": "Polygon", "coordinates": [[[0, 0], [4, 0], [0, 4], [0, 0]]]}
    selected = invoke(
        skill, "select_region_footprints.py", ["select"],
        {"region": target, "records": [
            {"collection": "synthetic", "record_id": "inside", "geometry": target},
            {"collection": "synthetic", "record_id": "bbox-only-overlap", "geometry": {
                "type": "Polygon", "coordinates": [[[3, 3], [4, 3], [4, 4], [3, 4], [3, 3]]],
            }},
        ]}, uv,
    )
    assert selected["data"]["selected"] == [{"collection": "synthetic", "record_id": "inside"}]
    assert selected["data"]["excluded_count"] == 1
    invoke_failure(skill, "select_region_footprints.py", ["bounds"],
                   {"region": {"type": "Point", "coordinates": [0, 0]}}, uv)
    described = invoke(
        skill,
        "analyze_bbox_overlap.py",
        ["extent"],
        {
            "collection": "strait-most-recent-500gb",
            "record_count": 592,
            "bounds": [44.503231, 20.666439116955395, 64.930779, 31.770567],
        },
        uv,
    )
    assert described["data"]["named_bounds"] == {
        "west": 44.503231,
        "south": 20.666439116955395,
        "east": 64.930779,
        "north": 31.770567,
    }
    assert described["data"]["coverage_semantics"] == "envelope_only_not_continuous_coverage"

    records = [
        {
            "collection": "synthetic-eo",
            "record_id": "eo-001",
            "bbox": [4.0, 51.9, 4.2, 52.1],
            "modality": "eo",
            "product": "S2MSI2A",
            "sensor": "sentinel-2",
        },
        {
            "collection": "synthetic-sar",
            "record_id": "sar-001",
            "bbox": [4.02, 51.92, 4.18, 52.08],
            "modality": "sar",
            "product": "IW_GRDH_1S",
            "sensor": "umbra",
        },
    ]
    hotspot = invoke(
        skill,
        "analyze_bbox_overlap.py",
        ["hotspots"],
        {"records": records, "minimum_count": 2, "limit": 5},
        uv,
    )
    assert hotspot["data"]["maximum_depth"] == 2
    assert hotspot["data"]["hotspots"][0]["location"]["display_location"] == (
        "51.92° N to 52.08° N; 4.02° E to 4.18° E"
    )
    aligned = invoke(
        skill,
        "analyze_bbox_overlap.py",
        ["aligned-sets"],
        {
            "records": records,
            "set_size": 2,
            "required_modalities": ["eo", "sar"],
            "minimum_coverage": 0.5,
            "minimum_iou": 0.5,
        },
        uv,
    )
    assert len(aligned["data"]["sets"]) == 1
    assert aligned["data"]["sets"][0]["common_location"]["named_bounds"] == {
        "west_longitude": 4.02,
        "south_latitude": 51.92,
        "east_longitude": 4.18,
        "north_latitude": 52.08,
    }

    staging = skill / ".script-smoke-staging"
    staging.mkdir()
    before_name, after_name = write_rasters(staging)
    verified = invoke(
        skill,
        "verify_raster_overlap.py",
        ["verify", "--staging-dir", str(staging)],
        {
            "rasters": [
                media_source("before", before_name),
                media_source("after", after_name),
            ],
            "max_pixels": 10_000,
        },
        uv,
    )
    assert verified["data"]["valid_overlap_pixels"] > 0
    assert verified["data"]["geometry_basis"] == "reprojected_dataset_valid_masks"

    renamed_vrt = staging / "remote-source.tif"
    renamed_vrt.write_text(
        """<VRTDataset rasterXSize="1" rasterYSize="1">
<SRS>EPSG:4326</SRS><GeoTransform>4,0.001,0,52,0,-0.001</GeoTransform>
<VRTRasterBand dataType="Byte" band="1"><SimpleSource>
<SourceFilename relativeToVRT="0">https://example.invalid/remote.tif</SourceFilename>
<SourceBand>1</SourceBand></SimpleSource></VRTRasterBand></VRTDataset>\n""",
        encoding="utf-8",
    )
    rejected_vrt = invoke_failure(
        skill,
        "verify_raster_overlap.py",
        ["verify", "--staging-dir", str(staging)],
        {
            "rasters": [
                media_source("before", before_name),
                media_source("remote", renamed_vrt.name),
            ]
        },
        uv,
    )
    assert "raster" in rejected_vrt["error"]["message"].lower()

    sidecar = staging / f"{before_name}.aux.xml"
    sidecar.write_text("<PAMDataset/>\n", encoding="utf-8")
    rejected_sidecar = invoke_failure(
        skill,
        "verify_raster_overlap.py",
        ["verify", "--staging-dir", str(staging)],
        {
            "rasters": [
                media_source("before", before_name),
                media_source("after", after_name),
            ]
        },
        uv,
    )
    assert "sidecar" in rejected_sidecar["error"]["message"].lower()


def smoke_change(skill: Path, uv: str) -> None:
    staging = skill / ".script-smoke-staging"
    output = staging / "output"
    output.mkdir(parents=True)
    before_name, after_name = write_rasters(staging)
    result = invoke(
        skill,
        "analyze_change.py",
        ["analyze", "--staging-dir", str(staging), "--output-dir", "output"],
        {
            "before": media_source("before", before_name),
            "after": media_source("after", after_name),
            "threshold": 0.1,
            "minimum_region_pixels": 4,
            "region_limit": 10,
            "max_pixels": 10_000,
        },
        uv,
    )
    assert result["data"]["schema_version"] == "geo_change.v3"
    assert (output / "difference.png").is_file()
    assert (output / "change-mask.png").is_file()


def smoke_gkb_publish(skill: Path, uv: str) -> None:
    result = invoke(
        skill,
        "assess_measurements.py",
        ["assess"],
        {
            "subject": "harbor-alpha",
            "current": {"water_level": {"value": 4.0, "unit": "m", "method": "gauge"}},
            "history": [
                {
                    "artifact_id": f"gkb_history_{index}",
                    "subject": "harbor-alpha",
                    "measures": {"water_level": {"value": value, "unit": "m", "method": "gauge"}},
                }
                for index, value in enumerate((1.0, 1.2, 0.8), start=1)
            ],
            "history_complete": True,
            "minimum_samples": 3,
            "deviation_sigma": 2.0,
        },
        uv,
    )
    assert result["data"]["assessments"]["water_level"]["status"] == "deviates"


def smoke_report(skill: Path, uv: str) -> None:
    staging = skill / ".script-smoke-staging"
    output = staging / "output"
    output.mkdir(parents=True)
    (staging / "evidence.txt").write_text("synthetic evidence\n", encoding="utf-8")
    result = invoke(
        skill,
        "render_report.py",
        ["render", "--staging-dir", str(staging), "--output-dir", "output"],
        {
            "title": "Synthetic GeoNeMo report",
            "manifest": {
                "schema_version": "synthetic.v1",
                "status": "complete",
                "provenance": {"source": "procedural-fixture"},
                "limitations": ["Synthetic fixture only."],
            },
            "evidence": [
                {"file": "evidence.txt", "label": "Fixture", "media_type": "text/plain"}
            ],
        },
        uv,
    )
    assert result["data"]["outputs"]["markdown"]["file"] == "output/report.md"
    assert (output / "report.md").is_file()
    assert (output / "report.html").is_file()


def verify_inventory(skills: Path, inventory: dict[str, set[str]] = EXPECTED_SCRIPTS) -> None:
    discovered = {
        path.name: path
        for path in skills.iterdir()
        if path.is_dir() and (path / "SKILL.md").is_file()
    }
    if set(discovered) != set(inventory):
        raise AssertionError(
            f"skill inventory mismatch: expected={sorted(inventory)}, actual={sorted(discovered)}"
        )
    for name, expected in inventory.items():
        scripts = discovered[name] / "scripts"
        actual = {path.name for path in scripts.glob("*.py")} if scripts.is_dir() else set()
        if actual != expected:
            raise AssertionError(
                f"{name} script inventory mismatch: expected={sorted(expected)}, actual={sorted(actual)}"
            )


# Each smoke takes the directory of standalone skill copies and the uv executable.
SMOKES = (
    lambda skills, uv: smoke_imagery(skills / "geonemo-imagery-discovery", uv),
    lambda skills, uv: smoke_change(skills / "geonemo-change-analysis", uv),
    lambda skills, uv: smoke_gkb_publish(skills / "geonemo-gkb-publish", uv),
    lambda skills, uv: smoke_report(skills / "geonemo-report-generation", uv),
)


def main(inventory: dict[str, set[str]] = EXPECTED_SCRIPTS, smokes=SMOKES) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-dir", type=Path, default=Path("skills"))
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args()
    source = args.skills_dir.resolve(strict=True)
    verify_inventory(source, inventory)
    if shutil.which(args.uv) is None:
        raise SystemExit(f"uv executable is unavailable: {args.uv}")

    with tempfile.TemporaryDirectory(prefix="geonemo-skill-smokes-") as raw_temp:
        os.environ.setdefault("UV_CACHE_DIR", str(Path(raw_temp) / "uv-cache"))
        standalone = Path(raw_temp) / "skills"
        standalone.mkdir()
        for name in inventory:
            shutil.copytree(source / name, standalone / name)
        verify_inventory(standalone, inventory)
        for smoke in smokes:
            smoke(standalone, args.uv)

    print("standalone script smokes passed for all retained scripts")


if __name__ == "__main__":
    main()
