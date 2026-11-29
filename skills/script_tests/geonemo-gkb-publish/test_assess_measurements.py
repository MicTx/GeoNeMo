# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skills/geonemo-gkb-publish/scripts/assess_measurements.py"
)


def run_assessment(
    payload: dict[str, object], cwd: Path
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "assess"],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=cwd,
        timeout=10,
        check=False,
    )
    return result, json.loads(result.stdout)


def history(values: list[float], *, unit: str = "m", method: str = "lidar") -> list[dict[str, object]]:
    return [
        {
            "artifact_id": f"artifact-{index}",
            "subject": "harbor-a",
            "measures": {"length": {"value": value, "unit": unit, "method": method}},
        }
        for index, value in enumerate(values)
    ]


def test_incomplete_history_never_claims_a_complete_baseline(tmp_path: Path) -> None:
    result, output = run_assessment(
        {
            "current": {"length": {"value": 13, "unit": "m", "method": "lidar"}},
            "history": history([10, 10, 10]),
            "subject": "harbor-a",
            "history_complete": False,
        },
        tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["status"] == "incomplete_baseline"
    assessment = output["data"]["assessments"]["length"]
    assert assessment["status"] == "incomplete_baseline"
    assert assessment["samples"] == 3
    assert "mean" not in assessment
    assert "z_score" not in assessment


def test_omitted_history_completeness_defaults_fail_safe(tmp_path: Path) -> None:
    result, output = run_assessment(
        {
            "current": {"length": {"value": 13, "unit": "m", "method": "lidar"}},
            "history": history([10, 11, 12]),
            "subject": "harbor-a",
        },
        tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output["status"] == "incomplete_baseline"
    assert output["data"]["history_complete"] is False
    assert output["data"]["assessments"]["length"]["status"] == "incomplete_baseline"


def test_zero_variance_baseline_classifies_equal_and_unequal_values(tmp_path: Path) -> None:
    base_payload = {
        "history": history([10, 10, 10]),
        "subject": "harbor-a",
        "history_complete": True,
    }
    equal_result, equal_output = run_assessment(
        {**base_payload, "current": {"length": {"value": 10, "unit": "m", "method": "lidar"}}},
        tmp_path,
    )
    above_result, above_output = run_assessment(
        {**base_payload, "current": {"length": {"value": 11, "unit": "m", "method": "lidar"}}},
        tmp_path,
    )

    assert equal_result.returncode == above_result.returncode == 0
    equal = equal_output["data"]["assessments"]["length"]
    above = above_output["data"]["assessments"]["length"]
    assert equal["status"] == "within_baseline"
    assert equal["sample_standard_deviation"] == 0
    assert equal["z_score"] == 0
    assert equal["direction"] == "equal"
    assert above["status"] == "deviates"
    assert above["sample_standard_deviation"] == 0
    assert above["z_score"] is None
    assert above["direction"] == "above"


def test_unit_and_explicit_method_mismatches_are_excluded(tmp_path: Path) -> None:
    result, output = run_assessment(
        {
            "current": {"length": {"value": 12, "unit": "m", "method": "lidar"}},
            "history": [
                {"artifact_id": "feet", "measures": {"length": {"value": 30, "unit": "ft", "method": "lidar"}}},
                {
                    "artifact_id": "other-method",
                    "measures": {
                        "length": {"value": 9, "unit": "m", "method": "photogrammetry"}
                    },
                },
                {"artifact_id": "method-unspecified", "measures": {"length": {"value": 10, "unit": "m"}}},
                {"artifact_id": "matching", "measures": {"length": {"value": 11, "unit": "m", "method": "lidar"}}},
            ],
            "minimum_samples": 2,
            "history_complete": True,
        },
        tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assessment = output["data"]["assessments"]["length"]
    assert assessment["samples"] == 2
    assert assessment["sample_artifact_ids"] == ["method-unspecified", "matching"]
    assert assessment["mean"] == 10.5


def test_extreme_finite_measurements_use_scaled_statistics(tmp_path: Path) -> None:
    result, output = run_assessment(
        {
            "current": {"length": {"value": 1e308, "unit": "m", "method": "lidar"}},
            "history": history([1e308, 1e308, -1e308], unit="m", method="lidar"),
            "minimum_samples": 3,
            "history_complete": True,
        },
        tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assessment = output["data"]["assessments"]["length"]
    assert math.isfinite(assessment["mean"])
    assert math.isfinite(assessment["sample_standard_deviation"])
    assert math.isfinite(assessment["z_score"])
    assert output["data"]["method"].startswith("scaled_")


def test_unrepresentably_large_z_score_is_classified_without_rejecting_finite_input(
    tmp_path: Path,
) -> None:
    result, output = run_assessment(
        {
            "current": {"length": {"value": 1e308, "unit": "m", "method": "lidar"}},
            "history": history([1e-308, 2e-308, 3e-308], unit="m", method="lidar"),
            "minimum_samples": 3,
            "history_complete": True,
        },
        tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assessment = output["data"]["assessments"]["length"]
    assert assessment["status"] == "deviates"
    assert assessment["z_score"] is None
    assert assessment["direction"] == "above"
