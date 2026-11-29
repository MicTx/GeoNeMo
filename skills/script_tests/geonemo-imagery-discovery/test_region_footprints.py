# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).parents[2] / "skills/geonemo-imagery-discovery/scripts"
          / "select_region_footprints.py")


def polygon(points):
    return {"type": "Polygon", "coordinates": [points]}


REGION = polygon([[0, 0], [4, 0], [0, 4], [0, 0]])


def run(payload, command="select"):
    result = subprocess.run([sys.executable, str(SCRIPT), command],
                            input=json.dumps(payload), text=True, capture_output=True,
                            check=False, timeout=10)
    return result.returncode, json.loads(result.stdout)


def record(identifier, footprint):
    return {"collection": "scenes", "record_id": identifier, "geometry": footprint}


def test_exact_polygon_selection_preserves_identity_and_rejects_bbox_false_positive():
    inside = polygon([[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]])
    outside = polygon([[3, 3], [4, 3], [4, 4], [3, 4], [3, 3]])
    code, output = run({"region": REGION, "records": [record("NA", inside),
                                                       record("outside", outside)]})
    assert code == 0
    data = output["data"]
    assert data["selected"] == [{"collection": "scenes", "record_id": "NA"}]
    assert data["excluded_count"] == 1
    assert data["unverified_count"] == 0
    assert data["predicate"] == "positive_area_intersection"


def test_boundary_contact_does_not_supply_positive_area():
    code, output = run({"region": REGION, "records": [record("touch", polygon(
        [[4, 0], [5, 0], [5, 1], [4, 1], [4, 0]]))]})
    assert code == 0
    assert output["data"]["selected"] == []
    assert output["data"]["excluded_count"] == 1


def test_holes_and_multipolygon_components_are_preserved():
    region = {"type": "MultiPolygon", "coordinates": [
        [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]],
         [[1, 1], [4, 1], [4, 4], [1, 4], [1, 1]]],
        [[[8, 8], [9, 8], [9, 9], [8, 9], [8, 8]]]]}
    code, output = run({"region": region, "records": [
        record("hole", polygon([[2, 2], [3, 2], [3, 3], [2, 3], [2, 2]])),
        record("component", polygon([[8, 8], [9, 8], [9, 9], [8, 9], [8, 8]]))]})
    assert code == 0
    assert [r["record_id"] for r in output["data"]["selected"]] == ["component"]
    assert output["data"]["excluded_count"] == 1


@pytest.mark.parametrize("footprint", [None, polygon([[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]])])
def test_missing_or_invalid_footprint_is_unknown_not_outside(footprint):
    code, output = run({"region": REGION, "records": [record("unknown", footprint)]})
    assert code == 0
    assert output["data"]["unverified_count"] == 1
    assert output["data"]["excluded_count"] == 0


@pytest.mark.parametrize("region", [
    polygon([[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]),
    polygon([[179, 0], [-179, 0], [-179, 1], [179, 0]]),
    polygon([[0, 0], [1, 0], [1, 1]]),
    polygon([[0, 0], [float("nan"), 0], [0, 1], [0, 0]]),
    polygon([[0, 0], [181, 0], [0, 1], [0, 0]]),
    {"type": "Point", "coordinates": [1, 1]},
])
def test_invalid_regions_fail_closed(region):
    code, output = run({"region": region, "records": []})
    assert code == 2
    assert output["status"] == "error"


def test_bounds_are_longitude_first_and_empty_page_is_valid():
    code, output = run({"region": REGION}, "bounds")
    assert code == 0
    assert output["data"]["bbox"] == [0, 0, 4, 4]
    assert output["data"]["bbox_order"] == ["west", "south", "east", "north"]
    code, output = run({"region": REGION, "records": []})
    assert code == 0
    assert output["data"]["candidate_count"] == 0


def test_duplicate_sources_unknown_fields_and_record_bound_are_rejected():
    base = {"region": REGION, "records": [record("a", REGION)]}
    for payload in [
        {**base, "records": base["records"] * 2},
        {**base, "service_url": "https://example.invalid"},
        {**base, "records": [record(str(i), REGION) for i in range(51)]},
    ]:
        code, output = run(payload)
        assert code == 2
        assert output["status"] == "error"


def test_input_records_are_not_replaced_or_normalized():
    opaque = "sentinel:collection:scene:checksum"
    payload = {"region": REGION, "records": [record(opaque, copy.deepcopy(REGION))]}
    code, output = run(payload)
    assert code == 0
    assert output["data"]["selected"][0]["record_id"] == opaque
