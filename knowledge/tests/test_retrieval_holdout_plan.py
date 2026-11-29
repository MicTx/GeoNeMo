# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline engineering splits preserve provenance groups without inventing labels."""

import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "retrieval_holdout_plan",
    Path(__file__).resolve().parents[2] / "knowledge/scripts/plan-retrieval-holdout.py",
)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)


def fixture():
    return {
        "source_manifest_sha256": "a" * 64,
        "exposure_log_sha256": "b" * 64,
        "seed": "l2a-new-query-split-v1",
        "queries": [
            {
                "id": str(index),
                "source_fragments": [f"fragment-{index}"],
                "geographic_groups": [f"block-{index}"],
                "previously_exposed": False,
            }
            for index in range(40)
        ],
    }


def partition_of(result, identifier):
    return next(name for name, values in result["partitions"].items() if identifier in values)


def test_frozen_split_is_repeatable_and_order_independent():
    document = fixture()
    original = planner.plan(document)
    assert original == planner.plan(document)
    shuffled = deepcopy(document)
    shuffled["queries"].reverse()
    reversed_plan = planner.plan(shuffled)
    assert original["partitions"] == reversed_plan["partitions"]
    assert original["ready_for_new_evaluation"]
    assert original["model_training_exclusion"] == "unknown"
    assert original["scientific_relevance_labels"] == "not_created"
    assert len({value for values in original["partitions"].values() for value in values}) == 40


def test_shared_fragments_geography_and_mixtures_stay_in_one_partition():
    document = fixture()
    # A mixture connects two source fragments. A time-separated query in the
    # same geographic block extends that connected component across fragments.
    document["queries"][2]["source_fragments"] = ["fragment-0", "fragment-1"]
    document["queries"][3]["geographic_groups"] = ["block-1"]
    document["queries"][0]["previously_exposed"] = True
    result = planner.plan(document)
    assert {partition_of(result, str(index)) for index in range(4)} == {"dev"}
    assert result["previously_exposed_groups_forced_to_dev"] == 1


def test_previously_tuned_queries_cannot_be_relabelled_as_held_out():
    document = fixture()
    for row in document["queries"]:
        row["previously_exposed"] = True
    result = planner.plan(document)
    assert not result["ready_for_new_evaluation"]
    assert not result["partitions"]["eval"] and not result["partitions"]["train"]


@pytest.mark.parametrize("field", ["geographic_groups", "source_fragments", "previously_exposed"])
def test_missing_provenance_or_exposure_is_rejected(field):
    document = fixture()
    del document["queries"][0][field]
    with pytest.raises(ValueError):
        planner.plan(document)


def test_unrelated_new_group_does_not_reassign_existing_queries():
    document = fixture()
    original = planner.plan(document)
    document["queries"].append(
        {
            "id": "new",
            "source_fragments": ["new-fragment"],
            "geographic_groups": ["new-block"],
            "previously_exposed": False,
        }
    )
    changed = planner.plan(document)
    for identifier in map(str, range(40)):
        assert partition_of(original, identifier) == partition_of(changed, identifier)
