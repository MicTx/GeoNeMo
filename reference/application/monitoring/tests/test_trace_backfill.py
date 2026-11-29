# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Legacy memberships require persisted proof, including independent causal edges."""

from geonemo.reference.application.monitoring.trace_backfill import plan


def facts():
    return {
        "runs": [
            {
                "id": id,
                "conversation_id": "c",
                "deployment_id": "d",
                "trace_context": None,
                "trace_id": None,
                "status": "succeeded",
            }
            for id in ("source", "target")
        ],
        "deployments": [{"id": "d", "agent_id": "a", "release_id": "r", "project_id": "p"}],
        "conversations": [{"id": "c", "agent_id": "a", "deployment_id": "d", "project_id": "p"}],
        "releases": [{"id": "r", "agent_id": "a"}],
        "instances": [],
        "relations": [],
        "work": [
            {
                "id": "work",
                "workflow_id": "workflow",
                "run_id": "source",
                "execution_id": None,
                "relations": None,
            }
        ],
        "wakes": [{"id": "wake", "run_id": "target", "execution_id": None, "event_ids": ["event"]}],
        "events": [{"id": "event", "origin": {"run_id": "source"}}],
    }


def test_backfill_does_not_invent_missing_instances_or_execution_cycles():
    result = plan(facts(), environment="development", phoenix_project="retained-project")
    assert len(result["contexts"]) == 2
    assert result["contexts"][0]["after"]["agent_instance_id"] is None
    assert result["associations"] == [
        {
            "run_id": "target",
            "relation": {
                "wake_id": "wake",
                "source_event_id": "event",
                "predecessor_run_id": "source",
            },
        }
    ]
    assert any(row["reason"] == "work_cycle_unknown" for row in result["report"])


def test_conflicting_durable_scope_is_reported_and_active_runs_are_skipped():
    data = facts()
    data["conversations"][0]["project_id"] = "other"
    assert plan(data, environment="dev", phoenix_project="retained")["contexts"] == []
    data = facts()
    data["runs"][0]["status"] = "running"
    result = plan(data, environment="dev", phoenix_project="retained")
    assert len(result["contexts"]) == 1
    assert any(row["reason"] == "active_run" for row in result["report"])
