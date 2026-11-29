# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the agent service part registers with core (moved from core/tests/test_parts.py)."""

from __future__ import annotations

from geonemo.core import parts


def _normalized(statement):
    return " ".join(statement.split())


class _RecordingConnection:
    def __init__(self):
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, statement, *args):
        self.statements.append(_normalized(statement))

    def close(self):
        pass


def test_the_agent_part_checks_workload_and_control_requests(monkeypatch):
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.reference.orchestration.agent_service.part")
    registry = parts.load_parts()
    assert len(registry.workload_checks) == 1 and len(registry.control_checks) == 1


def test_a_part_listed_twice_registers_once(monkeypatch):
    monkeypatch.setenv(
        parts.PARTS_ENV,
        "geonemo.reference.orchestration.agent_service.part,geonemo.reference.orchestration.agent_service.part",
    )
    registry = parts.load_parts()
    assert registry.names == ["geonemo.reference.orchestration.agent_service.part"]
    assert len(registry.routers) == len({order for order, _ in registry.routers})


def test_core_access_records_match_the_agent_schema():
    from geonemo.core import core_schema
    from geonemo.reference.orchestration.agent_service import schema

    connection = _RecordingConnection()
    schema._apply_legacy_schema(connection)
    for statement in core_schema.ACCESS_STATEMENTS:
        assert _normalized(statement) in connection.statements


def test_the_agent_part_adds_user_connections_after_retrieval(monkeypatch):
    from geonemo.reference.orchestration.agent_service import part as agent_part

    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.reference.orchestration.agent_service.part")
    registry = parts.load_parts()
    assert agent_part.attach_inference_connections in registry.runtime_hooks["tools"]


def test_the_agent_part_names_the_scopes_of_its_routes():
    from types import SimpleNamespace

    from geonemo.core.api.authorization import _change_scope

    with_agents = SimpleNamespace(
        parts=parts.load_parts(("geonemo.reference.orchestration.agent_service.part",))
    )
    toolkit = SimpleNamespace(parts=parts.load_parts(()))
    assert _change_scope(with_agents, "/v1/inference-connections") == "connections:manage"
    assert _change_scope(with_agents, "/v1/deployments/d/stop") == "agents:control"
    assert _change_scope(toolkit, "/v1/deployments/d/stop") == "tools:execute"
    assert _change_scope(toolkit, "/v1/gkb/artifacts") == "gkb:publish"
    assert _change_scope(toolkit, "/v1/status/gpus/g/reset") == "gpu:manage"


def test_the_agent_part_names_the_agent_behind_a_deployment():
    # Embedding GPU admissions made with a workload credential name its agent, through the
    # orchestration port the part attaches (decisions P48, P214).
    from types import SimpleNamespace

    from geonemo.core.workload_bindings import workload_agent
    from geonemo.reference.orchestration.agent_service.models import DeploymentStatus
    from geonemo.reference.orchestration.agent_service.part import attach_orchestration

    deployment = SimpleNamespace(owner_id="alice", status=DeploymentStatus.HEALTHY)
    store = SimpleNamespace(
        get_deployment=lambda deployment_id: deployment,
        instance_for_deployment=lambda deployment_id: (
            SimpleNamespace(
                id="agent-1",
                project_id="coast",
                collections=["north"],
                publication_requested=False,
            )
            if deployment_id == "deployment-1"
            else None
        ),
    )
    runtime = SimpleNamespace(agent_store=store)
    attach_orchestration(runtime)
    assert workload_agent(runtime, "deployment-1") == {"agent_id": "agent-1"}
    assert workload_agent(runtime, "other") == {}
    assert workload_agent(SimpleNamespace(), "deployment-1") == {}
