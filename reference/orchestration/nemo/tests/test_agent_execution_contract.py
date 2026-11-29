# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Current durable execution tools use the pinned client wire contract."""

import asyncio
import json

import httpx
import pytest
from geonemo_services_client import GeoNemoServicesClient

from geonemo_agents.bridge import BridgeScope, GeoNemoBridge
from geonemo_agents.services import ServicesAdapter
from geonemo_agents.skills import SkillCatalog

TOKEN = "t" * 64


def test_task_context_commit_and_subsequent_calls_retain_assignment(skills_root, monkeypatch):
    monkeypatch.setenv("GEONEMO_SERVICES_TOKEN", "fixture-workload")
    calls = []
    task = {
        "id": "task",
        "instance_id": "instance",
        "activation_id": "activation",
        "key": "fixture",
        "input": "Inspect the assigned source",
        "created_at": "2026-10-01T00:00:00Z",
        "updated_at": "2026-10-01T00:00:00Z",
    }

    def handler(request):
        calls.append(request)
        assert request.headers["X-GeoNemo-Project-ID"] == "project"
        assert request.headers["authorization"] == "Bearer fixture-workload"
        if request.url.path.endswith("/context"):
            assert json.loads(request.content) == {"assignment_token": TOKEN, "lease_epoch": 7}
            return httpx.Response(200, json=task)
        assert request.headers["X-Geonemo-Task-Id"] == "task"
        assert request.headers["X-Geonemo-Assignment-Token"] == TOKEN
        assert request.headers["X-Geonemo-Lease-Epoch"] == "7"
        if request.url.path.endswith("/commit"):
            payload = json.loads(request.content)
            assert payload["outcome"] == "complete" and payload["assignment_token"] == TOKEN
            assert payload["lease_epoch"] == 7
            return httpx.Response(200, json={**task, "status": "complete"})
        assert request.url.path == "/v1/agent-instances/instance/execution/tasks"
        return httpx.Response(200, json={"items": [], "total": 0})

    def factory(base_url, **kwargs):
        return GeoNemoServicesClient(
            base_url, client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs
        )

    adapter = ServicesAdapter(
        "https://services.test", timeout_seconds=5, client_factory=factory
    )
    bridge = GeoNemoBridge(
        scope=BridgeScope(
            project_id="project",
            collections=(),
            allowed_tools=("agent_task_get", "agent_task_commit"),
            skills=("geonemo-agent-execution",),
            run_id="run",
            skills_commit="a" * 40,
            agent_name="fixture",
            agent_revision="fixture",
            instance_id="instance",
            execution_contract="geonemo-agent-execution/v1",
        ),
        catalog=SkillCatalog(skills_root, "a" * 40),
        scripts=None,
        services=adapter,
        provider=None,
        max_media_bytes=1024,
    )

    async def exercise():
        assert (await bridge.agent_task_get("task", TOKEN, 7))["id"] == "task"
        with adapter._client("project") as client:
            client.execution.tasks("instance")
        result = await bridge.agent_task_commit("task", TOKEN, 7, {"outcome": "complete"})
        assert result["status"] == "complete"
        for result in (
            {"outcome": "complete", "project_id": "foreign"},
            {"outcome": "complete", "lease_epoch": 99},
        ):
            with pytest.raises((ValueError, TypeError)):
                await bridge.agent_task_commit("task", TOKEN, 7, result)
        with pytest.raises(ValueError):
            await bridge.agent_task_get("task", "invalid", 0)

    asyncio.run(exercise())
    assert len(calls) == 3
    assert [r.url.path for r in calls] == [
        "/v1/agent-instances/instance/execution/tasks/task/context",
        "/v1/agent-instances/instance/execution/tasks",
        "/v1/agent-instances/instance/execution/tasks/task/commit",
    ]
