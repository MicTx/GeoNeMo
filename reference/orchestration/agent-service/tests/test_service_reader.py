# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring reads the agent service through its in-process reader (phase 6, #89)."""

from types import SimpleNamespace

import pytest

from geonemo.core.agent_service_reader import AgentServiceUnavailableError
from geonemo.core.parts import load_parts
from geonemo.reference.orchestration.agent_service.service_reader import (
    RuntimeAgentServiceReader,
)

PART = "geonemo.reference.orchestration.agent_service.part"


class _Store:
    def __init__(self) -> None:
        self.calls = []

    def list_agents(self):
        return ["agent"]

    def list_runs(self, **filters):
        self.calls.append(filters)
        return ["run"], 1

    def deployment_logs(self, deployment_id, *, after_sequence=0):
        return [(deployment_id, after_sequence)]


def test_reads_follow_the_runtimes_store_at_each_call():
    runtime = SimpleNamespace(agent_store=None)
    reader = RuntimeAgentServiceReader(runtime)
    assert reader.available is False
    with pytest.raises(AgentServiceUnavailableError):
        reader.list_agents()
    runtime.agent_store = store = _Store()
    assert reader.available is True
    assert reader.list_agents() == ["agent"]
    assert reader.list_runs(related_to_run_id="run-1", limit=5) == (["run"], 1)
    assert store.calls == [{"related_to_run_id": "run-1", "limit": 5}]
    assert reader.deployment_logs("d-1", after_sequence=3) == [("d-1", 3)]


def test_the_agent_part_attaches_the_reader_even_with_agents_disabled():
    runtime = SimpleNamespace(settings=SimpleNamespace(agents_enabled=False))
    load_parts((PART,)).attach(runtime, "services")
    assert isinstance(runtime.agent_service_reader, RuntimeAgentServiceReader)
    assert runtime.agent_service_reader.available is False
