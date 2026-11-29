# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring links a run to its trace when the run's receipt has no link yet."""

from datetime import UTC, datetime
from types import SimpleNamespace

from geonemo.client.agent_records import Run, RunStatus
from geonemo.client.agent_runs import AgentTraceContext, request_uuid
from geonemo.reference.application.monitoring.api.agent_traces import _summaries


class _Reader:
    """The agent service reader's one read that trace summaries use; it has no writes."""

    def run_trace_relations(self, run_id):
        return []


def test_missing_receipt_link_recovers_after_delayed_export_without_mutating_history(monkeypatch):
    run_id = "3bde1876-8d53-4fee-beea-3091d2d313c9"
    identity = AgentTraceContext(
        environment="development",
        phoenix_project="dev-agents",
        project_id="project-1",
        agent_id="agent-1",
        release_id="release-1",
        deployment_id="deployment-1",
        conversation_id="conversation-1",
        run_id=run_id,
    )
    run = Run(
        id=run_id,
        conversation_id="conversation-1",
        deployment_id="deployment-1",
        status=RunStatus.RUNNING,
        input_message_id="message-1",
        input_sequence=1,
        trace_context=identity,
        trace_id=request_uuid(run_id).hex,
        created_at=datetime.now(UTC),
    )
    settings = SimpleNamespace(
        environment_identity="development",
        phoenix_endpoint=None,
        public_phoenix_endpoint="https://phoenix.example",
    )
    calls = []
    monkeypatch.setattr(
        "geonemo.reference.application.monitoring.api.agent_traces.phoenix_trace_url",
        lambda **values: (
            calls.append(values)
            or f"https://phoenix.example/projects/public-id/traces/{values['trace_id']}"
        ),
    )
    result = _summaries(SimpleNamespace(settings=settings), _Reader(), [run] * 2)
    assert all(row.trace_available for row in result) and len(calls) == 1
    assert calls[0]["project"] == "dev-agents"
    assert run.trace_url is None
