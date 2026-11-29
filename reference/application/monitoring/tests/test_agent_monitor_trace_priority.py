# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from types import SimpleNamespace

import httpx

from geonemo.client.agent_records import DeploymentStatus, Run, RunStatus
from geonemo.reference.application.monitoring.agent_monitor import AgentMonitor
from geonemo.reference.application.monitoring.agent_monitoring import MemoryAgentMonitoringStore
from test_agent_monitoring import _AgentStore, _phoenix19_span


def monitor_fixture(tmp_path, monkeypatch, *, busy=None, failed=None):
    source = _AgentStore()
    current = source.deployment.model_copy(update={"id": "current"})
    historical = current.model_copy(update={"id": "historical", "status": DeploymentStatus.STOPPED})
    deployments = [current, historical]
    clock, requested = [100.0], []
    monkeypatch.setattr(
        "geonemo.reference.application.monitoring.agent_monitor.time.monotonic", lambda: clock[0]
    )
    now = datetime.now(UTC)
    runs = {
        dep.id: Run(
            id="run-" + dep.id,
            conversation_id="conversation-" + dep.id,
            deployment_id=dep.id,
            status=RunStatus.SUCCEEDED,
            input_message_id="message",
            input_sequence=1,
            trace_id="trace-" + dep.id,
            created_at=now,
            completed_at=now,
        )
        for dep in deployments
    }

    def list_deployments(**kwargs):
        selected = [d for d in deployments if kwargs.get("status") in (None, d.status)]
        offset = kwargs.get("offset", 0)
        return selected[offset : offset + kwargs.get("limit", 100)], len(selected)

    def phoenix(request):
        name = request.url.params["trace_id"].removeprefix("trace-")
        requested.append(name)
        assert request.extensions["timeout"]["read"] <= 2.0
        if name == failed:
            return httpx.Response(503)
        if name == busy:
            clock[0] += 11.0
        return httpx.Response(
            200,
            json={"data": [_phoenix19_span(now, span_id=name, trace_id="trace-" + name)]},
        )

    store = SimpleNamespace(
        list_all_deployments=list_deployments,
        list_runs=lambda **kwargs: ([runs[kwargs["deployment_id"]]], 1),
    )
    monitoring = MemoryAgentMonitoringStore()
    client = httpx.Client(transport=httpx.MockTransport(phoenix))
    subject = AgentMonitor(
        store,
        monitoring,
        snapshot_path=tmp_path / "missing.json",
        dcgm_endpoint="http://dcgm.test",
        phoenix_endpoint="http://phoenix.test",
        client=client,
    )
    subject._deployment_offset = 1
    return subject, monitoring, requested, deployments, clock


def test_new_live_model_span_arrives_while_history_exhausts_io_budget(tmp_path, monkeypatch):
    subject, monitoring, requested, _, _ = monitor_fixture(tmp_path, monkeypatch, busy="historical")
    try:
        subject.process_once()
        assert monitoring.activities(run_id="run-current")[0].kind.value == "model"
        assert requested[0] == "current"
    finally:
        subject.client.close()


def test_busy_live_traces_cannot_starve_historical_backfill(tmp_path, monkeypatch):
    subject, monitoring, requested, _, _ = monitor_fixture(tmp_path, monkeypatch, busy="current")
    try:
        subject.process_once()
        assert monitoring.activities(run_id="run-current")
        subject.process_once()
        assert monitoring.activities(run_id="run-historical")
        assert requested[:2] == ["current", "historical"]
    finally:
        subject.client.close()


def test_live_and_history_overlap_queries_each_trace_once_per_tick(tmp_path, monkeypatch):
    subject, _, requested, _, _ = monitor_fixture(tmp_path, monkeypatch)
    subject._deployment_offset = 0
    try:
        assert subject.process_once()["activities"] == 2
        assert sorted(requested) == ["current", "historical"]
    finally:
        subject.client.close()


def test_live_http_failure_keeps_circuit_breaker_and_next_history_turn(tmp_path, monkeypatch):
    subject, monitoring, requested, _, _ = monitor_fixture(tmp_path, monkeypatch, failed="current")
    try:
        subject.process_once()
        assert requested == ["current"]
        subject.process_once()
        assert monitoring.activities(run_id="run-historical")
        assert not monitoring.activities(run_id="run-current")
    finally:
        subject.client.close()


def test_live_cursor_wraps_when_active_deployments_disappear(tmp_path, monkeypatch):
    subject, monitoring, _, _, _ = monitor_fixture(tmp_path, monkeypatch)
    subject._live_deployment_offset = 99
    try:
        subject.process_once()
        assert subject._live_deployment_offset == 0
        subject.process_once()
        assert monitoring.activities(run_id="run-current")
        assert monitoring.activities(run_id="run-historical")
    finally:
        subject.client.close()


def test_busy_live_deployments_rotate_independently_of_history(tmp_path, monkeypatch):
    subject, _, _, deployments, clock = monitor_fixture(tmp_path, monkeypatch)
    current, historical = deployments
    deployments[:] = [current.model_copy(update={"id": "live-" + str(i)}) for i in range(3)] + [
        historical
    ]
    subject._deployment_offset = 3
    visited = []

    def busy(deployment, since):
        visited.append(deployment.id)
        clock[0] += 11
        return 0

    subject._activities = busy
    try:
        for _ in range(3):
            subject.process_once()
        assert visited == ["live-0", "historical", "live-1"]
        assert subject._live_deployment_offset == 2
    finally:
        subject.client.close()


def test_resources_remain_first_and_both_trace_pages_share_one_deadline(tmp_path, monkeypatch):
    subject, _, _, _, clock = monitor_fixture(tmp_path, monkeypatch)
    events, timeouts = [], []
    subject._resources = lambda *_: events.append("resources") or 0

    def phoenix(request):
        trace = request.url.params["trace_id"]
        events.append(trace)
        timeouts.append(request.extensions["timeout"]["read"])
        clock[0] += 9.5 if trace == "trace-current" else 0.5
        return httpx.Response(200, json={"data": []})

    subject.client.close()
    subject.client = httpx.Client(transport=httpx.MockTransport(phoenix))
    try:
        subject.process_once()
        assert events == ["resources", "trace-current", "trace-historical"]
        assert timeouts == [2.0, 0.5]
    finally:
        subject.client.close()


def test_shrinking_history_page_does_not_delay_live_trace_polling(tmp_path, monkeypatch):
    subject, monitoring, _, _, _ = monitor_fixture(tmp_path, monkeypatch)
    subject._deployment_offset = 99
    try:
        subject.process_once()
        assert monitoring.activities(run_id="run-current")
    finally:
        subject.client.close()


def test_historical_traces_still_ingest_without_any_live_deployments(tmp_path, monkeypatch):
    subject, monitoring, requested, deployments, _ = monitor_fixture(tmp_path, monkeypatch)
    deployments[0] = deployments[0].model_copy(update={"status": DeploymentStatus.STOPPED})
    try:
        subject.process_once()
        assert monitoring.activities(run_id="run-historical")
        assert requested == ["historical"]
    finally:
        subject.client.close()
