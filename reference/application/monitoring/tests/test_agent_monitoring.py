# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

import httpx

from geonemo.client.agent_records import (
    Agent,
    AgentDeployment,
    DeploymentStatus,
    Run,
    RunStatus,
)
from geonemo.reference.application.monitoring.agent_monitor import (
    AgentMonitor,
    parse_dcgm_metrics,
    resource_sample,
)
from geonemo.reference.application.monitoring.agent_monitoring import (
    AgentResourceSample,
    MemoryAgentMonitoringStore,
    PostgresAgentMonitoringStore,
    normalize_phoenix_span,
    sanitize_activity_summary,
)
from geonemo.reference.application.monitoring.api.agent_monitoring import (
    agent_monitoring_detail,
    fleet_monitoring,
)


def test_postgres_resource_sample_decodes_driver_uuid_without_mutating_row() -> None:
    identity = UUID("e80a8e34-a109-40d6-a2ef-26c239326f9b")
    row = {
        "id": identity,
        "agent_id": "agent-1",
        "deployment_id": "deployment-1",
        "observed_at": datetime.now(UTC),
        "rss_bytes": 1024,
    }
    sample = PostgresAgentMonitoringStore._sample(row)
    assert sample.id == str(identity)
    assert sample.rss_bytes == 1024
    assert row["id"] is identity


def test_resource_sampling_includes_new_deployment_while_trace_cursor_visits_history(tmp_path):
    import json

    store = _AgentStore()
    current = store.deployment.model_copy(update={"platform_deployment_id": "platform-current"})
    historical = current.model_copy(update={"id": "historical", "platform_deployment_id": "old"})
    store.list_all_deployments = lambda **kw: (
        ([current, historical] if kw.get("offset", 0) == 0 else [historical]),
        2,
    )
    store.list_runs = lambda **kw: ([], 0)
    now = datetime.now(UTC)
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "resource_scope": "geonemo-services",
                "observed_at": now.isoformat(),
                "containers": [
                    {
                        "labels": {"nmp.nvidia.com/deployment_id": "platform-current"},
                        "stats": {"memory_stats": {"usage": 1024}},
                    }
                ],
            }
        )
    )
    monitoring = MemoryAgentMonitoringStore()
    subject = AgentMonitor(
        store,
        monitoring,
        snapshot_path=snapshot,
        dcgm_endpoint="http://dcgm.test",
        phoenix_endpoint="http://phoenix.test",
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=""))),
    )
    subject._deployment_offset = 1
    visited = []
    subject._activities = lambda deployment, since: visited.append(deployment.id) or 0
    try:
        assert subject.process_once()["resource_samples"] == 1
        assert (
            monitoring.latest_sample(current.agent_id, deployment_id=current.id).rss_bytes == 1024
        )
        assert visited == [current.id, historical.id]
    finally:
        subject.client.close()


def test_activity_normalization_keeps_observable_facts_and_redacts_secrets() -> None:
    activity = normalize_phoenix_span(
        {
            "name": "catalog_search",
            "context": {"trace_id": "trace-1", "span_id": "span-1"},
            "start_time": "2026-09-22T12:00:00Z",
            "end_time": "2026-09-22T12:00:01Z",
            "status_code": "OK",
            "attributes": {
                "openinference.span.kind": "tool",
                "tool.name": "catalog_search",
                "output.value": "private provider payload",
                "geonemo.activity.summary": "Found 3 records; token=do-not-store",
                "llm.token_count.prompt": 20,
                "llm.token_count.completion": 5,
            },
        },
        agent_id="agent-1",
        deployment_id="deployment-1",
        run_id="run-1",
    )

    assert activity.kind.value == "tool"
    assert activity.duration_ms == 1_000
    assert activity.summary == "Found 3 records; [redacted]"
    assert activity.input_tokens == 20
    assert activity.output_tokens == 5


def test_summary_ignores_raw_structures_and_bounds_text() -> None:
    assert sanitize_activity_summary({"prompt": "hidden"}) is None
    assert sanitize_activity_summary({"summary": "api_key=secret result ready"}) == (
        "[redacted] result ready"
    )
    assert len(sanitize_activity_summary("x" * 3_000) or "") == 2_048


def test_resource_history_buckets_to_600_without_turning_missing_values_into_zero() -> None:
    start = datetime(2026, 9, 22, tzinfo=UTC)
    store = MemoryAgentMonitoringStore(clock=lambda: start + timedelta(days=1))
    for index in range(1_201):
        store.record_sample(
            AgentResourceSample(
                id=f"sample-{index}",
                agent_id="agent-1",
                deployment_id="deployment-1",
                observed_at=start + timedelta(seconds=index * 15),
                cpu_cores=1.0,
                rss_bytes=1_024,
                gpu_utilization_percent=None,
            )
        )

    history = store.resource_history(
        "agent-1",
        start=start,
        end=start + timedelta(days=1),
        max_points=600,
    )

    assert len(history) <= 600
    assert all(sample.gpu_utilization_percent is None for sample in history)
    assert all(sample.cpu_cores == 1.0 for sample in history)


def test_monitoring_prunes_raw_samples_after_seven_days() -> None:
    now = datetime(2026, 9, 22, tzinfo=UTC)
    store = MemoryAgentMonitoringStore(clock=lambda: now)
    store.record_sample(
        AgentResourceSample(
            id="old",
            agent_id="agent-1",
            deployment_id="deployment-1",
            observed_at=now - timedelta(days=8),
        )
    )
    store.record_sample(
        AgentResourceSample(
            id="current",
            agent_id="agent-1",
            deployment_id="deployment-1",
            observed_at=now,
        )
    )

    assert store.latest_sample("agent-1").id == "current"
    assert store.prune() == {"resource_samples": 0, "activities": 0}


class _AgentStore:
    def __init__(self) -> None:
        now = datetime.now(UTC)
        self.agent = Agent(id="agent-1", name="observer", description="Observe", created_at=now)
        self.deployment = AgentDeployment(
            id="deployment-1",
            agent_id="agent-1",
            release_id="release-1",
            channel="stable",
            project_id="default",
            collections=["ships"],
            status=DeploymentStatus.HEALTHY,
            expires_at=now + timedelta(hours=1),
            created_at=now,
            updated_at=now,
        )

    def list_agents(self):
        return [self.agent]

    def get_agent(self, agent_id):
        assert agent_id == self.agent.id
        return self.agent

    def list_deployments(self, agent_id):
        assert agent_id == self.agent.id
        return [self.deployment]

    def deployment_logs(self, deployment_id):
        assert deployment_id == self.deployment.id
        return []


def test_monitoring_api_marks_missing_and_stale_metrics_unavailable() -> None:
    monitoring = MemoryAgentMonitoringStore()
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            agent_monitoring_stale_after_seconds=45,
            public_phoenix_endpoint="http://phoenix.test",
        ),
        agent_service_reader=_AgentStore(),
        agent_monitoring_store=monitoring,
    )

    missing = fleet_monitoring(runtime).model_dump(mode="json")
    assert missing["items"][0]["resources"] == {
        "available": False,
        "reason": "not_sampled",
        "sampled_at": None,
        "age_seconds": None,
        "sample": None,
    }

    monitoring.record_sample(
        AgentResourceSample(
            id="stale",
            agent_id="agent-1",
            deployment_id="deployment-1",
            observed_at=datetime.now(UTC) - timedelta(minutes=2),
            cpu_cores=0,
        )
    )
    stale = fleet_monitoring(runtime).model_dump(mode="json")
    resource = stale["items"][0]["resources"]
    assert resource["available"] is False
    assert resource["reason"] == "stale"
    assert resource["sample"] is None


def test_monitoring_detail_bounds_history_and_exposes_fresh_zero_measurement() -> None:
    monitoring = MemoryAgentMonitoringStore()
    monitoring.record_sample(
        AgentResourceSample(
            id="fresh",
            agent_id="agent-1",
            deployment_id="deployment-1",
            observed_at=datetime.now(UTC),
            cpu_cores=0,
            gpu_utilization_percent=0,
        )
    )
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            agent_monitoring_stale_after_seconds=45,
            public_phoenix_endpoint="http://phoenix.test",
        ),
        agent_service_reader=_AgentStore(),
        agent_monitoring_store=monitoring,
    )

    response = agent_monitoring_detail(
        "agent-1",
        runtime,
        deployment_id=None,
        run_id=None,
        from_time=None,
        to_time=None,
        max_points=600,
    ).model_dump(mode="json")

    resource = response["summary"]["resources"]
    assert resource["available"] is True
    assert resource["sample"]["cpu_cores"] == 0
    assert resource["sample"]["gpu_utilization_percent"] == 0
    assert len(response["resource_history"]) == 1


def test_monitoring_uses_durable_runs_when_optional_trace_worker_has_no_activity() -> None:
    store = _AgentStore()
    now = datetime.now(UTC)
    run = Run(
        id="run-1",
        conversation_id="conversation-1",
        deployment_id=store.deployment.id,
        status=RunStatus.SUCCEEDED,
        input_message_id="message-1",
        input_sequence=1,
        output_message_id="message-2",
        created_at=now - timedelta(minutes=1),
        started_at=now - timedelta(seconds=50),
        completed_at=now,
    )
    messages = [
        # Monitoring reads only a message's id and content.
        SimpleNamespace(id="message-1", content="How many images are in this collection?"),
        SimpleNamespace(id="message-2", content="There are 3 images."),
    ]
    store.list_runs = lambda **_kwargs: ([run], 1)  # type: ignore[attr-defined]
    store.conversation_messages = lambda _conversation_id: messages  # type: ignore[attr-defined]
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            agent_monitoring_stale_after_seconds=45,
            public_phoenix_endpoint="http://phoenix.test",
        ),
        agent_service_reader=store,
        agent_monitoring_store=MemoryAgentMonitoringStore(),
    )

    fleet = fleet_monitoring(runtime).model_dump(mode="json")["items"][0]
    assert fleet["calls"] == 1
    assert fleet["last_run"]["status"] == "succeeded"
    assert fleet["last_output"] == "There are 3 images."

    detail = agent_monitoring_detail(
        "agent-1",
        runtime,
        deployment_id=None,
        run_id=None,
        from_time=now - timedelta(hours=1),
        to_time=now + timedelta(seconds=1),
        max_points=600,
    ).model_dump(mode="json")
    assert detail["activities"] == []
    assert detail["runs"][0]["output"] == "There are 3 images."


def test_resource_pipeline_handles_counter_resets_and_correlates_dcgm_gpu() -> None:
    dcgm = parse_dcgm_metrics(
        "\n".join(
            [
                'DCGM_FI_DEV_GPU_UTIL{gpu="0",UUID="GPU-test"} 37',
                'DCGM_FI_DEV_FB_USED{gpu="0",UUID="GPU-test"} 512',
                'DCGM_FI_DEV_POWER_USAGE{gpu="0",UUID="GPU-test"} 80.5',
                'DCGM_FI_DEV_GPU_TEMP{gpu="0",UUID="GPU-test"} 54',
                'DCGM_FI_DEV_XID_ERRORS{gpu="0",UUID="GPU-test"} 0',
            ]
        )
    )
    sample = resource_sample(
        {
            "gpu_ids": ["0"],
            "stats": {
                "cpu_stats": {
                    "cpu_usage": {"total_usage": 5},
                    "system_cpu_usage": 10,
                    "online_cpus": 4,
                },
                "precpu_stats": {
                    "cpu_usage": {"total_usage": 10},
                    "system_cpu_usage": 20,
                },
                "memory_stats": {"usage": 1_024, "stats": {"cache": 256}},
                "networks": {"eth0": {"rx_bytes": 10, "tx_bytes": 20}},
            },
        },
        agent_id="agent-1",
        deployment_id="deployment-1",
        run_id=None,
        observed_at=datetime.now(UTC),
        dcgm=dcgm,
    )

    assert sample.cpu_cores is None
    assert sample.rss_bytes == 768
    assert sample.network_rx_bytes == 10
    assert sample.gpu_utilization_percent == 37
    assert sample.gpu_memory_bytes == 512 * 1024 * 1024
    assert sample.gpu_power_watts == 80.5
    assert sample.gpu_temperature_celsius == 54
    assert sample.gpu_error_count == 0


def test_monitor_ingests_phoenix_activity_when_resource_snapshot_is_missing(tmp_path) -> None:
    store = _AgentStore()
    now = datetime.now(UTC)
    run = Run(
        id="run-1",
        conversation_id="conversation-1",
        deployment_id=store.deployment.id,
        status=RunStatus.SUCCEEDED,
        input_message_id="message-1",
        input_sequence=1,
        trace_id="trace-1",
        created_at=now - timedelta(minutes=1),
        completed_at=now,
    )
    store.list_all_deployments = lambda **_kwargs: ([store.deployment], 1)  # type: ignore[attr-defined]
    store.list_runs = lambda **_kwargs: ([run], 1)  # type: ignore[attr-defined]
    monitoring = MemoryAgentMonitoringStore()

    def phoenix(request: httpx.Request) -> httpx.Response:
        assert request.url.params["trace_id"] == "trace-1"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "name": "catalog_search",
                        "context": {"trace_id": "trace-1", "span_id": "span-1"},
                        "start_time": now.isoformat(),
                        "end_time": (now + timedelta(milliseconds=25)).isoformat(),
                        "status_code": "OK",
                        "attributes": {
                            "openinference.span.kind": "tool",
                            "tool.name": "catalog_search",
                            "geonemo.activity.summary": "Found 3 records",
                        },
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(phoenix))
    subject = AgentMonitor(
        store,
        monitoring,
        snapshot_path=tmp_path / "missing-platform-snapshot.json",
        dcgm_endpoint="http://dcgm.test",
        phoenix_endpoint="http://phoenix.test",
        client=client,
    )

    assert subject.process_once() == {"resource_samples": 0, "activities": 1}
    assert monitoring.activities(agent_id=store.agent.id)[0].summary == "Found 3 records"


def _phoenix19_span(now, *, span_id="span-model", trace_id="trace-1", kind="LLM"):
    # Phoenix 19.4.0 REST serializes span_kind separately and flattens attributes.
    return {
        "id": "U3Bhbjox",
        "name": "provider-call",
        "context": {"trace_id": trace_id, "span_id": span_id},
        "span_kind": kind,
        "start_time": now.isoformat(),
        "end_time": (now + timedelta(milliseconds=25)).isoformat(),
        "status_code": "UNSET",
        "attributes": {
            "llm.model_name": "fixture-model",
            "llm.provider": "fixture-provider",
            "llm.token_count.prompt": 10,
            "llm.token_count.completion": 3,
            "input.value": "private prompt",
            "output.value": "private reasoning and provider output",
            "tool.parameters": "private arguments",
        },
    }


def test_phoenix19_completed_span_keeps_facts_without_payloads():
    now = datetime.now(UTC)
    span = _phoenix19_span(now)
    activity = normalize_phoenix_span(
        span, agent_id="agent-1", deployment_id="deployment-1", run_id="run-1"
    )
    assert activity.kind.value == "model"
    assert activity.status.value == "succeeded"
    assert (activity.input_tokens, activity.output_tokens) == (10, 3)
    assert activity.summary is None
    assert "private" not in activity.model_dump_json()
    span["attributes"] = {}
    unknown = normalize_phoenix_span(
        span, agent_id="agent-1", deployment_id="deployment-1", run_id="run-1"
    )
    assert unknown.input_tokens is None and unknown.output_tokens is None


def test_phoenix19_developer_usage_backfills_stopped_runs_and_exposes_api_history(
    tmp_path, monkeypatch
):
    from geonemo.reference.application.monitoring.api.agent_monitoring import run_activity

    now = datetime.now(UTC) - timedelta(seconds=1)
    store = _AgentStore()
    store.deployment.status = DeploymentStatus.STOPPED
    run = Run(
        id="run-1",
        conversation_id="conversation-1",
        deployment_id=store.deployment.id,
        status=RunStatus.SUCCEEDED,
        input_message_id="message-1",
        input_sequence=1,
        trace_id="trace-1",
        created_at=now,
        completed_at=now,
    )
    # More than one page of retained runs; the useful trace is on the second page.
    runs = [
        run.model_copy(update={"id": f"untraced-{i}", "trace_id": None}) for i in range(100)
    ] + [run]
    store.list_all_deployments = lambda **_kwargs: ([store.deployment], 1)
    store.list_runs = lambda **kw: (
        runs[kw.get("offset", 0) : kw.get("offset", 0) + kw.get("limit", 100)],
        len(runs),
    )
    store.conversation_messages = lambda _conversation_id: []
    requested = []

    def phoenix(request):
        requested.append(str(request.url))
        if request.url.path == "/v1/projects/default":
            return httpx.Response(200, json={"data": {"id": "UHJvamVjdDox", "name": "default"}})
        assert request.url.path == "/v1/projects/default/spans"
        assert request.url.params["trace_id"] == "trace-1"
        if request.url.params.get("cursor"):
            assert request.url.params["cursor"] == "U3Bhbjoy"
            return httpx.Response(
                200,
                json={
                    "data": [
                        _phoenix19_span(now, span_id="span-tool", kind="TOOL"),
                    ],
                    "next_cursor": None,
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {"context": ["malformed"]},
                    {
                        **_phoenix19_span(now, span_id="naive"),
                        "start_time": now.replace(tzinfo=None).isoformat(),
                        "end_time": now.replace(tzinfo=None).isoformat(),
                    },
                    {"context": {"trace_id": "trace-1"}, "start_time": "invalid"},
                    _phoenix19_span(now, span_id="unrelated", trace_id="other-trace"),
                    _phoenix19_span(now),
                ],
                "next_cursor": "U3Bhbjoy",
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(phoenix))
    monkeypatch.setattr(httpx, "get", client.get)
    monitoring = MemoryAgentMonitoringStore()
    subject = AgentMonitor(
        store,
        monitoring,
        snapshot_path=tmp_path / "missing.json",
        dcgm_endpoint="http://dcgm.test",
        phoenix_endpoint="http://phoenix.test",
        client=client,
    )
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            agent_monitoring_stale_after_seconds=45,
            public_phoenix_endpoint="http://phoenix.test",
            phoenix_endpoint="http://phoenix.test",
            agent_phoenix_project="default",
        ),
        agent_service_reader=store,
        agent_monitoring_store=monitoring,
    )
    # Three practical user cycles: initial ingestion, repeated polling, restart/backfill.
    assert subject.process_once() == {"resource_samples": 0, "activities": 2}
    assert subject.process_once()["activities"] == 0
    restarted = AgentMonitor(
        store,
        monitoring,
        snapshot_path=tmp_path / "missing.json",
        dcgm_endpoint="http://dcgm.test",
        phoenix_endpoint="http://phoenix.test",
        client=client,
    )
    assert restarted.process_once()["activities"] == 0
    assert len(run_activity("run-1", runtime).items) == 2
    detail = agent_monitoring_detail(
        "agent-1",
        runtime,
        run_id="run-1",
        deployment_id=store.deployment.id,
        from_time=now - timedelta(hours=1),
        to_time=now + timedelta(seconds=2),
        max_points=600,
    )
    assert len(detail.activities) == 2
    assert detail.phoenix_trace_url == "http://phoenix.test/projects/UHJvamVjdDox/traces/trace-1"
    assert detail.summary.input_tokens == 20
    assert detail.summary.output_tokens == 6
    assert any("cursor=U3Bhbjoy" in url for url in requested)


def test_phoenix_failure_does_not_hide_durable_history(tmp_path, monkeypatch):
    from geonemo.reference.application.monitoring.api.agent_monitoring import _phoenix_trace_url

    def fail(*args, **kwargs):
        raise httpx.ConnectError("Phoenix unavailable")

    monkeypatch.setattr(httpx, "get", fail)
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            phoenix_endpoint="http://phoenix.test",
            agent_phoenix_project="default",
            public_phoenix_endpoint="http://phoenix.test",
        )
    )
    assert _phoenix_trace_url(runtime, "trace-1") is None


def test_phoenix_unreachable_stops_tick_and_preserves_retry_position(tmp_path):
    now = datetime.now(UTC)
    store = _AgentStore()
    runs = [
        Run(
            id=f"run-{i}",
            conversation_id="conversation-1",
            deployment_id=store.deployment.id,
            status=RunStatus.SUCCEEDED,
            input_message_id="message-1",
            input_sequence=1,
            trace_id=f"trace-{i}",
            created_at=now,
            completed_at=now,
        )
        for i in range(100)
    ]
    store.list_all_deployments = lambda **kw: ([store.deployment], 1)
    store.list_runs = lambda **kw: (runs[kw.get("offset", 0) :], len(runs))
    requests = []

    def unavailable(request):
        requests.append(request)
        raise httpx.ConnectError("Phoenix is offline")

    monitor = AgentMonitor(
        store,
        MemoryAgentMonitoringStore(),
        snapshot_path=tmp_path / "missing.json",
        dcgm_endpoint="http://dcgm.test",
        phoenix_endpoint="http://phoenix.test",
        client=httpx.Client(transport=httpx.MockTransport(unavailable)),
    )
    assert monitor.process_once()["activities"] == 0
    assert len(requests) == 1
    assert monitor._run_offsets[store.deployment.id] == 0
    assert monitor.process_once()["activities"] == 0
    assert len(requests) == 2


def test_selected_deployment_history_uses_its_own_trace(tmp_path, monkeypatch):

    now = datetime.now(UTC)
    store = _AgentStore()
    monitoring = MemoryAgentMonitoringStore()
    for deployment_id, trace_id in [(store.deployment.id, "selected"), ("other", "other")]:
        monitoring.record_activity(
            normalize_phoenix_span(
                _phoenix19_span(now, span_id=trace_id, trace_id=trace_id),
                agent_id=store.agent.id,
                deployment_id=deployment_id,
                run_id=trace_id,
            )
        )
    store.list_runs = lambda **kw: ([], 0)
    monkeypatch.setattr(
        "geonemo.reference.application.monitoring.api.agent_monitoring._phoenix_trace_url",
        lambda runtime, trace_id: f"http://phoenix.test/{trace_id}",
    )
    runtime = SimpleNamespace(
        settings=SimpleNamespace(agent_monitoring_stale_after_seconds=45),
        agent_service_reader=store,
        agent_monitoring_store=monitoring,
    )
    detail = agent_monitoring_detail(
        store.agent.id,
        runtime,
        deployment_id=store.deployment.id,
        run_id=None,
        from_time=now - timedelta(hours=1),
        to_time=now + timedelta(seconds=1),
        max_points=600,
    )
    assert [activity.trace_id for activity in detail.activities] == ["selected"]
    assert detail.phoenix_trace_url == "http://phoenix.test/selected"


def test_phoenix_project_link_escapes_identifiers_and_omits_unknown_projects(monkeypatch):
    from geonemo.client.trace_links import phoenix_trace_url

    requests = []

    def project_lookup(url, **kwargs):
        requests.append((url, kwargs))
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={
                "data": {"id": "UHJvamVjdDox=="},
            },
        )

    monkeypatch.setattr(httpx, "get", project_lookup)
    assert (
        phoenix_trace_url(
            endpoint="http://phoenix.private",
            public_endpoint="https://phoenix.public",
            project="example project",
            trace_id="trace?one",
        )
        == "https://phoenix.public/projects/UHJvamVjdDox%3D%3D/traces/trace%3Fone"
    )
    assert requests == [("http://phoenix.private/v1/projects/example%20project", {"timeout": 2})]
    monkeypatch.setattr(
        httpx, "get", lambda url, **kwargs: httpx.Response(404, request=httpx.Request("GET", url))
    )
    assert (
        phoenix_trace_url(
            endpoint="http://phoenix.private",
            public_endpoint="https://phoenix.public",
            project="unknown",
            trace_id="trace",
        )
        is None
    )
