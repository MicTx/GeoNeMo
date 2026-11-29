# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from geonemo.client.agent_records import DeploymentStatus, Run, RunStatus
from geonemo.reference.application.monitoring.agent_monitor import (
    AgentMonitor,
    _matches,
    resource_sample,
)
from geonemo.reference.application.monitoring.agent_monitoring import MemoryAgentMonitoringStore
from geonemo.reference.application.monitoring.api.agent_monitoring import (
    agent_monitoring_detail,
    fleet_monitoring,
)
from test_agent_monitoring import _AgentStore

DEPLOYMENT = "092ea22f-77c2-4906-b772-fc35ee4e4d94"
RUN = "61ab73b4-9b7c-4ee5-8a9f-c38738b986f3"
NAME = "report-generator-092ea22f77c24906b772fc35ee4e4d94-deployment"


def _entry(now):
    return {
        "name": "dep-default-report-generator-092ea22f77c24906b772-f33b0055",
        "container_id": "production-fixture",
        "labels": {
            "nemo.nvidia.com/deployment-workspace": "default",
            "nemo.nvidia.com/deployment-name": NAME,
            "nemo.nvidia.com/container-role": "server",
            "nemo.nvidia.com/resource-scope": "geonemo-services-production",
        },
        "gpu_ids": ["0"],
        "observations": [
            {
                "observed_at": (now - timedelta(seconds=10)).isoformat(),
                "stats": {
                    "cpu_stats": {
                        "cpu_usage": {"total_usage": 200},
                        "system_cpu_usage": 1000,
                        "online_cpus": 4,
                    },
                    "precpu_stats": {"cpu_usage": {"total_usage": 100}, "system_cpu_usage": 800},
                    "memory_stats": {"stats": {"rss": 768}},
                    "networks": {"eth0": {"rx_bytes": 123, "tx_bytes": 456}},
                },
                "dcgm": {"0": {"DCGM_FI_DEV_GPU_UTIL": 37, "DCGM_FI_DEV_FB_USED": 512}},
            }
        ],
    }


@pytest.mark.parametrize(
    "mutation",
    [
        {"nemo.nvidia.com/deployment-workspace": "other"},
        {"nemo.nvidia.com/deployment-name": NAME + "-unrelated"},
        {"nemo.nvidia.com/container-role": "sidecar"},
    ],
)
def test_exact_platform_identity_rejects_similar_names_and_wrong_workspace(mutation):
    entry = _entry(datetime.now(UTC))
    entry["labels"].update(mutation)
    deployment = SimpleNamespace(platform_deployment_name=NAME, platform_deployment_id=DEPLOYMENT)
    assert not _matches(entry, deployment, resource_scope="geonemo-services-production")
    assert not _matches({"name": "prefix-" + NAME, "labels": {"arbitrary": DEPLOYMENT}}, deployment)


@pytest.mark.parametrize("status", [DeploymentStatus.HEALTHY, DeploymentStatus.STOPPED])
def test_completed_eleven_second_run_retains_real_measurement_and_api_history(tmp_path, status):
    now = datetime.now(UTC)
    store = _AgentStore()
    store.deployment = store.deployment.model_copy(
        update={
            "id": DEPLOYMENT,
            "platform_deployment_name": NAME,
            "platform_deployment_id": DEPLOYMENT,
            "status": status,
        }
    )
    run = Run(
        id=RUN,
        conversation_id="conversation-1",
        deployment_id=DEPLOYMENT,
        status=RunStatus.SUCCEEDED,
        input_message_id="message-1",
        input_sequence=1,
        created_at=now - timedelta(minutes=2),
        started_at=now - timedelta(seconds=15),
        completed_at=now - timedelta(seconds=4),
    )
    store.list_all_deployments = lambda **kwargs: ([store.deployment], 1)

    def runs(**kwargs):
        return ([], 0) if kwargs.get("status") == RunStatus.RUNNING else ([run], 1)

    store.list_runs = runs
    monitoring = MemoryAgentMonitoringStore()
    output = tmp_path / "snapshot.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "observed_at": now.isoformat(),
                "resource_scope": "geonemo-services-production",
                "containers": [_entry(now)],
            }
        )
    )
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, text='DCGM_FI_DEV_GPU_UTIL{gpu="0"} 99')
        )
    )
    subject = AgentMonitor(
        store,
        monitoring,
        snapshot_path=output,
        dcgm_endpoint="http://dcgm",
        phoenix_endpoint="http://phoenix",
        client=client,
        resource_scope="geonemo-services-production",
    )
    assert subject.process_once()["resource_samples"] == 1
    assert subject.process_once()["resource_samples"] == 0
    sample = monitoring.latest_sample(store.agent.id)
    assert sample.run_id == RUN
    assert run.started_at <= sample.observed_at <= run.completed_at
    assert sample.cpu_cores == 2
    assert sample.rss_bytes == 768
    assert sample.network_rx_bytes == 123
    assert sample.gpu_utilization_percent == 37  # capture-time source, not current 99
    assert sample.gpu_memory_bytes == 512 * 1024 * 1024
    runtime = SimpleNamespace(
        agent_service_reader=store,
        agent_monitoring_store=monitoring,
        settings=SimpleNamespace(
            agent_monitoring_stale_after_seconds=45, public_phoenix_endpoint="http://phoenix"
        ),
    )
    detail = agent_monitoring_detail(
        store.agent.id,
        runtime,
        deployment_id=DEPLOYMENT,
        run_id=RUN,
        from_time=now - timedelta(minutes=1),
        to_time=now,
        max_points=600,
    )
    assert detail.resource_history[0].run_id == RUN
    if status == DeploymentStatus.HEALTHY:
        assert fleet_monitoring(runtime).items[0].resources.available


@pytest.mark.parametrize("age", [46, -10])
def test_stale_or_future_observation_cannot_be_freshened_by_file_timestamp(tmp_path, age):
    now = datetime.now(UTC)
    store = _AgentStore()
    store.deployment.platform_deployment_name = NAME
    store.list_all_deployments = lambda **kwargs: ([store.deployment], 1)
    store.list_runs = lambda **kwargs: ([], 0)
    entry = _entry(now)
    entry["observations"][0]["observed_at"] = (now - timedelta(seconds=age)).isoformat()
    output = tmp_path / "snapshot.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "observed_at": now.isoformat(),
                "resource_scope": "geonemo-services-production",
                "containers": [entry],
            }
        )
    )
    subject = AgentMonitor(
        store,
        MemoryAgentMonitoringStore(),
        snapshot_path=output,
        dcgm_endpoint="http://dcgm",
        phoenix_endpoint="http://phoenix",
        resource_scope="geonemo-services-production",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, text=""))
        ),
    )
    assert subject.process_once()["resource_samples"] == 0


def test_missing_sources_are_unavailable_and_bucket_identity_is_stable():
    now = datetime.now(UTC)
    kwargs = dict(agent_id="agent", deployment_id=DEPLOYMENT, run_id=RUN, observed_at=now, dcgm={})
    sample = resource_sample({}, **kwargs)
    assert sample.cpu_cores is sample.rss_bytes is sample.network_rx_bytes is None
    assert sample.network_tx_bytes is sample.gpu_utilization_percent is None
    assert resource_sample({}, **kwargs).id == sample.id


@pytest.mark.parametrize("malformed", [{"cpu_stats": ["bad"]}, {"memory_stats": ["bad"]}])
def test_malformed_nested_source_is_ignored_without_breaking_worker(tmp_path, malformed):
    now = datetime.now(UTC)
    store = _AgentStore()
    store.deployment.platform_deployment_name = NAME
    store.list_all_deployments = lambda **kwargs: ([store.deployment], 1)
    store.list_runs = lambda **kwargs: ([], 0)
    entry = _entry(now)
    valid = {**entry["observations"][0], "observed_at": now.isoformat()}
    entry["observations"][0]["stats"] = malformed
    entry["observations"].append(valid)
    output = tmp_path / "snapshot.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "observed_at": now.isoformat(),
                "resource_scope": "geonemo-services-production",
                "containers": [entry],
            }
        )
    )
    monitoring = MemoryAgentMonitoringStore()
    subject = AgentMonitor(
        store,
        monitoring,
        snapshot_path=output,
        dcgm_endpoint="http://dcgm",
        phoenix_endpoint="http://phoenix",
        resource_scope="geonemo-services-production",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, text=""))
        ),
    )
    assert subject.process_once()["resource_samples"] >= 1
    assert monitoring.latest_sample(store.agent.id).cpu_cores == 2
