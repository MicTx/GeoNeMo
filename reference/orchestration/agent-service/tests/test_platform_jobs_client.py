# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from contextlib import AbstractContextManager
from types import SimpleNamespace

import httpx
import pytest

from geonemo.core.api.app import create_app
from geonemo.core.config import Settings
from geonemo.reference.orchestration.agent_service.jobs import (
    NeMoPlatformJobsError,
    RegisteredAgentJobTarget,
    SdkNeMoPlatformJobsClient,
)


class _Stream(AbstractContextManager):
    def __init__(self, chunks):
        self.chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def iter_bytes(self, *, chunk_size):
        assert 1024 <= chunk_size <= 1024 * 1024
        yield from self.chunks


class _StreamingResults:
    def __init__(self, owner):
        self.owner = owner

    def download(self, name, *, job, workspace):
        self.owner.calls.append(("download", job, workspace, name))
        return _Stream([b"one", b"two"])


class _Results:
    def __init__(self, owner):
        self.owner = owner
        self.with_streaming_response = _StreamingResults(owner)

    def list(self, name, *, workspace):
        self.owner.calls.append(("results", name, workspace))
        return {
            "data": [
                {"name": "input_workdir", "created_at": "2026-01-01T00:00:00Z"},
                {"name": "fabric_run_result", "updated_at": "2026-01-01T00:00:01Z"},
            ]
        }


class _Jobs:
    def __init__(self):
        self.calls = []
        self.results = _Results(self)
        self.statuses = ["active", "cancelling", "cancelled"]
        self.retrieve_payload = {"status": "pending"}

    def retrieve(self, name, *, workspace):
        self.calls.append(("retrieve", name, workspace))
        return self.retrieve_payload

    def get_status(self, name, *, workspace):
        self.calls.append(("status", name, workspace))
        return {"status": self.statuses.pop(0) if self.statuses else "cancelled"}

    def get_logs(self, name, **kwargs):
        self.calls.append(("logs", name, kwargs))
        return {
            "data": [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "job_step": "execute",
                    "job_task": "task-1",
                    "message": "authorization=Bearer-secret useful output",
                }
            ],
            "next_page_cursor": "next",
        }

    def cancel(self, name, *, workspace):
        self.calls.append(("cancel", name, workspace))
        return {"status": "cancelling"}


def _target():
    return RegisteredAgentJobTarget(
        registration_id="coast-agent",
        platform_agent_name="coast-agent-release",
        environment={
            "environment_spec": {
                "provider": "local",
                "env": {"NVIDIA_API_KEY": "platform-inference-gateway"},
            },
            "compute_spec": {
                "resources": {
                    "requests": {
                        "cpu": "1",
                        "memory": "1Gi",
                    },
                    "limits": {
                        "cpu": "4",
                        "memory": "8Gi",
                    },
                }
            },
        },
    )


def _client(handler=None):
    jobs = _Jobs()
    requests = []

    def default_handler(request):
        requests.append(request)
        return httpx.Response(201, json={"status": "pending"})

    native = httpx.Client(transport=httpx.MockTransport(handler or default_handler))
    client = SdkNeMoPlatformJobsClient(
        sdk=SimpleNamespace(jobs=jobs),
        native_client=native,
        endpoint="http://platform.invalid",
        targets={"coast-agent": _target()},
        poll_seconds=0.01,
        sleep=lambda _seconds: None,
    )
    return client, jobs, requests, native


def test_registered_agent_target_rejects_local_gpu_requests() -> None:
    target = _target()
    environment = json.loads(json.dumps(target.environment))
    environment["compute_spec"]["resources"]["limits"]["nvidia.com/gpu"] = "1"
    native = httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(500)))
    try:
        with pytest.raises(ValueError, match="unreviewed compute resources"):
            SdkNeMoPlatformJobsClient(
                sdk=SimpleNamespace(jobs=_Jobs()),
                native_client=native,
                endpoint="http://platform.invalid",
                targets={
                    "coast-agent": RegisteredAgentJobTarget(
                        registration_id="coast-agent",
                        platform_agent_name="coast-agent-release",
                        environment=environment,
                    )
                },
            )
    finally:
        native.close()


def test_execute_uses_only_native_registered_agent_contract() -> None:
    client, _jobs, requests, native = _client()
    try:
        job = client.execute_agent(
            "coast-agent",
            "Inspect the approved collection.",
            idempotency_key="product-run-1",
            timeout_seconds=300,
        )
    finally:
        native.close()

    assert job.status == "pending"
    assert job.name.startswith("geonemo-agent-coast-agent-")
    assert len(requests) == 1
    request = requests[0]
    assert request.url.path == "/apis/agents/v2/workspaces/default/jobs/execute"
    body = json.loads(request.content)
    assert set(body) == {"name", "profile", "spec"}
    assert body["profile"] == "default"
    assert set(body["spec"]) == {"agent", "input", "environment", "timeout_seconds"}
    assert body["spec"]["agent"] == "coast-agent-release"
    assert "image" not in json.dumps(body)
    assert "command" not in json.dumps(body)


def test_sdk_reads_are_bounded_redacted_and_streamed() -> None:
    client, jobs, _requests, native = _client()
    name = client._job_name("coast-agent", "product-run-1")
    try:
        assert client.get_job(name).status == "pending"
        page = client.tail_job_logs(name, limit=25, cursor="cursor")
        assert page.next_cursor == "next"
        assert page.items[0].message == "authorization=<redacted> useful output"
        assert [item.name for item in client.list_job_results(name)] == [
            "input_workdir",
            "fabric_run_result",
        ]
        assert b"".join(client.download_job_result(name, "fabric_run_result")) == b"onetwo"
    finally:
        native.close()

    assert (
        "logs",
        name,
        {"workspace": "default", "limit": 25, "page_cursor": "cursor"},
    ) in jobs.calls
    assert ("download", name, "default", "fabric_run_result") in jobs.calls


def test_idempotent_conflict_adopts_only_the_same_native_execution() -> None:
    client, jobs, _requests, native = _client(
        lambda _request: httpx.Response(409, json={"detail": "already exists"})
    )
    jobs.retrieve_payload = {
        "status": "active",
        "source": "nemo-agents-plugin-execute",
        "spec": {
            "request": {
                "agent": "coast-agent-release",
                "input": "same input",
                "timeout_seconds": 300.0,
                "environment": _target().environment,
            }
        },
    }
    try:
        adopted = client.execute_agent(
            "coast-agent",
            "same input",
            idempotency_key="product-run-1",
            timeout_seconds=300,
        )
        assert adopted.status == "active"
        with pytest.raises(NeMoPlatformJobsError, match="different execution"):
            client.execute_agent(
                "coast-agent",
                "different input",
                idempotency_key="product-run-1",
                timeout_seconds=300,
            )
    finally:
        native.close()


def test_sdk_failures_are_mapped_to_bounded_internal_errors() -> None:
    client, jobs, _requests, native = _client()
    jobs.get_status = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        RuntimeError("credential at http://private-platform:8080")
    )
    try:
        with pytest.raises(NeMoPlatformJobsError) as failure:
            client.get_job_status(client._job_name("coast-agent", "product-run-1"))
    finally:
        native.close()
    assert str(failure.value) == "Platform Jobs status failed"


def test_cancel_waits_for_terminal_and_is_idempotent() -> None:
    client, jobs, _requests, native = _client()
    name = client._job_name("coast-agent", "product-run-1")
    try:
        assert client.cancel_job(name) == "cancelled"
        assert client.cancel_job(name) == "cancelled"
    finally:
        native.close()
    assert [call[0] for call in jobs.calls].count("cancel") == 1


@pytest.mark.parametrize(
    "operation",
    [
        lambda client: client.execute_agent(
            "unknown", "input", idempotency_key="request-1", timeout_seconds=300
        ),
        lambda client: client.execute_agent(
            "coast-agent", "", idempotency_key="request-1", timeout_seconds=300
        ),
        lambda client: client.execute_agent(
            "coast-agent", "input", idempotency_key="request-1", timeout_seconds=59
        ),
        lambda client: client.get_job("arbitrary-platform-job"),
        lambda client: client.tail_job_logs(
            client._job_name("coast-agent", "request-1"), limit=501
        ),
        lambda client: list(
            client.download_job_result(client._job_name("coast-agent", "request-1"), "../../secret")
        ),
    ],
)
def test_adapter_rejects_unbounded_or_generic_job_inputs(operation) -> None:
    client, _jobs, _requests, native = _client()
    try:
        with pytest.raises(ValueError):
            operation(client)
    finally:
        native.close()


def test_services_openapi_has_no_generic_platform_jobs_proxy() -> None:
    paths = create_app(settings=Settings()).openapi()["paths"]
    assert not any("/apis/jobs" in path or "platform/jobs" in path for path in paths)


def test_unknown_result_fails_closed() -> None:
    client, jobs, _requests, native = _client()
    jobs.results.list = lambda *_args, **_kwargs: {"data": [{"name": "unknown"}]}
    try:
        with pytest.raises(NeMoPlatformJobsError, match="unrecognized"):
            client.list_job_results(client._job_name("coast-agent", "request-1"))
    finally:
        native.close()
