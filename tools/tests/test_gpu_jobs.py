# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The GPU job backend port and its NeMo Platform Jobs adapter (design decision 8)."""

import httpx
import pytest

from geonemo.tools.gpu_jobs import (
    GpuJobError,
    GpuJobReconcileError,
    GpuJobSpec,
    GpuJobUnavailableError,
    PlatformJobsBackend,
)

JOB = GpuJobSpec(
    name="example-job-1",
    source="example-tool",
    identity={"schema": "example/v1", "input_sha256": "0" * 64},
    step="run",
    image="registry.example/worker@sha256:" + "1" * 64,
    entrypoint=("python3", "-m", "example"),
    environment=(("EXAMPLE", "1"),),
    requests={"cpu": "2", "memory": "8Gi"},
    limits={"cpu": "8", "memory": "32Gi"},
    config={"input": "request.json"},
    staleness_timeout_seconds=600,
)


def backend(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return PlatformJobsBackend(client, endpoint="http://platform.test/", workspace="geo space")


def test_submit_sends_one_single_gpu_step_and_reports_the_status():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(201, json={"status": "Pending", "spec": JOB.identity})

    record = backend(handler).submit(JOB)
    assert (record.name, record.status, record.created) == ("example-job-1", "pending", True)
    assert seen[0].url.raw_path == b"/apis/jobs/v2/workspaces/geo%20space/jobs"
    step = PlatformJobsBackend.body(JOB)["platform_spec"]["steps"][0]
    assert step["executor"]["resources"]["num_gpus"] == 1
    assert step["executor"]["container"]["entrypoint"] == ["python3", "-m", "example"]
    assert step["lifecycle"] == {"staleness_timeout_seconds": 600}


def test_a_job_that_exists_is_read_back_instead_of_created():
    def handler(request):
        if request.method == "POST":
            return httpx.Response(409)
        return httpx.Response(200, json={"spec": {"other": True}})

    record = backend(handler).submit(JOB)
    assert not record.created and record.identity == {"other": True}
    assert record.status == "created"


def test_errors_carry_the_cause():
    with pytest.raises(GpuJobReconcileError):
        backend(lambda r: httpx.Response(409 if r.method == "POST" else 500)).submit(JOB)
    with pytest.raises(GpuJobError) as rejected:
        backend(lambda r: httpx.Response(503)).submit(JOB)
    assert rejected.value.status_code == 503

    def unreachable(request):
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(GpuJobUnavailableError):
        backend(unreachable).get("example-job-1")


def test_get_returns_none_for_a_missing_job_and_reads_the_submission_back():
    assert backend(lambda r: httpx.Response(404)).get("example-job-1") is None
    payload = PlatformJobsBackend.body(JOB) | {"status": "active"}
    jobs = backend(lambda r: httpx.Response(200, json=payload))
    submitted = jobs.submission(jobs.get("example-job-1"))
    assert (submitted.steps, submitted.step, submitted.image) == (1, "run", JOB.image)
    assert submitted.environment == (("EXAMPLE", "1"),)


def test_a_read_only_config_mapping_is_sent_as_json():
    from dataclasses import replace
    from types import MappingProxyType

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(201, json={"status": "created"})

    backend(handler).submit(replace(JOB, config=MappingProxyType({"input": "request.json"})))
    assert b'"config":{"input":"request.json"}' in seen[0].content.replace(b" ", b"")
