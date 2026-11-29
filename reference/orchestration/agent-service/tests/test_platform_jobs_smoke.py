# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[4]
SMOKE = ROOT / "reference/orchestration/agent-service/scripts/smoke-platform-jobs.py"


def _module():
    spec = importlib.util.spec_from_file_location("geonemo_test_jobs_smoke", SMOKE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canary_uses_the_same_pinned_task_image_as_platform(monkeypatch) -> None:
    module = _module()
    config = yaml.safe_load((ROOT / "deploy/images/nemo-platform/nemo-platform.yaml").read_text())
    assert module.TASK_IMAGE == config["jobs"]["executor_defaults"]["docker"]["default_task_image"]
    assert module.TASK_IMAGE == config["agents"]["deployments"]["default_image"]
    assert config["platform"]["docker"] == {}


def test_canary_checks_completion_logs_and_cancellation(monkeypatch) -> None:
    module = _module()
    calls: list[tuple[str, str, object]] = []

    def request(_endpoint, method, path, body=None):
        calls.append((method, path, body))
        if path.endswith("execution-profiles"):
            return [{"provider": "cpu", "profile": "default", "backend": "docker"}]
        if path.endswith("/logs?limit=100"):
            return {
                "data": [{"message": "cancel-ready" if "cancel" in path else "geonemo-jobs-canary"}]
            }
        if "/jobs/execute/" in path and path.endswith("/results"):
            return {
                "data": [
                    {"name": "input_workdir"},
                    {"name": "output_workdir"},
                    {"name": "output_artifacts"},
                    {"name": "fabric_error"},
                ]
            }
        if "/jobs/execute/" in path and method == "GET":
            return {"status": "failed"}
        return {"name": "created"}

    monkeypatch.setattr(module, "_request", request)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        module,
        "_wait",
        lambda _endpoint, name: {
            "name": name,
            "status": "cancelled" if "cancel" in name else "completed",
        },
    )

    result = module.run("http://platform.invalid")

    assert result["status"] == "ready"
    assert result["log_count"] == 1
    assert result["native_agent_status"] == "failed"
    assert any(method == "POST" and path.endswith("/cancel") for method, path, _ in calls)
    native_bodies = [
        body for method, path, body in calls if method == "POST" and path.endswith("/jobs/execute")
    ]
    assert len(native_bodies) == 1
    assert native_bodies[0]["spec"]["environment"]["compute_spec"]["resources"] == {
        "requests": {"cpu": "1", "memory": "1Gi"},
        "limits": {"cpu": "4", "memory": "8Gi"},
    }
    create_bodies = [
        body for method, path, body in calls if method == "POST" and path.endswith("/jobs")
    ]
    assert len(create_bodies) == 2
    assert all(
        body["platform_spec"]["steps"][0]["executor"]["container"]["image"] == module.TASK_IMAGE
        for body in create_bodies
    )
    completion_command = create_bodies[0]["platform_spec"]["steps"][0]["executor"]["container"][
        "command"
    ]
    assert completion_command == [
        "import time; print('geonemo-jobs-canary', flush=True); time.sleep(5)"
    ]
    first_generic_create = next(
        index
        for index, (method, path, _body) in enumerate(calls)
        if method == "POST" and path.endswith("/apis/jobs/v2/workspaces/default/jobs")
    )
    native_create = next(
        index
        for index, (method, path, _body) in enumerate(calls)
        if method == "POST" and path.endswith("/jobs/execute")
    )
    assert first_generic_create < native_create


def test_wait_timeout_reports_last_observed_platform_status(monkeypatch) -> None:
    module = _module()
    monotonic_values = iter((0.0, 0.0, 2.0))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(module, "_request", lambda *_args, **_kwargs: {"status": "PENDING"})

    with pytest.raises(RuntimeError, match="last status was pending"):
        module._wait("http://platform.invalid", "stuck", timeout=1)


def test_cancellation_waits_for_process_readiness_and_rejects_early_exit(monkeypatch):
    module = _module()
    observed = []
    responses = iter(
        (
            {"status": "pending"},
            {"data": []},
            {"status": "running"},
            {"data": [{"message": "cancel-ready"}]},
        )
    )

    def request(*args):
        observed.append(args[-1])
        return next(responses)

    monkeypatch.setattr(module, "_request", request)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    module._wait_cancel_ready("http://platform.invalid", "cancel")
    assert len(observed) == 4
    monkeypatch.setattr(module, "_request", lambda *args: {"status": "error"})
    with pytest.raises(RuntimeError, match="exited before"):
        module._wait_cancel_ready("http://platform.invalid", "cancel")


def test_restart_verification_checks_native_results_logs_and_cancelled_state() -> None:
    module = _module()

    def request(_endpoint, _method, path, body=None):
        assert body is None
        if path.endswith("/results"):
            return {
                "data": [
                    {"name": "input_workdir"},
                    {"name": "output_workdir"},
                    {"name": "output_artifacts"},
                    {"name": "fabric_error"},
                ]
            }
        if path.endswith("/logs?limit=100"):
            return {"data": [{"message": "geonemo-jobs-canary"}]}
        if "geonemo-cancel" in path:
            return {"status": "cancelled"}
        if "geonemo-canary" in path:
            return {"status": "completed"}
        return {"status": "error"}

    module._request = request
    result = module.verify_existing(
        "http://platform.invalid",
        {
            "native_agent_job": "geonemo-execute-test",
            "completed_job": "geonemo-canary-test",
            "cancelled_job": "geonemo-cancel-test",
        },
    )

    assert result == {"status": "restart-ready", "native_result_count": 4}


@pytest.mark.parametrize(
    "profiles",
    [
        [],
        [{"provider": "cpu", "profile": "default", "backend": "subprocess"}],
        [
            {"provider": "cpu", "profile": "default", "backend": "docker"},
            {"provider": "subprocess", "profile": "default", "backend": "subprocess"},
        ],
    ],
)
def test_canary_rejects_an_unbounded_execution_profile(monkeypatch, profiles) -> None:
    module = _module()
    monkeypatch.setattr(module, "_request", lambda *_args, **_kwargs: profiles)
    with pytest.raises(RuntimeError):
        module.run("http://platform.invalid")
