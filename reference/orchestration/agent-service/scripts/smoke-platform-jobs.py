#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the private Platform Jobs Docker plane without provider access."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

TASK_IMAGE = (
    "nvcr.io/nvidia/nemo-platform/nmp-api:0.5.0@"
    "sha256:691d1b27eb5d31284c38c7bc9b736dd92cceb38ec53287265fefa98f7ea88864"
)
TERMINAL = {"completed", "failed", "cancelled", "error"}
EXPECTED_NATIVE_RESULTS = {"input_workdir", "output_workdir", "output_artifacts"}


def _request(endpoint: str, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    payload = json.dumps(body).encode() if body is not None else None
    request = Request(
        endpoint.rstrip("/") + path,
        data=payload,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=10) as response:  # noqa: S310 - fixed private endpoint
            return json.loads(response.read())
    except HTTPError as exc:
        detail = exc.read(2_000).decode("utf-8", errors="replace")
        raise RuntimeError(f"Platform Jobs returned HTTP {exc.code}: {detail}") from exc


def _wait(endpoint: str, name: str, *, timeout: float = 180) -> dict[str, Any]:
    path = f"/apis/jobs/v2/workspaces/default/jobs/{name}"
    deadline = time.monotonic() + timeout
    last_status = "unknown"
    while time.monotonic() < deadline:
        job = _request(endpoint, "GET", path)
        status = str(job.get("status") or "").casefold()
        last_status = status or "missing"
        if status in TERMINAL:
            return job
        time.sleep(1)
    raise RuntimeError(
        f"Platform job {name} did not reach a terminal state; last status was {last_status}"
    )


def _create(endpoint: str, name: str, command: list[str]) -> dict[str, Any]:
    return _request(
        endpoint,
        "POST",
        "/apis/jobs/v2/workspaces/default/jobs",
        {
            "name": name,
            "source": "geonemo-services-smoke",
            "spec": {"canary": True},
            "platform_spec": {
                "steps": [
                    {
                        "name": "canary-step",
                        "executor": {
                            "provider": "cpu",
                            "profile": "default",
                            "container": {
                                "image": TASK_IMAGE,
                                "entrypoint": ["python", "-c"],
                                "command": command,
                            },
                        },
                        "config": {},
                    }
                ]
            },
        },
    )


def _wait_cancel_ready(endpoint: str, name: str, *, timeout: float = 90) -> None:
    """Cancel a running process, after its startup has completed."""
    path = f"/apis/jobs/v2/workspaces/default/jobs/{name}"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = _request(endpoint, "GET", path)
        if str(job.get("status") or "").casefold() in TERMINAL:
            raise RuntimeError("Platform cancellation worker exited before it was ready")
        logs = _request(endpoint, "GET", path + "/logs?limit=100")
        if any("cancel-ready" in str(row.get("message") or "") for row in logs.get("data", [])):
            return
        time.sleep(1)
    raise RuntimeError("Platform cancellation worker did not report readiness")


def _exercise_native_agent_job(endpoint: str, suffix: str) -> dict[str, Any]:
    """Prove the native ExecuteAgentJob route compiles and runs its task image."""

    agent_name = f"geonemo-execute-canary-{suffix}"
    _request(
        endpoint,
        "POST",
        "/apis/agents/v2/workspaces/default/agents",
        {
            "name": agent_name,
            "config_format": "nemo-agents-spec-v1",
            "config": {
                "config_format": "nemo-agents-spec-v1",
                "name": agent_name,
                "default_harness": "deepagents",
                "harnesses": {"deepagents": {"kind": "deepagents", "settings": {"deepagents": {}}}},
                "models": {
                    "default": {
                        "provider": "nvidia",
                        "model": "provider-free-canary",
                        "api_key_env": "NVIDIA_API_KEY",
                    }
                },
                "environment": {"workspace": "./workspace", "artifacts": "./artifacts"},
            },
        },
    )
    job_name = f"geonemo-execute-{suffix}"
    _request(
        endpoint,
        "POST",
        "/apis/agents/v2/workspaces/default/jobs/execute",
        {
            "name": job_name,
            "profile": "default",
            "spec": {
                "agent": agent_name,
                "input": "Provider-free native execute contract canary.",
                "timeout_seconds": 30,
                "environment": {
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
            },
        },
    )
    path = f"/apis/agents/v2/workspaces/default/jobs/execute/{job_name}"
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        job = _request(endpoint, "GET", path)
        status = str(job.get("status") or "").casefold()
        if status in TERMINAL:
            if status not in {"completed", "failed", "error"}:
                raise RuntimeError(f"native agent execute ended unexpectedly: {status}")
            results = _request(endpoint, "GET", path + "/results")
            result_names = {str(item.get("name")) for item in results.get("data", [])}
            if not EXPECTED_NATIVE_RESULTS.issubset(result_names) or not result_names.intersection(
                {"fabric_run_result", "fabric_error"}
            ):
                raise RuntimeError("native agent execute did not retain Fabric results")
            return {"name": job_name, "status": status, "results": results}
        time.sleep(1)
    raise RuntimeError("native agent execute canary did not reach a terminal state")


def run(endpoint: str) -> dict[str, Any]:
    profiles = _request(endpoint, "GET", "/apis/jobs/v2/execution-profiles")
    if not any(
        profile.get("provider") == "cpu" and profile.get("backend") == "docker"
        for profile in profiles
    ):
        raise RuntimeError("Platform Jobs has no Docker CPU/default execution profile")
    if any(profile.get("provider") == "subprocess" for profile in profiles):
        raise RuntimeError("Platform Jobs unexpectedly advertises subprocess execution")

    suffix = uuid.uuid4().hex[:12]
    # Prove the bounded CPU lifecycle before the native Agent GPU canary. Platform
    # reports a terminal Agent status before its allocator has necessarily released
    # the compiled task attempt; submitting CPU work immediately after that transition
    # can leave the next attempt pending indefinitely on the locked 0.5 scheduler.
    completed_name = f"geonemo-canary-{suffix}"
    # Keep the deliberately tiny task alive across multiple reconciliation
    # intervals. This proves the ACTIVE transition before completion and avoids
    # making the smoke contract depend on observing an instant process exit.
    _create(
        endpoint,
        completed_name,
        ["import time; print('geonemo-jobs-canary', flush=True); time.sleep(5)"],
    )
    completed = _wait(endpoint, completed_name)
    if str(completed.get("status")).casefold() != "completed":
        raise RuntimeError(f"Platform completion canary failed: {completed.get('status')}")

    log_path = f"/apis/jobs/v2/workspaces/default/jobs/{completed_name}/logs?limit=100"
    deadline = time.monotonic() + 60
    messages: list[str] = []
    while time.monotonic() < deadline:
        logs = _request(endpoint, "GET", log_path)
        messages = [str(row.get("message") or "") for row in logs.get("data", [])]
        if any("geonemo-jobs-canary" in message for message in messages):
            break
        time.sleep(1)
    else:
        raise RuntimeError("Platform completion canary logs were not retained")

    cancelled_name = f"geonemo-cancel-{suffix}"
    _create(
        endpoint,
        cancelled_name,
        ["import time; print('cancel-ready', flush=True); time.sleep(120)"],
    )
    _wait_cancel_ready(endpoint, cancelled_name)
    _request(
        endpoint,
        "POST",
        f"/apis/jobs/v2/workspaces/default/jobs/{cancelled_name}/cancel",
        {},
    )
    cancelled = _wait(endpoint, cancelled_name)
    if str(cancelled.get("status")).casefold() != "cancelled":
        raise RuntimeError(f"Platform cancellation canary failed: {cancelled.get('status')}")

    native = _exercise_native_agent_job(endpoint, suffix)

    return {
        "status": "ready",
        "completed_job": completed_name,
        "cancelled_job": cancelled_name,
        "log_count": len(messages),
        "native_agent_job": native["name"],
        "native_agent_status": native["status"],
    }


def verify_existing(endpoint: str, state: dict[str, Any]) -> dict[str, Any]:
    """Verify terminal state, logs, and native results after Platform restart."""

    native_name = str(state.get("native_agent_job") or "")
    completed_name = str(state.get("completed_job") or "")
    cancelled_name = str(state.get("cancelled_job") or "")
    if not native_name or not completed_name or not cancelled_name:
        raise RuntimeError("restart verification state is incomplete")

    native_path = f"/apis/agents/v2/workspaces/default/jobs/execute/{native_name}"
    native = _request(endpoint, "GET", native_path)
    if str(native.get("status") or "").casefold() not in TERMINAL:
        raise RuntimeError("native agent job did not retain terminal state")
    results = _request(endpoint, "GET", native_path + "/results")
    result_names = {str(item.get("name")) for item in results.get("data", [])}
    if not EXPECTED_NATIVE_RESULTS.issubset(result_names) or not result_names.intersection(
        {"fabric_run_result", "fabric_error"}
    ):
        raise RuntimeError("native agent results did not survive Platform restart")

    completed_path = f"/apis/jobs/v2/workspaces/default/jobs/{completed_name}"
    completed = _request(endpoint, "GET", completed_path)
    if str(completed.get("status") or "").casefold() != "completed":
        raise RuntimeError("completed job state did not survive Platform restart")
    logs = _request(endpoint, "GET", completed_path + "/logs?limit=100")
    if not any(
        "geonemo-jobs-canary" in str(row.get("message") or "") for row in logs.get("data", [])
    ):
        raise RuntimeError("completed job logs did not survive Platform restart")

    cancelled = _request(
        endpoint,
        "GET",
        f"/apis/jobs/v2/workspaces/default/jobs/{cancelled_name}",
    )
    if str(cancelled.get("status") or "").casefold() != "cancelled":
        raise RuntimeError("cancelled job state did not survive Platform restart")
    return {"status": "restart-ready", "native_result_count": len(result_names)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://nemo-platform-management:8080")
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="read prior smoke JSON from stdin and verify it after a Platform restart",
    )
    args = parser.parse_args()
    result = (
        verify_existing(args.endpoint, json.load(sys.stdin))
        if args.verify_existing
        else run(args.endpoint)
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
