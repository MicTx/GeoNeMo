# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from geonemo.core.health import ProbeState
from geonemo.reference.orchestration.agent_service.nemo_platform.job_capabilities import (
    PlatformJobCapabilities,
)
from geonemo.reference.orchestration.agent_service.status_probes import platform_jobs_capability

ROOT = Path(__file__).parents[4]


def test_reviewed_platform_job_capability_exposes_native_agent_execution() -> None:
    capabilities = PlatformJobCapabilities.from_file(
        ROOT / "deploy/images/nemo-platform/nemo-platform-job-capabilities.json",
        gpu_counts={"agent": 0, "vessel": 1},
    )

    assert capabilities.docker_jobs_supported is True
    assert capabilities.agent_invocation_supported is True
    assert capabilities.agent_invocation_reason is None
    assert capabilities.gpu_count("agent") == 0
    assert capabilities.gpu_count("vessel") == 1
    assert "@sha256:" in capabilities.default_task_image


def test_readiness_reports_native_agent_invocation() -> None:
    capabilities = PlatformJobCapabilities.from_file(
        ROOT / "deploy/images/nemo-platform/nemo-platform-job-capabilities.json"
    )
    runtime = type("Runtime", (), {"agent_job_capabilities": capabilities})()

    state, detail = platform_jobs_capability(runtime)

    assert state is ProbeState.READY
    assert detail == "Docker jobs ready; agent invocation available"


def test_readiness_fails_when_capability_document_was_not_loaded() -> None:
    state, detail = platform_jobs_capability(type("Runtime", (), {})())
    assert state is ProbeState.FAILED
    assert detail == "Docker Jobs capability contract unavailable"


def test_each_part_checks_the_gpu_count_of_its_own_jobs(tmp_path) -> None:
    import json

    import pytest

    document = json.loads(
        (ROOT / "deploy/images/nemo-platform/nemo-platform-job-capabilities.json").read_text()
    )
    path = tmp_path / "capabilities.json"
    path.write_text(json.dumps(document | {"vessel_gpu_count": 2}))
    # The agent part checks only its own count (decision P134).
    assert PlatformJobCapabilities.from_file(path, gpu_counts={"agent": 0}).gpu_count("vessel") == 2
    with pytest.raises(ValueError, match="vessel jobs 2 GPUs"):
        PlatformJobCapabilities.from_file(path, gpu_counts={"vessel": 1})
    path.write_text(json.dumps({k: v for k, v in document.items() if k != "vessel_gpu_count"}))
    with pytest.raises(ValueError, match="invalid shape"):
        PlatformJobCapabilities.from_file(path, gpu_counts={"vessel": 1})
    path.write_text(json.dumps(document | {"unexpected": 1}))
    with pytest.raises(ValueError, match="invalid shape"):
        PlatformJobCapabilities.from_file(path)
