# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vessel-detection services in readiness and status (the maritime part's probes)."""

from __future__ import annotations

from typing import Any

from geonemo.core.health import ProbeState, ServiceProbe, probe_component, probe_http_endpoint
from geonemo.core.heartbeats import probe_process


def jobs_capability(runtime: Any) -> tuple[ProbeState, str]:
    capabilities = getattr(runtime, "vessel_job_capabilities", None)
    if capabilities is None or not capabilities.docker_jobs_supported:
        return ProbeState.FAILED, "Docker Jobs capability contract unavailable"
    if capabilities.gpu_count("vessel") != 1:
        return ProbeState.FAILED, "single-GPU Jobs capability unavailable"
    return ProbeState.READY, "private single-GPU vessel profile ready"


def service_probes(runtime: Any) -> tuple[ServiceProbe, ...]:
    settings = runtime.settings
    enabled = bool(getattr(settings, "vessel_detection_enabled", False)) and (
        bool(getattr(settings, "vessel_detection_s1_enabled", False))
        or bool(getattr(settings, "vessel_detection_s2_enabled", False))
    )
    # With agents enabled, the agent part's probe already covers the shared Platform.
    agents_enabled = bool(getattr(settings, "agents_enabled", False))
    return (
        ServiceProbe(
            service_id="vessel-tools-postgres",
            display_name="Vessel Tools Postgres",
            required=True,
            enabled=enabled,
            probe=lambda: probe_component(runtime.vessel_detection_store),
        ),
        ServiceProbe(
            service_id="vessel-platform",
            display_name="Vessel NeMo Platform",
            required=True,
            enabled=enabled and not agents_enabled,
            probe=lambda: probe_http_endpoint(
                f"{settings.vessel_platform_endpoint.rstrip('/')}/health/ready"
            ),
        ),
        ServiceProbe(
            service_id="vessel-platform-jobs",
            display_name="Vessel Platform Jobs",
            required=True,
            enabled=enabled,
            probe=lambda: jobs_capability(runtime),
        ),
        ServiceProbe(
            service_id="vessel-controller",
            display_name="Vessel Controller",
            required=True,
            enabled=enabled,
            probe=lambda: probe_process(runtime, "vessel-controller"),
        ),
    )
