# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference orchestration's services in readiness and status (its part's probes)."""

from __future__ import annotations

from typing import Any

from geonemo.core.health import ProbeState, ServiceProbe, probe_http_endpoint
from geonemo.core.heartbeats import probe_process


def platform_jobs_capability(runtime: Any) -> tuple[ProbeState, str]:
    capabilities = getattr(runtime, "agent_job_capabilities", None)
    if capabilities is None or not capabilities.docker_jobs_supported:
        return ProbeState.FAILED, "Docker Jobs capability contract unavailable"
    invocation = "available" if capabilities.agent_invocation_supported else "unavailable"
    return ProbeState.READY, f"Docker jobs ready; agent invocation {invocation}"


def event_wakes_detail(runtime: Any) -> tuple[ProbeState, str]:
    """Degraded while the controller reports that event wakes cannot read the feeds.

    The controller publishes its feed availability in its queue observations; this reads
    the newest one, so the probe needs no credential of its own (decision P93).
    """
    current = (ProbeState.READY, "process heartbeat is current")
    store = getattr(runtime, "telemetry_store", None)
    if store is None or not getattr(runtime.settings, "agent_event_wakes_enabled", False):
        return current
    page = store.list_events(
        service_id="agent-controller", event_type="agent.event-queues.v1", limit=1, offset=0
    )
    if not page.items:
        return current
    feeds = (page.items[0].attributes or {}).get("event_feeds") or {}
    if feeds.get("available") is False:
        detail = str(feeds.get("detail") or "the event feeds cannot be read")[:200]
        return ProbeState.DEGRADED, "event wakes are unavailable: " + detail
    return current


def service_probes(runtime: Any) -> tuple[ServiceProbe, ...]:
    settings = runtime.settings
    enabled = bool(getattr(settings, "agents_enabled", False))
    return (
        ServiceProbe(
            service_id="nemo-platform",
            display_name="NeMo Platform",
            required=True,
            enabled=enabled,
            probe=lambda: probe_http_endpoint(
                f"{settings.agent_platform_endpoint.rstrip('/')}/health/ready"
            ),
        ),
        ServiceProbe(
            service_id="nemo-platform-jobs",
            display_name="NeMo Platform Jobs",
            required=True,
            enabled=enabled,
            probe=lambda: platform_jobs_capability(runtime),
        ),
        ServiceProbe(
            service_id="agent-controller",
            display_name="Agent Controller",
            required=True,
            enabled=enabled,
            probe=lambda: probe_process(
                runtime, "agent-controller", lambda: event_wakes_detail(runtime)
            ),
        ),
    )
