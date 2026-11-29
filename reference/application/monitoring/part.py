# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference application's monitoring part: telemetry history and agent monitoring.

Core loads this module from the parts list (``geonemo_services.parts``).
"""

from __future__ import annotations

from typing import Any


def attach_monitoring(runtime: Any) -> None:
    """Load the telemetry backend when installed by the server package."""
    try:
        from .store import PostgresTelemetryStore

        runtime.telemetry_store = PostgresTelemetryStore(
            runtime.settings.resolve_telemetry_database_url(),
            error_max_records=runtime.settings.telemetry_error_max_records,
            error_retention_days=runtime.settings.telemetry_error_retention_days,
            event_max_records=runtime.settings.telemetry_event_max_records,
            event_retention_days=runtime.settings.telemetry_event_retention_days,
        )
        runtime.error_reporter.store = runtime.telemetry_store
    except Exception as exc:  # noqa: BLE001 - telemetry is best effort
        runtime.error_reporter.capture(
            exc,
            component="telemetry",
            operation="runtime:store",
        )
    try:
        from .agent_monitoring import PostgresAgentMonitoringStore

        runtime.agent_monitoring_store = PostgresAgentMonitoringStore(
            runtime.settings.resolve_telemetry_database_url(),
            retention_days=runtime.settings.agent_monitoring_retention_days,
        )
        runtime.agent_monitoring_store.verify_schema()
    except Exception as exc:  # noqa: BLE001 - independently best effort
        runtime.agent_monitoring_store = None
        runtime.error_reporter.capture(
            exc,
            component="agent-monitoring",
            operation="runtime:store",
        )


def _attach_agent_service_reader(runtime: Any) -> None:
    from .agent_service_http import attach

    attach(runtime)


def _agent_monitoring_router():
    from geonemo.reference.application.monitoring.api.agent_monitoring import router

    return router


def _agent_traces_router():
    from geonemo.reference.application.monitoring.api.agent_traces import router

    return router


def _telemetry_router():
    from geonemo.reference.application.monitoring.api.telemetry import router

    return router


def _register_cli(cli) -> None:
    from .cli import register_cli

    register_cli(cli)


def _capability(runtime):
    from geonemo.client.discovery import ServiceCapability

    return ServiceCapability(
        name="telemetry",
        available=runtime.telemetry_store is not None,
        routes=("/v1/telemetry/errors", "/v1/telemetry/events"),
    )


def _service_probes(runtime):
    from geonemo.core.health import ServiceProbe
    from geonemo.core.heartbeats import probe_process

    return (
        ServiceProbe(
            service_id="telemetry-retention",
            display_name="Telemetry Retention",
            required=True,
            probe=lambda: probe_process(runtime, "telemetry-retention"),
        ),
    )


def _record_heartbeat_event(runtime, service_id, observed_at):
    from .heartbeat_events import record_heartbeat_event

    return record_heartbeat_event(runtime, service_id, observed_at)


def _latest_heartbeat_event(runtime, service_id):
    from .heartbeat_events import latest_heartbeat_event

    return latest_heartbeat_event(runtime, service_id)


def _settings():
    from .settings import MonitoringSettings

    return MonitoringSettings


def register(registry) -> None:
    registry.add_settings(_settings)
    registry.add_cli(_register_cli)
    registry.add_capability(80, _capability)
    # Status history is core's (#92); heartbeats are also kept as operational events (P226).
    registry.add_heartbeat_events(_record_heartbeat_event, _latest_heartbeat_event)
    registry.add_service_probes(120, _service_probes)
    registry.on_runtime("services", attach_monitoring)
    # After the services stage, where the agent part attaches its in-process reader.
    registry.on_runtime("tools", _attach_agent_service_reader)
    registry.add_router(54, _agent_monitoring_router, service="monitoring")
    registry.add_router(55, _agent_traces_router, service="monitoring")
    registry.add_router(80, _telemetry_router, service="monitoring")
