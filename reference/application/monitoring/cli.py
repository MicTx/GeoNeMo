# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admin commands of the reference application's monitoring.

The monitoring part registers these with the admin CLI.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Annotated

import typer


def _runtime():
    """A runtime for the command, built like the admin CLI's (core's router extension)."""
    from geonemo.core import parts

    return parts.command_runtime()


def _emit(value: object) -> None:
    typer.echo(json.dumps(value, sort_keys=True, indent=2, default=str))


def _prune_telemetry(runtime) -> dict[str, int]:
    store = runtime.telemetry_store
    if store is None:
        raise RuntimeError("telemetry store is unavailable")
    removed = store.prune()
    # Status history is core's (#92); its retention is reported with the telemetry counts.
    status = runtime.status_store.prune() if runtime.status_store is not None else {}
    return replace(removed, **status).as_dict()


def agents_monitor(
    once: Annotated[bool, typer.Option(help="Collect at most one resource cycle.")] = False,
) -> None:
    """Correlate private Platform/DCGM/Phoenix observations into bounded history."""
    from geonemo.core.heartbeats import start_component_heartbeat

    from .agent_monitor import AgentMonitor

    runtime = _runtime()
    heartbeat = start_component_heartbeat(runtime, "agent-monitor")
    monitor = None
    try:
        reader = getattr(runtime, "agent_service_reader", None)
        if reader is None or not reader.available or runtime.agent_monitoring_store is None:
            raise RuntimeError("agent monitoring is unavailable")
        monitor = AgentMonitor(
            reader,
            runtime.agent_monitoring_store,
            snapshot_path=runtime.settings.agent_resource_snapshot_file,
            dcgm_endpoint=runtime.settings.agent_dcgm_endpoint,
            phoenix_endpoint=runtime.settings.phoenix_endpoint,
            phoenix_project=runtime.settings.agent_phoenix_project,
            platform_workspace=runtime.settings.agent_platform_workspace,
            resource_scope=runtime.settings.nemo_deployments_resource_scope,
            stale_after_seconds=runtime.settings.agent_monitoring_stale_after_seconds,
        )
        if once:
            _emit(monitor.process_once())
        else:
            monitor.run_forever(interval_seconds=runtime.settings.agent_monitor_interval_seconds)
    finally:
        if monitor is not None:
            monitor.close()
        heartbeat.close()
        runtime.close()


def telemetry_prune() -> None:
    """Apply configured telemetry and status retention once."""

    runtime = _runtime()
    try:
        _emit(_prune_telemetry(runtime))
    finally:
        runtime.close()


def telemetry_retention(
    once: Annotated[bool, typer.Option(help="Prune once and exit.")] = False,
    poll_seconds: Annotated[
        float,
        typer.Option(min=0.0, help="Cycle interval; 0 uses the configured interval."),
    ] = 0.0,
) -> None:
    """Continuously enforce telemetry and status retention."""

    from geonemo.core.heartbeats import cooperative_shutdown, start_component_heartbeat

    runtime = _runtime()
    heartbeat = start_component_heartbeat(runtime, "telemetry-retention")
    try:
        with cooperative_shutdown() as stop:
            while not stop.is_set():
                _emit(_prune_telemetry(runtime))
                if once:
                    return
                stop.wait(poll_seconds or runtime.settings.telemetry_retention_interval_seconds)
    finally:
        heartbeat.close()
        runtime.close()


def _stores(settings):
    from .agent_monitoring import PostgresAgentMonitoringStore
    from .store import PostgresTelemetryStore

    return (
        PostgresTelemetryStore(settings.resolve_telemetry_migration_database_url()),
        PostgresAgentMonitoringStore(
            settings.resolve_telemetry_migration_database_url(),
            retention_days=settings.agent_monitoring_retention_days,
        ),
    )


def ensure_schema(settings) -> None:
    for store in _stores(settings):
        store.ensure_schema()


def verify_schema(settings) -> None:
    for store in _stores(settings):
        store.verify_schema()


def register_cli(cli) -> None:
    from .trace_commands import app as trace_commands_app

    telemetry = cli.group("telemetry", help="Maintain telemetry and status history.")
    telemetry.command("prune")(telemetry_prune)
    cli.app.command("telemetry-retention")(telemetry_retention)
    agents = cli.group("agents")
    agents.add_typer(trace_commands_app, name="traces")
    agents.command("monitor")(agents_monitor)
    cli.add_migration(
        "telemetry", 30, ensure=ensure_schema, verify=verify_schema, covers=("status",)
    )
