# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admin commands of the reference orchestration's agent service.

The agent service part registers these with the admin CLI (``geonemo-services agents``).
"""

from __future__ import annotations

import json
from typing import Annotated

import typer


def _runtime():
    """A runtime for the command, built like the admin CLI's (core's router extension)."""
    from geonemo.core import parts

    return parts.command_runtime()


def _settings():
    from geonemo.core import parts

    return parts.command_settings()


def _emit(value: object) -> None:
    typer.echo(json.dumps(value, sort_keys=True, indent=2, default=str))


def cutover_direct_inference(
    confirm_stop_legacy: Annotated[
        bool, typer.Option(help="Confirm stopping legacy deployments.")
    ] = False,
) -> None:
    """Host-local cutover preparation; preserve definitions, histories, and volumes."""
    from .models import DeploymentStatus

    if not confirm_stop_legacy:
        raise typer.BadParameter("requires --confirm-stop-legacy")
    runtime = _runtime()
    try:
        if runtime.agent_store is None:
            raise RuntimeError("agent store is unavailable")
        rows = []
        offset = 0
        while True:
            page, total = runtime.agent_store.list_all_deployments(limit=500, offset=offset)
            rows.extend(page)
            offset += len(page)
            if not page or offset >= total:
                break
        stopped = []
        for row in rows:
            if (not row.owner_id or not row.inference_binding) and row.status not in {
                DeploymentStatus.STOPPED,
                DeploymentStatus.EXPIRED,
                DeploymentStatus.STOPPING,
            }:
                runtime.agent_store.update_deployment(row.id, status=DeploymentStatus.STOPPING)
                stopped.append(row.id)
        _emit(
            {
                "stop_requested": stopped,
                "next": (
                    "run the controller to drain legacy deployments; "
                    "select a private connection and exact model to relaunch"
                ),
            }
        )
    finally:
        runtime.close()


def agents_controller(
    once: Annotated[bool, typer.Option(help="Process at most one deployment and run.")] = False,
) -> None:
    """Project desired agent state into the private headless Platform plane."""
    from geonemo.core.heartbeats import start_component_heartbeat

    from .controller import AgentController

    runtime = _runtime()
    heartbeat = start_component_heartbeat(runtime, "agent-controller")
    try:
        if runtime.agent_store is None or runtime.agent_platform is None:
            raise RuntimeError("agent hosting is unavailable")
        import signal
        import threading

        from .store import AgentConflictError

        shutdown = threading.Event()
        previous_handlers = {}
        if not once:
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
                previous_handlers[signum] = signal.signal(signum, lambda *_: shutdown.set())
        try:
            controller = AgentController(
                runtime.agent_store,
                runtime.agent_platform,
                execution=runtime.agent_execution,
                wakes=runtime.agent_wakes,
            )
            if once:
                with runtime.agent_store.coordinator():
                    runtime.agent_platform.prepare_runtime()
                    _emit(controller.process_once())
            else:
                while not shutdown.is_set():
                    try:
                        controller.run_forever(
                            poll_seconds=runtime.settings.agent_controller_poll_seconds,
                            max_concurrent_runs=runtime.settings.agent_max_concurrent_runs,
                            platform_factory=runtime.agent_platform_factory,
                            stop_event=shutdown,
                            prepare_runtime=runtime.agent_platform.prepare_runtime,
                        )
                        break
                    except AgentConflictError:
                        # A staged generation remains a standby until the old
                        # coordinator hands off; it never prepares or recovers early.
                        shutdown.wait(runtime.settings.agent_controller_poll_seconds)
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)

    finally:
        heartbeat.close()
        runtime.close()


def purge_legacy_workflows(
    confirmation: Annotated[
        str | None,
        typer.Option(
            "--confirmation",
            help="Delete the records only when this exactly matches the confirmation phrase.",
        ),
    ] = None,
) -> None:
    """Count, or with --confirmation delete, the retired collection workflows' records.

    Host-local administration with the agents migration role. Deleting drops the legacy
    tables, so a release from before their removal can no longer attach agent hosting.
    """
    import psycopg
    from psycopg.rows import dict_row

    from .legacy_workflows import purge_legacy_workflows as purge

    dsn = _settings().resolve_agents_migration_database_url()
    try:
        with psycopg.connect(dsn, row_factory=dict_row) as connection:
            result = purge(connection, confirmation=confirmation)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--confirmation") from exc
    _emit(result)


def ensure_schema(settings) -> None:
    from .postgres_store import PostgresAgentStore

    PostgresAgentStore(settings.resolve_agents_migration_database_url()).ensure_schema()


def apply_online_schema(settings) -> None:
    from .postgres_store import PostgresAgentStore

    agents = PostgresAgentStore(settings.resolve_agents_migration_database_url())
    with agents._connect() as connection:
        from .schema import apply_agent_schema

        apply_agent_schema(connection, online=True)
    # Version 11 adds the trace fields after the generic execution baseline.
    # Its baseline preflight runs before DDL; verify the new fields afterward.
    agents.verify_schema()


def register_cli(cli) -> None:
    group = cli.group("agents", help="Operate persistent native agent hosting.")
    group.command("cutover-direct-inference")(cutover_direct_inference)
    group.command("controller")(agents_controller)
    group.command("purge-legacy-workflows")(purge_legacy_workflows)
    cli.add_migration(
        "agents", 40, ensure=ensure_schema, apply_online=apply_online_schema, covers=("access",)
    )
