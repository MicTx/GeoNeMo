# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Knowledge's host-local admin commands: the GKB, retrieval and collection layers.

Core's admin CLI calls ``register_cli`` through the part registry (decision P131). The
commands, their options and their order in the CLI are the same as when core defined
them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from geonemo.core.config import get_settings
from geonemo.core.runtime import ServiceRuntime


def _runtime() -> ServiceRuntime:
    return ServiceRuntime.from_environment()


def _require_gkb_enabled(runtime: ServiceRuntime) -> None:
    if not runtime.settings.gkb_enabled:
        raise RuntimeError("GKB is disabled by configuration")


def _emit(value: object) -> None:
    typer.echo(json.dumps(value, sort_keys=True, indent=2, default=str))


def _gkb_catalog(settings):
    from .gkb.catalog import PostgresArtifactCatalog

    return PostgresArtifactCatalog(settings.resolve_gkb_migration_database_url())


def _spatial_catalog(settings):
    from .spatial_catalog.postgres import PostgresSpatialCatalog

    return PostgresSpatialCatalog(
        settings.resolve_catalog_migration_database_url(), collection=settings.catalog_collection
    )


def database_migrate_layers() -> None:
    """Host-local installation of generic collection/ontology registry tables."""
    from .collection_layers.registry import PostgresLayerRegistry

    settings = get_settings()
    PostgresLayerRegistry(settings.resolve_catalog_migration_database_url()).migrate()
    _emit({"applied": ["collection-layers"], "mode": "administration"})


def database_migrate_retrieval() -> None:
    """Host-local installation of the shared retrieval registry, as the tools migrator.

    The runtime role cannot create schemas; default privileges give it access to the
    tables this creates. The command is idempotent.
    """
    from .embedding_retrieval.registry import PostgresRegistry

    settings = get_settings()
    PostgresRegistry(settings.resolve_tools_migration_database_url()).migrate()
    _emit({"applied": ["retrieval-registry"], "mode": "administration"})


def reconcile_layer_dependencies(
    user_id: Annotated[str, typer.Option(help="Read sources as this collection owner.")],
    after: str = "",
    limit: Annotated[int, typer.Option(min=1, max=100)] = 100,
) -> None:
    """Host-local bounded reconciliation; no remote administration route."""
    from geonemo.core.access.security import Principal
    from geonemo.core.runtime import ServiceRuntime

    runtime = ServiceRuntime.from_environment()
    try:
        if runtime.layer_service is None:
            raise typer.BadParameter("collection layers are not enabled")
        principal = Principal(user_id, frozenset({"services:read"}))
        rows, cursor = runtime.layer_service.derived_outputs.reconcile(
            principal, after=after, limit=limit
        )
        _emit(
            {
                "items": [{"id": row.id, "state": row.state, "reason": row.reason} for row in rows],
                "next_cursor": cursor,
            }
        )
    finally:
        runtime.close()


def gkb_worker(
    once: Annotated[bool, typer.Option(help="Process one batch and exit.")] = False,
    batch_size: Annotated[int, typer.Option(min=1, max=500)] = 20,
    poll_seconds: Annotated[float, typer.Option(min=0.1)] = 2.0,
) -> None:
    """Run the durable canonical-artifact projection worker."""
    from geonemo.core.heartbeats import cooperative_shutdown, start_component_heartbeat

    from .gkb.maintenance import build_projection_worker

    runtime = _runtime()
    try:
        _require_gkb_enabled(runtime)
    except Exception:
        runtime.close()
        raise
    heartbeat = start_component_heartbeat(runtime, "gkb-projection-worker")
    try:
        worker = build_projection_worker(runtime)
        with cooperative_shutdown() as stop:
            while not stop.is_set():
                completed, failed = worker.run_once(limit=batch_size)
                if completed or failed or once:
                    _emit({"completed": completed, "failed": failed})
                if once:
                    return
                stop.wait(poll_seconds)
    finally:
        heartbeat.close()
        runtime.close()


def gkb_maintenance(
    once: Annotated[bool, typer.Option(help="Run one cycle and exit.")] = False,
    backup_closed: Annotated[
        bool,
        typer.Option("--backup-closed", help="Back up verified compacted days."),
    ] = False,
    backup_open: Annotated[
        bool,
        typer.Option("--backup-open", help="Back up incremental open-day segments."),
    ] = False,
    poll_seconds: Annotated[float, typer.Option(min=0.0)] = 0.0,
) -> None:
    """Reconcile, compact, and summarize canonical GKB state."""
    from geonemo.core.heartbeats import cooperative_shutdown, start_component_heartbeat

    from .gkb.maintenance import run_backup_cycle, run_maintenance_cycle

    runtime = _runtime()
    try:
        _require_gkb_enabled(runtime)
    except Exception:
        runtime.close()
        raise
    heartbeat = start_component_heartbeat(runtime, "gkb-maintenance")
    try:
        with cooperative_shutdown() as stop:
            while not stop.is_set():
                if backup_closed or backup_open:
                    result = run_backup_cycle(
                        runtime,
                        backup_closed=backup_closed,
                        backup_open=backup_open,
                    )
                else:
                    result = run_maintenance_cycle(runtime)
                _emit(result)
                if once:
                    return
                interval = poll_seconds or runtime.settings.gkb_backup_interval_minutes * 60
                stop.wait(interval)
    finally:
        heartbeat.close()
        runtime.close()


def gkb_reconcile(
    rebuild_empty_catalog: Annotated[
        bool,
        typer.Option(
            "--rebuild-empty-catalog",
            help="Require an empty projection DB and rebuild it from canonical bytes.",
        ),
    ] = False,
) -> None:
    """Reconcile durable canonical artifacts with rebuildable projections."""
    from .gkb.compaction import (
        rebuild_catalog_from_filesystem,
        reconcile_loose_orphans,
    )

    runtime = _runtime()
    try:
        _require_gkb_enabled(runtime)
        if runtime.artifact_catalog is None:
            raise RuntimeError("GKB projection database is unavailable")
        if runtime.writer_lease is None:
            raise RuntimeError("GKB writer-set lease is unavailable")
        with runtime.writer_lease.write_access():
            if rebuild_empty_catalog:
                registered, duplicates = rebuild_catalog_from_filesystem(
                    runtime.repository,
                    runtime.artifact_catalog,
                    require_empty=True,
                )
                _emit({"registered": registered, "duplicates": duplicates})
            else:
                recovered, failed = reconcile_loose_orphans(
                    runtime.repository,
                    runtime.artifact_catalog,
                )
                _emit({"recovered": recovered, "failed": failed})
    finally:
        runtime.close()


def gkb_reset(
    confirmation: Annotated[
        str,
        typer.Option(
            "--confirmation",
            help="Must exactly match the destructive confirmation phrase.",
        ),
    ],
) -> None:
    """Delete only initialized GKB filesystem and projection state."""
    from .gkb.reset import reset_gkb
    from .gkb.writer_lease import FilesystemWriterSetLease

    settings = get_settings()
    writer_lease = FilesystemWriterSetLease(
        settings.gkb_root,
        writer_set_id=settings.gkb_writer_set_id,
        ttl_seconds=settings.gkb_writer_lease_ttl_seconds,
        refresh_seconds=settings.gkb_writer_lease_refresh_seconds,
    )
    result = reset_gkb(
        settings.gkb_root,
        settings.resolve_gkb_database_url(),
        confirmation=confirmation,
        writer_access=writer_lease.write_access,
    )
    _emit(result.__dict__)


def gkb_backup_day(
    project_id: Annotated[str, typer.Option(help="Project namespace.")],
    day: Annotated[str, typer.Option(help="UTC day in YYYY-MM-DD format.")],
    latest_sequence: Annotated[int, typer.Option(min=0)],
) -> None:
    """Back up one verified compacted day to configured object storage."""
    from .gkb.backup import build_knowledge_backup

    try:
        parsed_day = date.fromisoformat(day)
    except ValueError as exc:
        raise typer.BadParameter("must use YYYY-MM-DD", param_hint="--day") from exc
    runtime = _runtime()
    try:
        _require_gkb_enabled(runtime)
        if runtime.writer_lease is None:
            raise RuntimeError("GKB writer-set lease is unavailable")
        with runtime.writer_lease.write_access():
            result = build_knowledge_backup(runtime.settings).backup_closed_day(
                runtime.repository,
                project_id=project_id,
                day=parsed_day,
                latest_sequence=latest_sequence,
            )
        _emit(result.__dict__)
    finally:
        runtime.close()


def gkb_restore(
    target: Annotated[Path, typer.Argument(help="New or empty restore root.")],
    snapshot: Annotated[str | None, typer.Option(help="Pinned snapshot identifier.")] = None,
) -> None:
    """Restore and verify a snapshot into a new or empty local root."""
    from .gkb.backup import build_knowledge_backup

    settings = get_settings()
    repository = build_knowledge_backup(settings).restore(target, snapshot=snapshot)
    _emit(
        {
            "root": str(repository.root),
            "artifacts": sum(1 for _ in repository.iter_artifacts()),
            "catalog_rebuild": "required",
        }
    )


def gkb_export(
    output: Annotated[Path, typer.Argument(help="Destination directory.")],
    project_id: Annotated[str | None, typer.Option(help="Optional project scope.")] = None,
) -> None:
    """Export canonical Markdown without a database dependency."""
    from .gkb.export import export_directory

    runtime = _runtime()
    try:
        count = export_directory(runtime.repository, output, project_id=project_id)
        _emit({"exported": count, "output": str(output)})
    finally:
        runtime.close()


def register_gkb_cli(cli) -> None:
    """The ``gkb`` group, the GKB and catalog schemas and the GKB's recovery tables."""
    from .gkb.recovery import RECOVERY_TABLES

    gkb = cli.group("gkb", help="Operate the canonical GKB.", order=10)
    gkb.command("worker")(gkb_worker)
    gkb.command("maintenance")(gkb_maintenance)
    gkb.command("reconcile")(gkb_reconcile)
    gkb.command("reset")(gkb_reset)
    gkb.command("backup-day")(gkb_backup_day)
    gkb.command("restore")(gkb_restore)
    gkb.command("export")(gkb_export)
    cli.add_migration(
        "gkb",
        10,
        ensure=lambda settings: _gkb_catalog(settings).ensure_schema(),
        verify=lambda settings: _gkb_catalog(settings).verify_schema(),
    )
    cli.add_migration(
        "catalog",
        20,
        ensure=lambda settings: _spatial_catalog(settings).ensure_schema(),
        verify=lambda settings: _spatial_catalog(settings).verify_schema(),
    )
    cli.add_recovery_target(
        10, "catalog", lambda settings: settings.resolve_catalog_migration_database_url()
    )
    cli.add_recovery_target(
        20,
        "gkb",
        lambda settings: settings.resolve_gkb_migration_database_url(),
        tables=RECOVERY_TABLES,
    )


def register_database_cli(cli) -> None:
    """Collection-layer commands in core's ``database`` group, after ``migrate``."""
    database = cli.group("database")
    database.command("migrate-layers")(database_migrate_layers)
    database.command("migrate-retrieval")(database_migrate_retrieval)
    database.command("reconcile-layer-dependencies")(reconcile_layer_dependencies)


def register_retrieval_cli(cli) -> None:
    from .embedding_retrieval.commands import app as retrieval_app

    cli.add_group(retrieval_app, "retrieval", order=30)
