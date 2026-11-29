# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local service administration commands.

No destructive operation is exposed through HTTP. Commands that erase or
restore state require explicit local arguments and the guards in the underlying
GKB implementation.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

from .config import get_settings
from .parts import load_parts
from .runtime import ServiceRuntime

app = typer.Typer(
    no_args_is_help=True,
    help="Operate GeoNeMo Services.",
    pretty_exceptions_show_locals=False,
)


@dataclass(frozen=True)
class Migration:
    """A service-owned schema that ``database migrate`` applies or verifies."""

    name: str
    order: int
    ensure: Callable[[Any], None]
    verify: Callable[[Any], None] | None = None
    apply_online: Callable[[Any], None] | None = None
    # Core's tables (core_schema.py) that this schema's program also creates and verifies.
    covers: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecoveryTarget:
    """A database that ``database backup`` dumps and ``database restore`` restores."""

    order: int
    name: str
    database_url: Callable[[Any], str]
    # Tables in the public schema that the database's owner lists (PostgresTarget.tables).
    tables: tuple[str, ...] = ()


# Groups a part creates without an order follow the ordered ones, in creation order.
_UNORDERED = 1_000


class PartCli:
    """What a part's CLI hook receives: the admin app, shared groups and migrations."""

    def __init__(self, application: typer.Typer) -> None:
        self.app = application
        self.migrations: list[Migration] = []
        self.recovery_targets: list[RecoveryTarget] = []
        self._groups: dict[str, typer.Typer] = {}
        self._orders: dict[str, int] = {}

    def group(
        self,
        name: str,
        *,
        help: str | None = None,  # noqa: A002
        order: int | None = None,
    ) -> typer.Typer:
        """The command group ``name``, created on first use; parts may share a group.

        ``order`` places the group among the CLI's groups (decision P131).
        """
        group = self._groups.get(name)
        if group is None:
            group = typer.Typer(no_args_is_help=True, help=help)
            self.add_group(group, name, order=order)
        elif help and not group.info.help:
            group.info.help = help
        return group

    def add_group(self, group: typer.Typer, name: str, *, order: int | None = None) -> None:
        """Add the Typer app ``group`` as the command group ``name``, at ``order``."""
        self.app.add_typer(group, name=name)
        self._groups[name] = group
        self._orders[name] = _UNORDERED if order is None else order
        self.app.registered_groups.sort(key=lambda info: self._orders.get(info.name, _UNORDERED))

    def add_recovery_target(
        self,
        order: int,
        name: str,
        database_url: Callable[[Any], str],
        *,
        tables: tuple[str, ...] = (),
    ) -> None:
        """Back up and restore a service database, at ``order`` among the databases."""
        self.recovery_targets.append(RecoveryTarget(order, name, database_url, tuple(tables)))

    def add_migration(
        self,
        name: str,
        order: int,
        *,
        covers: tuple[str, ...] = (),
        **steps: Callable[[Any], None],
    ) -> None:
        self.migrations.append(Migration(name, order, covers=covers, **steps))


_CLI = PartCli(app)
database_app = _CLI.group("database", help="Manage service-owned schemas.", order=20)
access_app = _CLI.group("access", help="Host-local access administration.", order=40)
parts_app = _CLI.group("parts", help="Check the deployment's parts list.", order=50)


@parts_app.command("check")
def parts_check(
    file: Annotated[
        str | None,
        typer.Option(
            "--file",
            help="The deployment's parts list, or - for standard input (default: the one "
            "this image loads).",
        ),
    ] = None,
) -> None:
    """Refuse a parts list whose parts or providers this installation does not have.

    The deploy script runs this in the image it deploys, with the deployment's list on
    standard input, before it changes anything (decision P138).
    """
    import os
    import sys

    import yaml

    from . import parts

    path = file or parts.parts_list_file()
    if path is None:
        raise typer.BadParameter("no parts list: set GEONEMO_PARTS_FILE or pass --file")
    try:
        content = sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
        listed = parts.parse_parts_list(yaml.safe_load(content))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--file") from exc
    problems = []
    # An image loads the list it was built with: the deployment's must be that list.
    loaded = os.environ.get(parts.PARTS_FILE_ENV)
    if file is not None and loaded and content != Path(loaded).read_bytes():
        problems.append(f"this installation loads {loaded}, which differs from {file}")
    for part in listed.parts:
        try:
            parts.load_parts((part.module,))
        except Exception as exc:  # noqa: BLE001 - report every part that does not load
            problems.append(f"part {part.name!r} ({part.module}) is not installed: {exc}")
    if not problems:
        # Core's agent orchestration port is the workload check a part registers (P30).
        registry = parts.load_parts(tuple(part.module for part in listed.parts))
        orchestration = listed.providers["agent_orchestration"]
        if (orchestration == "none") == bool(registry.workload_checks):
            problems.append(
                f"providers.agent_orchestration is {orchestration}, but the listed parts "
                + ("include" if registry.workload_checks else "do not include")
                + " an agent orchestration"
            )
    _emit(
        {
            "parts": [part.name for part in listed.parts],
            "providers": dict(listed.providers),
            "problems": problems,
        }
    )
    if problems:
        raise typer.Exit(1)


@access_app.command("issue-deployment-check")
def issue_deployment_check(
    publication: Annotated[
        bool, typer.Option(help="Grant the report canary publication scope.")
    ] = False,
    lifetime_seconds: Annotated[int, typer.Option(min=60, max=3600)] = 3600,
) -> None:
    """Show short-lived API/MCP check credentials once; capture output privately."""
    from .access.security import AccessService
    from .access.store import PostgresAccessStore

    settings = get_settings()
    service = AccessService(settings, PostgresAccessStore(settings.resolve_access_database_url()))
    _emit(service.deployment_check_credentials(publication=publication, lifetime=lifetime_seconds))


def _access_service():
    from .access.security import AccessService
    from .access.store import PostgresAccessStore

    settings = get_settings()
    return AccessService(settings, PostgresAccessStore(settings.resolve_access_database_url()))


@access_app.command("issue-service-token")
def issue_service_token(
    name: Annotated[str, typer.Option(help="Name of the service that will use the token.")],
    lifetime_days: Annotated[int, typer.Option(min=1, max=3650)] = 365,
) -> None:
    """Show a read-only service credential once; capture output privately.

    The credential has only the services:read scope and is refused for any request that
    is not a GET. Issuing a name again replaces its earlier token. Issuing also deletes
    the service credentials that expired at least an hour ago.
    """
    try:
        result = _access_service().issue_service_token(name, lifetime=lifetime_days * 86400)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--name") from exc
    _emit(result)


@access_app.command("revoke-service-token")
def revoke_service_token(
    name: Annotated[str, typer.Option(help="Name the token was issued under.")],
) -> None:
    """Revoke a service credential by name."""
    try:
        result = _access_service().revoke_service_token(name)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--name") from exc
    _emit(result)


@access_app.command("prune-expired")
def prune_expired_access_records(
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Stop after this many records; by default, when none remain."),
    ] = None,
) -> None:
    """Delete every access record that expired at least an hour ago.

    Sign-in and issue-deployment-check already do this, 500 records at a time; this
    command repeats that until none remain, to drain a backlog. It removes expired
    sign-in flows, OAuth requests and codes, sessions, refresh credentials and
    credentials. Expired personal tokens are kept for 30 days, and service credentials
    are left to issue-service-token. The output's ``remaining`` is false when nothing is
    left; with --limit it may be true, and the command can be run again.
    """
    from .access.security import EXPIRED_PRUNE_LIMIT

    service = _access_service()
    pruned, batch = 0, EXPIRED_PRUNE_LIMIT
    while batch and (limit is None or pruned < limit):
        size = EXPIRED_PRUNE_LIMIT if limit is None else min(EXPIRED_PRUNE_LIMIT, limit - pruned)
        batch = service.prune_expired(limit=size)
        pruned += batch
    _emit({"pruned": pruned, "remaining": bool(batch)})


def _runtime() -> ServiceRuntime:
    return ServiceRuntime.from_environment()


def _require_gkb_enabled(runtime: ServiceRuntime) -> None:
    if not runtime.settings.gkb_enabled:
        raise RuntimeError("GKB is disabled by configuration")


def _emit(value: object) -> None:
    typer.echo(json.dumps(value, sort_keys=True, indent=2, default=str))


@app.command("api")
def api(
    host: Annotated[str | None, typer.Option(help="Bind host override.")] = None,
    port: Annotated[int | None, typer.Option(min=1, max=65535)] = None,
    reload: Annotated[bool, typer.Option(help="Reload for local development only.")] = False,
    role: Annotated[
        str | None,
        typer.Option(
            help="Serve one API service: toolkit, agent-service or monitoring (default: all, "
            "or GEONEMO_API_ROLE)."
        ),
    ] = None,
) -> None:
    """Run the versioned private services API."""
    import os

    import uvicorn

    from .parts import API_SERVICES

    if role is not None:
        if role not in ("all", *API_SERVICES):
            raise typer.BadParameter(f"unknown API role: {role}", param_hint="--role")
        # The app module reads the role from the settings when uvicorn imports it.
        os.environ["GEONEMO_API_ROLE"] = role
        get_settings.cache_clear()
    settings = get_settings()
    uvicorn.run(
        "geonemo.core.api.app:app",
        host=host or settings.host,
        port=port or settings.port,
        reload=reload,
        log_level=settings.log_level.lower(),
        access_log=False,  # OIDC authorization codes must not enter URL access logs.
    )


@app.command("openapi")
def openapi(
    output: Annotated[Path, typer.Option("--output", "-o", help="Output JSON path.")],
) -> None:
    """Write the deterministic OpenAPI v1 document used by compatibility CI."""
    from .api.app import create_app

    document = create_app().openapi()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    typer.echo(str(output))


@database_app.command("migrate")
def database_migrate(
    online: Annotated[
        bool, typer.Option(help="Verify the installed live-compatible baseline.")
    ] = False,
) -> None:
    """Apply idempotent service-owned schemas to already provisioned databases."""
    settings = get_settings()
    migrations = sorted(_CLI.migrations, key=lambda migration: migration.order)
    core = _core_schema()
    covered = {table for migration in migrations for table in migration.covers}
    if online:
        # Legacy programs recreate constraints and indexes. Never run them against
        # serving writers. The first online baseline is the already installed schema:
        # verify every schema before any part applies additive online DDL. A part whose
        # program also creates core's tables verifies them itself.
        if "status" not in covered:
            core.verify_status_schema(settings)
        if "access" not in covered:
            core.verify_access_schema(settings)
        # The access records' own login only gains privileges, so it is safe online (P217).
        core.grant_access_login(settings)
        for migration in migrations:
            if migration.verify is not None:
                migration.verify(settings)
        for migration in migrations:
            if migration.apply_online is not None:
                migration.apply_online(settings)
    else:
        # Core's own tables first, so a deployment without the parts that also create
        # them still has its access records and status history.
        core.ensure_status_schema(settings)
        core.ensure_access_schema(settings)
        for migration in migrations:
            migration.ensure(settings)
    # The catalog event feed's index, after the catalog program created the outbox. It is
    # built concurrently, so it is safe online too (decision P90).
    core.ensure_event_feed_index(settings)
    applied = [migration.name for migration in migrations]
    _emit(
        {
            "applied": applied,
            "core_tables": ["status", "access", "events"],
            "mode": "online" if online else "administration",
        }
    )


def _core_schema():
    from . import core_schema

    return core_schema


def _postgres_recovery():
    from .recovery.postgres import PostgresRecovery, PostgresTarget

    settings = get_settings()
    # Knowledge and tools register their databases; core owns the access records and
    # status history, in the agents and telemetry databases (decisions P45, P47, P131).
    targets = sorted(_CLI.recovery_targets, key=lambda target: target.order)
    return PostgresRecovery(
        [
            PostgresTarget(target.name, target.database_url(settings), tables=target.tables)
            for target in targets
        ]
    )


def database_backup(
    destination: Annotated[Path, typer.Argument(help="New or empty backup directory.")],
) -> None:
    """Dump all service-owned databases and write a verified manifest."""
    _emit(_postgres_recovery().backup(destination))


def database_verify_backup(
    source: Annotated[Path, typer.Argument(help="Backup directory to verify.")],
) -> None:
    """Verify PostgreSQL archive checksums and archive entry counts."""
    _emit(_postgres_recovery().verify(source))


def database_restore(
    source: Annotated[Path, typer.Argument(help="Verified backup directory.")],
    confirmation: Annotated[
        str,
        typer.Option("--confirmation", help="Required destructive confirmation phrase."),
    ],
) -> None:
    """Restore all service databases, requiring every destination to be empty."""
    _emit(_postgres_recovery().restore(source, confirmation=confirmation))


@app.command("health-monitor")
def health_monitor(
    once: Annotated[bool, typer.Option(help="Observe one cycle and exit.")] = False,
    poll_seconds: Annotated[
        float,
        typer.Option(min=0.0, help="Cycle interval; 0 uses configured status interval."),
    ] = 0.0,
) -> None:
    """Run declarative probes and persist health history."""
    from .heartbeats import start_component_heartbeat
    from .monitor import run_monitor_cycle

    runtime = _runtime()
    heartbeat = start_component_heartbeat(runtime, "health-monitor")
    try:
        while True:
            _emit(run_monitor_cycle(runtime))
            if once:
                return
            time.sleep(poll_seconds or runtime.settings.status_poll_interval_seconds)
    finally:
        heartbeat.close()
        runtime.close()


# Core's access records and status history, between knowledge's and tools' databases.
_CLI.add_recovery_target(
    30, "telemetry", lambda settings: settings.resolve_telemetry_migration_database_url()
)
_CLI.add_recovery_target(
    40, "agents", lambda settings: settings.resolve_agents_migration_database_url()
)
_registry = load_parts()
for _hook in _registry.cli_hooks:
    _hook(_CLI)
# After the toolkit's database commands, as before core stopped defining them (P131).
database_app.command("backup")(database_backup)
database_app.command("verify-backup")(database_verify_backup)
database_app.command("restore")(database_restore)


if __name__ == "__main__":
    app()
