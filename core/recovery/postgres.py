# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backup and restore service-owned PostgreSQL databases."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .common import (
    RecoveryError,
    manifest_file,
    read_manifest,
    require_new_or_empty_directory,
    sha256_file,
    write_manifest,
)

SERVICE_SETS = (
    frozenset({"catalog", "gkb", "telemetry"}),
    frozenset({"catalog", "gkb", "telemetry", "agents", "tools"}),
)
SCHEMAS = {
    "catalog": "catalog",
    "telemetry": "telemetry",
    "agents": "geonemo_agents",
    "tools": "geonemo_tools",
}

POSTGRES_RESTORE_CONFIRMATION = "RESTORE GEONEMO POSTGRESQL"


@dataclass(frozen=True)
class PostgresTarget:
    """A named service database; its URL is never placed in an argument list.

    A service that owns tables in the public schema, rather than a schema of its own, lists
    them in ``tables``: they are the only relations a failed restore may drop.
    """

    name: str
    database_url: str
    tables: tuple[str, ...] = ()


RunCommand = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class _Connection:
    database: str
    host: str | None
    port: int | None
    user: str | None
    password: str | None


def _connection(database_url: str) -> _Connection:
    parsed = urlsplit(database_url)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.path.strip("/"):
        raise RecoveryError("PostgreSQL target must be a postgresql:// database URL")
    if parsed.query or parsed.fragment:
        raise RecoveryError("PostgreSQL recovery URLs may not contain query or fragment data")
    try:
        port = parsed.port
    except ValueError as exc:
        raise RecoveryError("PostgreSQL target has an invalid port") from exc
    return _Connection(
        database=unquote(parsed.path.lstrip("/")),
        host=parsed.hostname,
        port=port,
        user=unquote(parsed.username) if parsed.username else None,
        password=unquote(parsed.password) if parsed.password else None,
    )


def _connection_args(connection: _Connection) -> list[str]:
    args: list[str] = []
    if connection.host:
        args.extend(["--host", connection.host])
    if connection.port:
        args.extend(["--port", str(connection.port)])
    if connection.user:
        args.extend(["--username", connection.user])
    args.extend(["--dbname", connection.database])
    return args


def _environment(connection: _Connection) -> dict[str, str]:
    environment = os.environ.copy()
    if connection.password is not None:
        environment["PGPASSWORD"] = connection.password
    else:
        environment.pop("PGPASSWORD", None)
    return environment


def _service_object_count_query(service: str) -> str:
    """Detect initialized service state while ignoring extension-managed objects."""

    if service in SCHEMAS:
        return (
            f"SELECT count(*) FROM pg_catalog.pg_namespace n WHERE n.nspname = '{SCHEMAS[service]}'"
        )
    elif service == "gkb":
        predicate = "n.nspname = 'public' AND c.relname LIKE 'gkb\\_%' ESCAPE E'\\\\'"
    else:  # pragma: no cover - constructor validates target names
        raise RecoveryError(f"unknown PostgreSQL service target: {service}")
    return (
        "SELECT count(*) FROM pg_catalog.pg_class c "
        "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
        f"WHERE c.relkind IN ('r','p') AND {predicate}"
    )


def _service_cleanup_sql(target: PostgresTarget) -> str:
    """Drop only relations whose ownership boundary is defined by this service."""

    if target.name in SCHEMAS:
        return f'DROP SCHEMA IF EXISTS "{SCHEMAS[target.name]}" CASCADE;'
    if not target.tables:  # pragma: no cover - constructor validates table owners
        raise RecoveryError(f"unknown PostgreSQL service target: {target.name}")
    return "\n".join(f'DROP TABLE IF EXISTS public."{table}" CASCADE;' for table in target.tables)


class PostgresRecovery:
    """Create self-verifying custom-format dumps and restore them safely."""

    def __init__(
        self,
        targets: Sequence[PostgresTarget],
        *,
        runner: RunCommand = subprocess.run,
    ) -> None:
        names = {target.name for target in targets}
        if len(names) != len(targets) or frozenset(names) not in SERVICE_SETS:
            raise RecoveryError(
                "PostgreSQL recovery requires the complete three or five service set"
            )
        for target in targets:
            if target.name not in SCHEMAS and not target.tables:
                raise RecoveryError(f"PostgreSQL target {target.name} must list its tables")
        self.targets = tuple(targets)
        self._runner = runner

    def _run(self, command: list[str], connection: _Connection | None = None) -> str:
        try:
            completed = self._runner(
                command,
                check=True,
                capture_output=True,
                text=True,
                env=_environment(connection) if connection else os.environ.copy(),
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            # Do not reproduce command output: PostgreSQL diagnostics can contain
            # connection strings or other deployment-specific secrets.
            raise RecoveryError(f"PostgreSQL recovery command failed: {command[0]}") from exc
        return completed.stdout

    def backup(self, destination: Path) -> dict[str, Any]:
        require_new_or_empty_directory(destination)
        pg_dump_version = self._run(["pg_dump", "--version"]).strip()
        archives: list[dict[str, Any]] = []
        for target in self.targets:
            connection = _connection(target.database_url)
            archive = destination / f"{target.name}.dump"
            self._run(
                [
                    "pg_dump",
                    "--format=custom",
                    "--no-owner",
                    "--no-privileges",
                    "--file",
                    str(archive),
                    *_connection_args(connection),
                ],
                connection,
            )
            archive.chmod(0o600)
            listing = self._run(["pg_restore", "--list", str(archive)])
            entry_count = sum(
                1 for line in listing.splitlines() if line.strip() and not line.startswith(";")
            )
            archives.append(
                {
                    "service": target.name,
                    "database": connection.database,
                    "file": archive.name,
                    "bytes": archive.stat().st_size,
                    "sha256": sha256_file(archive),
                    "archive_entries": entry_count,
                }
            )
        manifest: dict[str, Any] = {
            "schema_version": "1.0",
            "kind": "geonemo-postgresql-backup",
            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "pg_dump_version": pg_dump_version,
            "database_count": len(archives),
            "archive_entry_count": sum(item["archive_entries"] for item in archives),
            "databases": archives,
        }
        write_manifest(destination / "manifest.json", manifest)
        return manifest

    def verify(self, source: Path) -> dict[str, Any]:
        manifest = read_manifest(source / "manifest.json", kind="geonemo-postgresql-backup")
        databases = manifest.get("databases")
        if (
            not isinstance(databases, list)
            or len(databases) not in {3, 5}
            or manifest.get("database_count") != len(databases)
        ):
            raise RecoveryError(
                "PostgreSQL backup must contain the complete three or five database archives"
            )
        verified_entries = 0
        verified_services: set[str] = set()
        for item in databases:
            if (
                not isinstance(item, dict)
                or item.get("service") not in SERVICE_SETS[1]
                or not isinstance(item.get("file"), str)
                or not isinstance(item.get("sha256"), str)
                or not isinstance(item.get("bytes"), int)
                or item["bytes"] < 0
                or not isinstance(item.get("archive_entries"), int)
                or item["archive_entries"] < 0
            ):
                raise RecoveryError("invalid PostgreSQL archive manifest entry")
            archive = manifest_file(source, item["file"])
            if (
                not archive.is_file()
                or archive.stat().st_size != item["bytes"]
                or sha256_file(archive) != item.get("sha256")
            ):
                raise RecoveryError(f"PostgreSQL archive checksum mismatch: {item['file']}")
            listing = self._run(["pg_restore", "--list", str(archive)])
            entry_count = sum(
                1 for line in listing.splitlines() if line.strip() and not line.startswith(";")
            )
            if entry_count != item.get("archive_entries"):
                raise RecoveryError(f"PostgreSQL archive entry mismatch: {item['file']}")
            verified_entries += entry_count
            verified_services.add(item["service"])
        if frozenset(verified_services) not in SERVICE_SETS or len(verified_services) != len(
            databases
        ):
            raise RecoveryError("PostgreSQL backup service list is incomplete")
        if manifest.get("archive_entry_count") != verified_entries:
            raise RecoveryError("PostgreSQL archive entry total does not match manifest")
        return {"verified_databases": len(databases), "verified_archive_entries": verified_entries}

    def restore(self, source: Path, *, confirmation: str) -> dict[str, Any]:
        if confirmation != POSTGRES_RESTORE_CONFIRMATION:
            raise RecoveryError(
                f"restore requires --confirmation '{POSTGRES_RESTORE_CONFIRMATION}'"
            )
        manifest = read_manifest(source / "manifest.json", kind="geonemo-postgresql-backup")
        self.verify(source)
        items = {item["service"]: item for item in manifest["databases"]}
        if set(items) != {target.name for target in self.targets}:
            raise RecoveryError("backup services do not match restore targets")

        connections = {target.name: _connection(target.database_url) for target in self.targets}
        by_name = {target.name: target for target in self.targets}
        for target in self.targets:
            connection = connections[target.name]
            output = self._run(
                [
                    "psql",
                    "--tuples-only",
                    "--no-align",
                    "--command",
                    _service_object_count_query(target.name),
                    *_connection_args(connection),
                ],
                connection,
            )
            try:
                table_count = int(output.strip())
            except ValueError as exc:
                raise RecoveryError(
                    "could not determine whether restore database is empty"
                ) from exc
            if table_count:
                raise RecoveryError(f"restore target is not empty: {target.name}")

        restored: list[str] = []
        try:
            for target in self.targets:
                connection = connections[target.name]
                archive = manifest_file(source, items[target.name]["file"])
                self._run(
                    [
                        "pg_restore",
                        "--exit-on-error",
                        "--single-transaction",
                        "--no-owner",
                        "--no-privileges",
                        *_connection_args(connection),
                        str(archive),
                    ],
                    connection,
                )
                restored.append(target.name)
        except RecoveryError as restore_error:
            cleanup_failures: list[str] = []
            for service in reversed(restored):
                connection = connections[service]
                try:
                    self._run(
                        [
                            "psql",
                            "--set",
                            "ON_ERROR_STOP=1",
                            "--single-transaction",
                            "--command",
                            _service_cleanup_sql(by_name[service]),
                            *_connection_args(connection),
                        ],
                        connection,
                    )
                except RecoveryError:
                    cleanup_failures.append(service)
            if cleanup_failures:
                raise RecoveryError(
                    "PostgreSQL restore failed and rollback was incomplete for: "
                    + ", ".join(cleanup_failures)
                ) from restore_error
            raise RecoveryError(
                "PostgreSQL restore failed; completed targets were rolled back"
            ) from restore_error
        return {"restored_databases": restored, "source_created_at": manifest["created_at"]}
