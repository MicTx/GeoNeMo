# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from geonemo.core.recovery.common import RecoveryError
from geonemo.core.recovery.postgres import (
    POSTGRES_RESTORE_CONFIRMATION,
    PostgresRecovery,
    PostgresTarget,
)
from geonemo.knowledge.gkb.recovery import RECOVERY_TABLES


class FakeRunner:
    def __init__(
        self,
        *,
        table_count: int = 0,
        fail_restore_database: str | None = None,
        fail_cleanup_database: str | None = None,
    ) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self.table_count = table_count
        self.fail_restore_database = fail_restore_database
        self.fail_cleanup_database = fail_cleanup_database

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), dict(kwargs["env"])))
        if command[:2] == ["pg_dump", "--version"]:
            output = "pg_dump (PostgreSQL) 17.2\n"
        elif command[0] == "pg_dump":
            output_path = Path(command[command.index("--file") + 1])
            output_path.write_bytes((command[-1] + "-archive").encode())
            output = ""
        elif command[:2] == ["pg_restore", "--list"]:
            output = (
                "; archive header\n"
                "1; 0 0 TABLE public records owner\n"
                "2; 0 0 INDEX public idx owner\n"
            )
        elif command[0] == "psql":
            database = command[command.index("--dbname") + 1]
            cleanup = "--single-transaction" in command
            if cleanup and database == self.fail_cleanup_database:
                raise subprocess.CalledProcessError(1, command)
            output = "" if cleanup else f"{self.table_count}\n"
        elif command[0] == "pg_restore":
            database = command[command.index("--dbname") + 1]
            if "--clean" not in command and database == self.fail_restore_database:
                raise subprocess.CalledProcessError(1, command)
            output = ""
        else:  # pragma: no cover - ensures fixtures model every subprocess
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")


def targets() -> list[PostgresTarget]:
    return [
        PostgresTarget("catalog", "postgresql://catalog:cat-secret@db:5432/catalog_db"),
        PostgresTarget("gkb", "postgresql://gkb:gkb-secret@db:5432/gkb_db", tables=RECOVERY_TABLES),
        PostgresTarget("telemetry", "postgresql://telemetry:tel-secret@db:5432/tel_db"),
    ]


def test_backup_writes_versioned_manifest_with_counts_and_checksums(tmp_path: Path) -> None:
    runner = FakeRunner()
    recovery = PostgresRecovery(targets(), runner=runner)

    manifest = recovery.backup(tmp_path / "backup")

    assert manifest["pg_dump_version"] == "pg_dump (PostgreSQL) 17.2"
    assert manifest["database_count"] == 3
    assert manifest["archive_entry_count"] == 6
    assert all(item["bytes"] > 0 and len(item["sha256"]) == 64 for item in manifest["databases"])
    persisted = json.loads((tmp_path / "backup" / "manifest.json").read_text())
    assert persisted == manifest
    assert (tmp_path / "backup").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "backup" / "manifest.json").stat().st_mode & 0o777 == 0o600
    assert all(
        (tmp_path / "backup" / item["file"]).stat().st_mode & 0o777 == 0o600
        for item in manifest["databases"]
    )

    commands = [argument for call, _ in runner.calls for argument in call]
    assert not any("secret" in argument for argument in commands)
    dump_envs = [env for call, env in runner.calls if call[0] == "pg_dump" and "--file" in call]
    assert [env["PGPASSWORD"] for env in dump_envs] == [
        "cat-secret",
        "gkb-secret",
        "tel-secret",
    ]


def test_verify_detects_archive_changes(tmp_path: Path) -> None:
    recovery = PostgresRecovery(targets(), runner=FakeRunner())
    destination = tmp_path / "backup"
    recovery.backup(destination)
    (destination / "gkb.dump").write_bytes(b"tampered")

    with pytest.raises(RecoveryError, match="checksum mismatch"):
        recovery.verify(destination)


def test_restore_requires_confirmation_and_empty_databases(tmp_path: Path) -> None:
    backup = tmp_path / "backup"
    PostgresRecovery(targets(), runner=FakeRunner()).backup(backup)

    recovery = PostgresRecovery(targets(), runner=FakeRunner())
    with pytest.raises(RecoveryError, match="requires --confirmation"):
        recovery.restore(backup, confirmation="yes")

    with pytest.raises(RecoveryError, match="not empty: catalog"):
        PostgresRecovery(targets(), runner=FakeRunner(table_count=1)).restore(
            backup, confirmation=POSTGRES_RESTORE_CONFIRMATION
        )


def test_restore_uses_pg_restore_without_credentials_in_arguments(tmp_path: Path) -> None:
    backup = tmp_path / "backup"
    PostgresRecovery(targets(), runner=FakeRunner()).backup(backup)
    runner = FakeRunner()

    result = PostgresRecovery(targets(), runner=runner).restore(
        backup, confirmation=POSTGRES_RESTORE_CONFIRMATION
    )

    assert result["restored_databases"] == ["catalog", "gkb", "telemetry"]
    restore_calls = [
        call for call, _ in runner.calls if call[0] == "pg_restore" and "--list" not in call
    ]
    assert len(restore_calls) == 3
    assert not any("secret" in argument for call in restore_calls for argument in call)
    preflight_queries = [
        call[call.index("--command") + 1] for call, _ in runner.calls if call[0] == "psql"
    ]
    assert "n.nspname = 'catalog'" in preflight_queries[0]
    assert "c.relname LIKE 'gkb\\_%'" in preflight_queries[1]
    assert "n.nspname = 'telemetry'" in preflight_queries[2]
    assert all("spatial_ref_sys" not in query for query in preflight_queries)


def test_restore_rolls_back_completed_databases_after_later_failure(tmp_path: Path) -> None:
    backup = tmp_path / "backup"
    PostgresRecovery(targets(), runner=FakeRunner()).backup(backup)
    runner = FakeRunner(fail_restore_database="gkb_db")

    with pytest.raises(RecoveryError, match="completed targets were rolled back"):
        PostgresRecovery(targets(), runner=runner).restore(
            backup, confirmation=POSTGRES_RESTORE_CONFIRMATION
        )

    restore_calls = [
        call for call, _ in runner.calls if call[0] == "pg_restore" and "--list" not in call
    ]
    assert "--single-transaction" in restore_calls[0]
    assert all("--clean" not in call for call in restore_calls)
    cleanup_calls = [
        call for call, _ in runner.calls if call[0] == "psql" and "--single-transaction" in call
    ]
    assert len(cleanup_calls) == 1
    cleanup = cleanup_calls[0]
    assert cleanup[cleanup.index("--dbname") + 1] == "catalog_db"
    cleanup_sql = cleanup[cleanup.index("--command") + 1]
    assert cleanup_sql == 'DROP SCHEMA IF EXISTS "catalog" CASCADE;'
    assert "EXTENSION" not in cleanup_sql
    retry = PostgresRecovery(targets(), runner=FakeRunner()).restore(
        backup, confirmation=POSTGRES_RESTORE_CONFIRMATION
    )
    assert retry["restored_databases"] == ["catalog", "gkb", "telemetry"]


def test_gkb_rollback_uses_an_exact_service_table_allowlist(tmp_path: Path) -> None:
    backup = tmp_path / "backup"
    PostgresRecovery(targets(), runner=FakeRunner()).backup(backup)
    runner = FakeRunner(fail_restore_database="tel_db")

    with pytest.raises(RecoveryError, match="completed targets were rolled back"):
        PostgresRecovery(targets(), runner=runner).restore(
            backup, confirmation=POSTGRES_RESTORE_CONFIRMATION
        )

    cleanup_calls = [
        call for call, _ in runner.calls if call[0] == "psql" and "--single-transaction" in call
    ]
    assert [call[call.index("--dbname") + 1] for call in cleanup_calls] == [
        "gkb_db",
        "catalog_db",
    ]
    gkb_sql = cleanup_calls[0][cleanup_calls[0].index("--command") + 1]
    assert 'public."gkb_schema_migrations"' in gkb_sql
    assert 'public."gkb_artifacts"' in gkb_sql
    assert "LIKE" not in gkb_sql
    assert "DROP SCHEMA" not in gkb_sql
    assert "EXTENSION" not in gkb_sql
    assert "spatial_ref_sys" not in gkb_sql


def test_restore_reports_incomplete_service_scoped_rollback(tmp_path: Path) -> None:
    backup = tmp_path / "backup"
    PostgresRecovery(targets(), runner=FakeRunner()).backup(backup)
    runner = FakeRunner(
        fail_restore_database="gkb_db",
        fail_cleanup_database="catalog_db",
    )

    with pytest.raises(RecoveryError, match="rollback was incomplete for: catalog"):
        PostgresRecovery(targets(), runner=runner).restore(
            backup, confirmation=POSTGRES_RESTORE_CONFIRMATION
        )


def test_a_target_without_its_own_schema_must_list_its_tables() -> None:
    incomplete = [
        target if target.name != "gkb" else PostgresTarget("gkb", target.database_url)
        for target in targets()
    ]
    with pytest.raises(RecoveryError, match="gkb must list its tables"):
        PostgresRecovery(incomplete, runner=FakeRunner())


def test_backup_rejects_nonempty_destination(tmp_path: Path) -> None:
    destination = tmp_path / "backup"
    destination.mkdir()
    (destination / "keep").write_text("state")
    with pytest.raises(RecoveryError, match="new or empty"):
        PostgresRecovery(targets(), runner=FakeRunner()).backup(destination)


def test_five_database_backup_includes_identity_history_and_tool_state(tmp_path):
    complete = targets() + [
        PostgresTarget("agents", "postgresql://agents:private@db/agents_db"),
        PostgresTarget("tools", "postgresql://tools:private@db/tools_db"),
    ]
    runner = FakeRunner()
    recovery = PostgresRecovery(complete, runner=runner)
    backup = tmp_path / "backup"
    assert recovery.backup(backup)["database_count"] == 5
    assert recovery.verify(backup)["verified_databases"] == 5
    assert recovery.restore(backup, confirmation=POSTGRES_RESTORE_CONFIRMATION)[
        "restored_databases"
    ] == ["catalog", "gkb", "telemetry", "agents", "tools"]
    queries = [call[call.index("--command") + 1] for call, _ in runner.calls if call[0] == "psql"]
    assert "n.nspname = 'geonemo_agents'" in queries[-2]
    assert "n.nspname = 'geonemo_tools'" in queries[-1]
    failed = FakeRunner(fail_restore_database="tools_db")
    with pytest.raises(RecoveryError, match="completed targets were rolled back"):
        PostgresRecovery(complete, runner=failed).restore(
            backup, confirmation=POSTGRES_RESTORE_CONFIRMATION
        )
    cleanup = [
        call[call.index("--command") + 1]
        for call, _ in failed.calls
        if call[0] == "psql" and "--single-transaction" in call
    ]
    assert cleanup[0] == 'DROP SCHEMA IF EXISTS "geonemo_agents" CASCADE;'
    # An incomplete or duplicate manifest cannot silently omit the private records.
    manifest_path = backup / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["databases"][-1] = manifest["databases"][-2]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(RecoveryError, match="incomplete"):
        recovery.verify(backup)
