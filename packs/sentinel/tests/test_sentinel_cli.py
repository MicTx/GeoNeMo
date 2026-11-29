# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typer.testing import CliRunner

from geonemo.core import config
from geonemo.core.cli import app
from geonemo.packs.sentinel import manifest_installer


def test_sentinel_command_group_exposes_host_local_workflow() -> None:
    result = CliRunner().invoke(app, ["sentinel", "--help"])
    assert result.exit_code == 0
    for command in (
        "plan",
        "sync",
        "adopt",
        "status",
        "verify",
        "prune",
        "catalog",
        "audit",
        "install-media-manifests",
    ):
        assert command in result.stdout


def test_manifest_installer_is_bounded_and_dry_run_by_default() -> None:
    result = CliRunner().invoke(app, ["sentinel", "install-media-manifests", "--help"])

    assert result.exit_code == 0
    for option in (
        "--destination",
        "--media-root",
        "--collection",
        "--record-id",
        "--apply",
        "--confirmation",
        "--upgrade-legacy-v2",
    ):
        assert option in result.output
    assert "Dry-run" in result.output


def test_manifest_installer_uses_runtime_catalog_dml_role(tmp_path, monkeypatch) -> None:
    captured = {}

    class _Settings:
        def resolve_catalog_database_url(self) -> str:
            return "postgresql://catalog-runtime"

        def resolve_catalog_migration_database_url(self) -> str:
            raise AssertionError("manifest installation must not use the migration role")

    monkeypatch.setattr(config, "get_settings", lambda: _Settings())

    def install(*args, **kwargs):
        captured.update(kwargs)
        return {"mode": "dry-run"}

    monkeypatch.setattr(manifest_installer, "install_media_manifests", install)
    result = CliRunner().invoke(
        app,
        [
            "sentinel",
            "install-media-manifests",
            "--destination",
            str(tmp_path),
            "--media-root",
            str(tmp_path),
            "--collection",
            "imagery",
            "--record-id",
            "exact-id",
        ],
    )

    assert result.exit_code == 0
    assert captured["dsn"] == "postgresql://catalog-runtime"
    assert captured["upgrade_legacy_v2"] is False


def test_prune_requires_a_plan_and_destination_at_cli_boundary() -> None:
    result = CliRunner().invoke(app, ["sentinel", "prune", "--help"])
    assert result.exit_code == 0
    assert "plan" in result.output
    assert "--destination" in result.output


def test_catalog_accepts_public_api_override() -> None:
    result = CliRunner().invoke(app, ["sentinel", "catalog", "--help"])

    assert result.exit_code == 0
    assert "--destination" in result.output
    assert "--api" in result.output
    assert "--media-root" in result.output
    assert "--metadata-only" not in result.output
    assert "--dry-run" in result.output
    assert "--record-id" in result.output


def test_sync_automatically_catalogs_with_an_explicit_download_only_escape_hatch() -> None:
    result = CliRunner().invoke(app, ["sentinel", "sync", "--help"])

    assert result.exit_code == 0
    assert "--destination" in result.output
    assert "--api" in result.output
    assert "--media-root" in result.output
    assert "--download-only" in result.output
    assert "catalog" in result.output
    assert "embed" not in result.output
