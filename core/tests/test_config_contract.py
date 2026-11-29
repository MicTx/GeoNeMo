# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest

from geonemo.core.config import Settings, config_from_settings


def test_yaml_defaults_are_loaded_below_environment(monkeypatch, tmp_path: Path) -> None:
    config = tmp_path / "services.yaml"
    config.write_text(
        """
gkb:
  compaction_target_mib: 99
status:
  stale_after_seconds: 222
  poll_interval_seconds: 30
embedding:
  model: yaml-model
  dimension: 1536
""".lstrip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("GEONEMO_SERVICES_CONFIG", str(config))
    monkeypatch.setenv("GEONEMO_STATUS_POLL_INTERVAL_SECONDS", "45")
    settings = Settings(_env_file=None)
    assert settings.gkb_compaction_target_mib == 99
    assert settings.status_stale_after_seconds == 222
    assert settings.status_poll_interval_seconds == 45
    assert not hasattr(config_from_settings(settings), "embedding")


def test_explicit_cors_allowlist_rejects_wildcard() -> None:
    try:
        Settings(_env_file=None, cors_origins=["*"])
    except ValueError as exc:
        assert "explicit CORS allowlist" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("wildcard CORS must be rejected")


def test_database_credentials_are_not_part_of_runtime_config() -> None:
    settings = Settings(
        _env_file=None,
        gkb_database_url="postgresql://secret@localhost/gkb",
    )
    assert "secret" not in repr(settings.gkb_database_url)
    assert not hasattr(config_from_settings(settings), "gkb_database_url")


def test_runtime_and_migration_database_credentials_are_distinct() -> None:
    settings = Settings(
        _env_file=None,
        gkb_database_url="postgresql://runtime-secret@localhost/gkb",
        gkb_migration_database_url="postgresql://migration-secret@localhost/gkb",
    )
    assert settings.resolve_gkb_database_url().startswith("postgresql://runtime-secret@")
    assert settings.resolve_gkb_migration_database_url().startswith(
        "postgresql://migration-secret@"
    )
    assert "runtime-secret" not in repr(settings)
    assert "migration-secret" not in repr(settings)


def test_discovered_endpoints_cannot_embed_credentials() -> None:
    try:
        Settings(
            _env_file=None,
            public_services_endpoint="https://token@example.test/services",
        )
    except ValueError as exc:
        assert "credential-free" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("public endpoints must not expose embedded credentials")


def test_manifest_media_safety_limits_have_hard_ceilings() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, max_manifest_media_source_bytes=2 * 1024**3 + 1)
    with pytest.raises(ValueError):
        Settings(_env_file=None, max_manifest_media_download_bytes=2 * 1024**3 + 1)
    with pytest.raises(ValueError):
        Settings(_env_file=None, max_manifest_media_pixels=1_000_000_001)
