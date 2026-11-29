# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).parents[2]
TEMPLATE = ROOT / "deploy/configs/admin.env.example"


def _values() -> dict[str, str]:
    return {
        key: value
        for line in TEMPLATE.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
        for key, value in [line.split("=", 1)]
    }


def test_admin_environment_is_host_local_and_migration_only() -> None:
    values = _values()
    migration_keys = {
        "GEONEMO_CATALOG_MIGRATION_DATABASE_URL",
        "GEONEMO_GKB_MIGRATION_DATABASE_URL",
        "GEONEMO_TELEMETRY_MIGRATION_DATABASE_URL",
        "GEONEMO_AGENTS_MIGRATION_DATABASE_URL",
        "GEONEMO_TOOLS_MIGRATION_DATABASE_URL",
    }

    assert migration_keys == values.keys()
    assert not any(key.endswith("_DATABASE_URL") for key in values if key not in migration_keys)
    for key in migration_keys:
        parsed = urlsplit(values[key])
        assert parsed.scheme == "postgresql"
        assert parsed.hostname == "127.0.0.1"
        assert parsed.username and parsed.username.endswith("_migrator")
        assert "REPLACE_WITH_PERCENT_ENCODED_PASSWORD" in values[key]


def test_private_admin_environment_is_ignored() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/deploy/configs/admin.env" in ignored
