# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vessel detection store's schema under online migration.

Maritime's part of core's online deployment check (core/tests/test_schema_boundaries.py).
"""

from __future__ import annotations

from unittest.mock import MagicMock


def test_online_deployment_verifies_the_vessel_schema_without_creating_it(monkeypatch):
    from geonemo.core import cli, core_schema
    from geonemo.packs.maritime.vessel_detection import postgres_store as vessel_store

    monkeypatch.setattr(
        cli._CLI, "migrations", [m for m in cli._CLI.migrations if m.name == "tools"]
    )
    instance = MagicMock()
    monkeypatch.setattr(
        vessel_store, "PostgresVesselDetectionStore", MagicMock(return_value=instance)
    )
    monkeypatch.setattr(cli, "get_settings", MagicMock())
    for name in ("verify_status_schema", "verify_access_schema", "ensure_event_feed_index"):
        monkeypatch.setattr(core_schema, name, MagicMock())

    cli.database_migrate(online=True)

    instance.verify_schema.assert_called_once_with()
    instance.ensure_schema.assert_not_called()
