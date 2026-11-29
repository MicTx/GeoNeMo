# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring's settings load from the services YAML below the environment.

Monitoring's part of core/tests/test_config_contract.py's
test_yaml_defaults_are_loaded_below_environment.
"""

from __future__ import annotations

from pathlib import Path

from geonemo.core.config import Settings


def test_telemetry_yaml_defaults_are_loaded_below_environment(monkeypatch, tmp_path: Path) -> None:
    config = tmp_path / "services.yaml"
    config.write_text(
        """
telemetry:
  error_max_records: 1234
  event_max_records: 4321
""".lstrip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("GEONEMO_SERVICES_CONFIG", str(config))
    monkeypatch.setenv("GEONEMO_TELEMETRY_ERROR_MAX_RECORDS", "5678")
    settings = Settings(_env_file=None)
    assert settings.telemetry_error_max_records == 5678
    assert settings.telemetry_event_max_records == 4321
