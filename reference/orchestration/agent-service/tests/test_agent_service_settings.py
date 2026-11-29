# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's settings (moved from core/tests/test_config_contract.py)."""

from __future__ import annotations

import pytest

from geonemo.core.config import Settings


def test_operation_wait_budget_yaml_environment_and_bounds(monkeypatch, tmp_path) -> None:
    config = tmp_path / "services.yaml"
    config.write_text("agents:\n  operation_wait_seconds: 7200\n")
    monkeypatch.setenv("GEONEMO_SERVICES_CONFIG", str(config))
    assert Settings(_env_file=None).agent_operation_wait_seconds == 7200
    monkeypatch.setenv("GEONEMO_AGENT_OPERATION_WAIT_SECONDS", "1800")
    assert Settings(_env_file=None).agent_operation_wait_seconds == 1800
    for invalid in (59, 86_401):
        with pytest.raises(ValueError):
            Settings(_env_file=None, agent_operation_wait_seconds=invalid)
