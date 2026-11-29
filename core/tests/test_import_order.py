# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Modules that import cleanly on their own, in a fresh interpreter.

The full suite imports modules in one order; a process or a single test may import one of
these first. Two cycles hid this way after the client areas and tool families moved into
their parts (#99): core's sanitization through the old client package's area lookup, and a
part's tool family through the MCP package's server import.
"""

from __future__ import annotations

import subprocess
import sys
from importlib.util import find_spec

import pytest

MODULES = (
    "geonemo.core.health",
    "geonemo.client.operational_records",
    "geonemo.client.telemetry_sanitization",
    "geonemo.core.heartbeats",
    "geonemo_services_client",
    "geonemo.mcp",
    "geonemo.mcp.families",
    "geonemo.packs.maritime.mcp.vessel_tools",
    "geonemo.reference.orchestration.agent_service.mcp.agent_tools",
    "geonemo.reference.application.monitoring",
)


def _present(module: str) -> bool:
    """Whether the package that holds ``module`` is here; a part may not be (section 2.7)."""
    try:
        return find_spec(module.rsplit(".", 1)[0]) is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.parametrize("module", MODULES)
def test_a_module_imports_first(module):
    if not _present(module):
        pytest.skip(f"the part that holds {module} is not here")
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-2000:]
