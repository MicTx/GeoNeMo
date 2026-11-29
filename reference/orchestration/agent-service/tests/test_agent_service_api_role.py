# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's API process serves exactly its contract (phase 7, #94).

Moved from core/tests/test_api_roles.py, whose role fixtures it uses.
"""

import json
from pathlib import Path

from test_api_roles import _operations
from test_api_roles import role_apps as role_apps

ROOT = Path(__file__).resolve().parents[4]


def test_the_agent_service_serves_exactly_its_contract(role_apps):
    contract = _operations(
        json.loads((ROOT / "contracts/openapi/agent-service-v1.json").read_text())
    )
    served = _operations(role_apps["agent-service"].openapi())
    assert {op for op in served if not op[0].startswith("/v1/health/")} == contract
