# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent scope schemas under contracts/ match the client's scope models."""

import json
import os
from pathlib import Path

import pytest

from geonemo.reference.orchestration.agent_service.client.agent_scope import (
    AgentScopeV1,
    AgentScopeV2,
    AgentScopeV3,
)

ROOT = Path(__file__).resolve().parents[4]
SCHEMAS = ROOT / "contracts" / "schemas" / "agent-scope"
UPDATE = "GEONEMO_UPDATE_CONTRACT_SCHEMAS"
MODELS = {"v1": AgentScopeV1, "v2": AgentScopeV2, "v3": AgentScopeV3}


def _schema(version: str) -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://geonemo.nvidia.com/schemas/agent-scope-{version}.schema.json",
        **MODELS[version].model_json_schema(mode="validation"),
    }


@pytest.mark.parametrize("version", sorted(MODELS))
def test_agent_scope_schema_matches_the_client_models(version: str) -> None:
    path = SCHEMAS / f"agent-scope-{version}.schema.json"
    current = _schema(version)
    if os.environ.get(UPDATE) == "1":
        path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    pinned = json.loads(path.read_text(encoding="utf-8"))
    assert pinned == current, f"agent scope models changed; if intended, rerun with {UPDATE}=1"
