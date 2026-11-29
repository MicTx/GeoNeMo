# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent native NeMo agent hosting domain.

The root names load their modules on first use, so importing a light subpackage, such as
the agent service's area clients (``client``), does not import the agent store (#99).
"""

from __future__ import annotations

import importlib
from typing import Any

_ROOT_NAMES = {
    "AdmittedAgentRoot": "admission",
    "AgentAdmissionError": "admission",
    "admit_agent_root": "admission",
    "Agent": "models",
    "AgentDeployment": "models",
    "AgentImport": "models",
    "AgentRelease": "models",
    "Conversation": "models",
    "ConversationMessage": "models",
    "Run": "models",
    "RunEvent": "models",
    "PostgresAgentStore": "postgres_store",
    "AgentStore": "store",
    "MemoryAgentStore": "store",
}


def __getattr__(name: str) -> Any:
    module = _ROOT_NAMES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)


__all__ = [
    "AdmittedAgentRoot",
    "Agent",
    "AgentAdmissionError",
    "AgentDeployment",
    "AgentImport",
    "AgentRelease",
    "AgentStore",
    "Conversation",
    "ConversationMessage",
    "MemoryAgentStore",
    "PostgresAgentStore",
    "Run",
    "RunEvent",
    "admit_agent_root",
]
