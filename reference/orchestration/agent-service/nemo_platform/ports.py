# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Application-owned ports for the private NeMo Platform plane."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from geonemo.reference.orchestration.agent_service.models import (
    AgentDeployment,
    AgentRelease,
    ConversationMessage,
)

from .models import (
    PlatformAgentRegistration,
    PlatformDeployment,
    PlatformDeploymentState,
    PlatformInvocation,
    PlatformSession,
)


class AgentPlatformClient(Protocol):
    def validate_definition(self, config: dict[str, Any]) -> dict[str, Any]: ...

    def register_release(
        self,
        release: AgentRelease,
        agent_root: bytes,
    ) -> PlatformAgentRegistration: ...

    def deploy(
        self,
        release: AgentRelease,
        deployment: AgentDeployment,
        agent_root: bytes,
    ) -> PlatformDeployment: ...

    def stop(self, deployment: AgentDeployment) -> None: ...

    def deployment_state(self, deployment: AgentDeployment) -> PlatformDeploymentState: ...

    def ensure_session(
        self, deployment: AgentDeployment, *, conversation_id: str
    ) -> PlatformSession: ...

    def invoke(
        self,
        deployment: AgentDeployment,
        messages: list[ConversationMessage],
        *,
        run_id: str,
        session_id: str | None = None,
        session_name: str | None = None,
        on_session: Callable[[str], None] | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> PlatformInvocation: ...

    def close_run(self, run_id: str) -> None: ...

    def close_session(self, session_name: str) -> None: ...

    def logs(self, deployment: AgentDeployment, *, tail: int = 500) -> list[str]: ...

    def close(self) -> None: ...
