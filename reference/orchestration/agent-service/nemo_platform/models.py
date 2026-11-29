# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small application-owned records returned by private Platform adapters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PlatformAgentRegistration:
    id: str
    name: str
    fileset_name: str
    workspace: str
    config_digest: str


@dataclass(frozen=True, slots=True)
class PlatformDeployment:
    id: str
    name: str


@dataclass(frozen=True, slots=True)
class PlatformDeploymentState:
    status: str
    detail: str | None = None

    @property
    def routable(self) -> bool:
        return self.status == "running"

    @property
    def terminal(self) -> bool:
        return self.status in {"failed", "deleting", "missing"}


@dataclass(frozen=True, slots=True)
class PlatformInvocation:
    content: str
    session_id: str
    trace_id: str
    trace_url: str | None


@dataclass(frozen=True, slots=True)
class PlatformSession:
    id: str
    name: str


@dataclass(frozen=True, slots=True)
class PlatformRuntimeCapabilities:
    named_agent_environments: bool
    workload_secret_bindings: bool
    inline_environment_compute: bool
