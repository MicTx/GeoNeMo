#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail the Platform image build if the reviewed 0.5 environment API drifts."""

from __future__ import annotations

from nemo_agents_plugin.api.v2.environments import router
from nemo_agents_plugin.entities import (
    AgentComputeSpec,
    AgentEnvironment,
    AgentEnvironmentSpec,
    EnvironmentSpecInline,
)
from nemo_agents_plugin.environment_resolution import resolve_environment
from nemo_agents_plugin.schema import (
    CreateComputeSpecRequest,
    CreateDeploymentRequest,
    CreateEnvironmentRequest,
    CreateEnvironmentSpecRequest,
)


def verify() -> None:
    paths = {route.path for route in router.routes}
    required_paths = {
        "/environments",
        "/environments/{name}",
        "/environment-specs",
        "/environment-specs/{name}",
        "/compute-specs",
        "/compute-specs/{name}",
    }
    if not required_paths.issubset(paths):
        raise RuntimeError("Platform 0.5 named agent environment routes changed")

    required_models = (
        AgentEnvironmentSpec,
        AgentComputeSpec,
        AgentEnvironment,
        CreateEnvironmentSpecRequest,
        CreateComputeSpecRequest,
        CreateEnvironmentRequest,
    )
    if not all(hasattr(model, "model_json_schema") for model in required_models):
        raise RuntimeError("Platform 0.5 named environment schemas changed")
    if not {"env", "secrets", "mcp"}.issubset(EnvironmentSpecInline.model_fields):
        raise RuntimeError("Platform 0.5 environment/secret binding schema changed")
    if "environment" not in CreateDeploymentRequest.model_fields:
        raise RuntimeError("Platform 0.5 deployment environment reference changed")
    if not callable(resolve_environment):
        raise RuntimeError("Platform 0.5 environment resolver changed")


if __name__ == "__main__":
    verify()
