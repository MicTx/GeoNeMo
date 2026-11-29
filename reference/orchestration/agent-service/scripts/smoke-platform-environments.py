#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise native Platform 0.5 environment, compute, secret, and ref resolution."""

from __future__ import annotations

import argparse
import json
import uuid
from typing import Any
from urllib.request import Request, urlopen


def request(endpoint: str, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    payload = json.dumps(body).encode() if body is not None else None
    req = Request(
        endpoint.rstrip("/") + path,
        data=payload,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=15) as response:  # noqa: S310 - private fixed endpoint
        data = response.read()
        return json.loads(data) if data else None


def run(endpoint: str, suffix: str | None = None) -> dict[str, Any]:
    suffix = suffix or uuid.uuid4().hex[:12]
    base = "/apis/agents/v2/workspaces/default"
    secret = f"geonemo-native-secret-{suffix}"
    envspec = f"geonemo-native-envspec-{suffix}"
    compute = f"geonemo-native-compute-{suffix}"
    environment = f"geonemo-native-environment-{suffix}"
    agent = f"geonemo-native-agent-{suffix}"
    request(
        endpoint,
        "POST",
        "/apis/secrets/v2/workspaces/default/secrets",
        {
            "name": secret,
            "description": "disposable native environment canary",
            "value": "canary-only",
        },
    )
    secret_metadata = request(
        endpoint,
        "GET",
        f"/apis/secrets/v2/workspaces/default/secrets/{secret}",
    )
    if secret_metadata.get("name") != secret or "value" in secret_metadata:
        raise RuntimeError("Platform secret read exposed a value or returned the wrong secret")
    request(
        endpoint,
        "POST",
        f"{base}/environment-specs",
        {
            "name": envspec,
            "provider": "local",
            "workspace_path": "./workspace",
            "artifacts_path": "./artifacts",
            "env": {"NVIDIA_API_KEY": "platform-inference-gateway"},
            "secrets": {"GEONEMO_CANARY_TOKEN": f"default/{secret}"},
            "metadata": {"canary": suffix},
        },
    )
    request(
        endpoint,
        "POST",
        f"{base}/compute-specs",
        {
            "name": compute,
            "resources": {
                "requests": {
                    "cpu": "1",
                    "memory": "1Gi",
                },
                "limits": {
                    "cpu": "4",
                    "memory": "8Gi",
                },
            },
        },
    )
    request(
        endpoint,
        "POST",
        f"{base}/environments",
        {
            "name": environment,
            "environment_spec": f"default/{envspec}",
            "compute_spec": f"default/{compute}",
        },
    )
    request(
        endpoint,
        "POST",
        f"{base}/agents",
        {
            "name": agent,
            "config_format": "nemo-agents-spec-v1",
            "config": {
                "config_format": "nemo-agents-spec-v1",
                "name": agent,
                "default_harness": "deepagents",
                "harnesses": {
                    "deepagents": {"kind": "deepagents", "settings": {"deepagents": {}}}
                },
                "models": {
                    "default": {
                        "provider": "nvidia",
                        "model": "vlm-default",
                        "api_key_env": "NVIDIA_API_KEY",
                    }
                },
                "environment": {"workspace": "./workspace", "artifacts": "./artifacts"},
            },
        },
    )
    deployment = request(
        endpoint,
        "POST",
        f"{base}/deployments",
        {"name": f"{agent}-deployment", "agent": agent, "environment": f"default/{environment}"},
    )
    if deployment["environment"] != f"default/{environment}":
        raise RuntimeError("deployment did not retain its named environment reference")
    expected_resources = {
        "requests": {"cpu": "1", "memory": "1Gi"},
        "limits": {"cpu": "4", "memory": "8Gi"},
    }
    if deployment["compute"]["resources"] != expected_resources:
        raise RuntimeError("deployment did not snapshot its named compute spec")
    if deployment["secrets"] != {"GEONEMO_CANARY_TOKEN": f"default/{secret}"}:
        raise RuntimeError("deployment did not snapshot its secret binding")
    base_url = deployment["config"]["models"]["default"].get("base_url", "")
    if "/apis/inference-gateway/v2/workspaces/default/openai/-/v1" not in base_url:
        raise RuntimeError("Platform did not inject its native Inference Gateway route")
    return {
        "status": "ready",
        "suffix": suffix,
        "environment": environment,
        "deployment": deployment["name"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://nemo-platform-management:8080")
    parser.add_argument("--suffix")
    args = parser.parse_args()
    print(json.dumps(run(args.endpoint, args.suffix), sort_keys=True))
