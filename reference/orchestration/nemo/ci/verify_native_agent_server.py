#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start the pinned native Fabric server in-process without model/service calls."""

from __future__ import annotations

import os

from fastapi.testclient import TestClient
from nemo_agents_plugin.fabric.server import create_fabric_serving_app


def main() -> int:
    app = create_fabric_serving_app(os.environ["AGENT_CONFIG_PATH"])
    with TestClient(app) as client:
        response = client.get("/health")
        if response.status_code != 200 or response.json() != {"status": "ok"}:
            raise ValueError(f"native agent server failed health check: {response.text}")
        if app.state.agent_config.default_harness != "deepagents":
            raise ValueError("native server selected an unsupported harness")
    print("Native Platform server startup and health passed offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
