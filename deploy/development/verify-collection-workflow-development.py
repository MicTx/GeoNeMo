# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail closed on unsafe resolved canary Compose bindings without exposing secrets."""

from __future__ import annotations

import json
import sys
from urllib.parse import urlsplit

PROJECT = "geonemo-87-canary"


def verify(config: dict) -> None:
    if config.get("name") != PROJECT:
        raise ValueError("canary project identity is not isolated")
    volumes = config.get("volumes", {})
    if not volumes or any(
        not volume.get("name", "").startswith(PROJECT + "-") or volume.get("external", False)
        for volume in volumes.values()
    ):
        raise ValueError("canary volumes must have unique local project names")
    for network in config.get("networks", {}).values():
        if not network.get("name", "").startswith(PROJECT + "-") or network.get("external"):
            raise ValueError("canary networks must be isolated")
    for service in config.get("services", {}).values():
        environment = service.get("environment", {})
        for key, value in environment.items():
            if key.endswith("DATABASE_URL") and value and urlsplit(value).hostname != "postgres":
                raise ValueError("canary database binding leaves the isolated project")
        for key, hostname in (
            ("GEONEMO_SERVICES_API_ENDPOINT", "services-api"),
            ("GEONEMO_SERVICES_API_URL", "services-api"),
            ("GEONEMO_MCP_ENDPOINT", "services-mcp"),
            ("GEONEMO_AGENT_PLATFORM_ENDPOINT", "nemo-platform-management"),
            ("GEONEMO_VESSEL_PLATFORM_ENDPOINT", "nemo-platform-management"),
        ):
            if key in environment and urlsplit(environment[key]).hostname != hostname:
                raise ValueError("canary service endpoint leaves the isolated project")
        root = environment.get("GEONEMO_GKB_ROOT")
        if root is not None and root != "/var/lib/geonemo/gkb":
            raise ValueError("canary canonical root is not isolated")
        for volume in service.get("volumes", []):
            target = volume["target"]
            if target in {"/var/lib/geonemo/gkb", "/var/lib/geonemo/state"}:
                if volume["type"] != "volume" or volume["source"] not in volumes:
                    raise ValueError("canary durable state must use isolated named volumes")
            if target == "/storage" and not volume.get("read_only", False):
                raise ValueError("canary source imagery must be read-only")
        for port in service.get("ports", []):
            if port.get("host_ip") != "127.0.0.1":
                raise ValueError("canary ports must bind loopback")
    api_environment = config["services"]["services-api"]["environment"]
    if api_environment.get("GEONEMO_SERVER_IDENTITY") != PROJECT:
        raise ValueError("canary API identity is not isolated")
    for domain in ("GKB", "CATALOG", "AGENTS", "TELEMETRY", "TOOLS"):
        if not api_environment.get(f"GEONEMO_{domain}_DATABASE_URL"):
            raise ValueError("canary API lacks a required isolated database binding")


if __name__ == "__main__":
    verify(json.load(sys.stdin))
    print("Canary isolation verified: local databases, endpoints, volumes, and read-only imagery.")
