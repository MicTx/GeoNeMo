# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which API service serves each ``/v1`` path (phase 7, #94).

The toolkit's API serves every path that no other service claims. The reference
orchestration's agent service and the reference application's monitoring claim theirs here,
and a test checks the table against the routes each role's app mounts. When those services
run as their own processes, the toolkit's API forwards their paths to them (``forwarding``),
so every client keeps one API address.
"""

from __future__ import annotations

import re

# (service, pattern), first match wins. A pattern matches a whole path segment prefix.
SERVICE_PATHS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (service, re.compile(pattern))
    for service, pattern in (
        # Monitoring's run activity sits under the agent service's /v1/runs.
        ("monitoring", r"^/v1/runs/[^/]+/activity$"),
        ("monitoring", r"^/v1/(agent-monitoring|agent-traces|telemetry)(/|$)"),
        (
            "agent-service",
            r"^/v1/(agents|agent-definitions|agent-imports|agent-instances"
            r"|agent-instance-monitoring|agent-profiles|conversations|deployments|runs"
            r"|run-traces|inference-connections|inference-gateways|orchestration)(/|$)",
        ),
    )
)


def service_for(path: str) -> str:
    """The API service that serves ``path``: ``toolkit`` unless another service claims it."""
    for service, pattern in SERVICE_PATHS:
        if pattern.search(path):
            return service
    return "toolkit"


__all__ = ["SERVICE_PATHS", "service_for"]
