# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an agent's workload may do with the maritime pack's routes, and its work's state.

An orchestration part checks workload credentials and runs durable tasks (decisions P29
and P30), and names none of this pack's tools. The pack registers both functions here
with core (``part.py``):

- ``workload_tools``: the tools that let a workload credential call the pack's own routes,
  vessel detection and queuing a Ship visualization, and the checks of the records they
  name against the credential's grant;
- ``operation_state``: the state of a detection run, a detection report or a Ship
  visualization that a durable task waits on.

Both keep the rules the agent service applied when it held them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import HTTPException


def workload_tools(
    request: Any, runtime: Any, principal: Any, body: dict[str, Any]
) -> frozenset[str] | None:
    """The tools that let a workload call one of the pack's routes; None for other routes."""
    path, method = request.url.path, request.method
    grant = principal.grant or {}
    project = request.headers.get("x-geonemo-project-id", "default")
    if path.startswith("/v1/vessel-detection/"):
        allowed: set[str] = set()
        if path.endswith("/runs") and method == "POST":
            allowed = {
                "sentinel_1_vessel_detection_start"
                if "/sentinel-1/" in path
                else "sentinel_2_vessel_detection_start"
            }
        elif path.endswith("/cancel") and method == "POST":
            allowed = {"vessel_detection_cancel"}
        elif (path.endswith("/render-report") and method == "POST") or (
            "/reports/" in path and method == "GET"
        ):
            allowed = {"vessel_detection_render_report"}
        elif path.endswith("/result") and method == "GET":
            allowed = {"vessel_detection_get_result", "ship_finding_publish"}
        elif method == "GET":
            allowed = {"vessel_detection_get_status", "ship_finding_publish"}
        run_id = request.path_params.get("run_id")
        if run_id:
            run = runtime.vessel_detection_store.get_run(run_id, project_id=project)
            if run.source.collection not in grant.get("collections", []):
                raise HTTPException(403, "outside workload collections")
        return frozenset(allowed)
    if path.startswith("/v1/gkb/") and path.endswith("/ship-visualization") and method == "POST":
        principal.require("gkb:publish")
        if not grant.get("publication"):
            raise HTTPException(403, "outside workload publication authority")
        artifact = runtime.repository.get(request.path_params.get("artifact_id", ""))
        if artifact is None or artifact.metadata.get("project_id", "default") != project:
            raise HTTPException(403, "outside workload project")
        from geonemo.packs.maritime.client.ship import DETECTION

        source = artifact.metadata.get("extensions", {}).get(DETECTION, {}).get("source", {})
        if source.get("collection") not in grant.get("collections", []):
            raise HTTPException(403, "outside workload collections")
        return frozenset({"ship_finding_publish"})
    return None


def operation_state(
    runtime: Any, operation: Mapping[str, Any], project_id: str, collections: Sequence[str]
) -> str:
    """Whether the work a durable task waits on is complete, still waiting, or failed.

    Raises PermissionError when the work is outside the task's project or collections.
    """
    if operation["kind"] == "visualization":
        artifact = runtime.repository.get(operation["resource_id"])
        if artifact is None or artifact.metadata["project_id"] != project_id:
            raise PermissionError("visualization is outside instance authority")
        result = runtime.ship_visualizations.retain(artifact.artifact_id)
        if result.status == "failed":
            return "failed"
        return "complete" if result.visualization_complete else "waiting"
    run = runtime.vessel_detection_store.get_run(operation["resource_id"], project_id=project_id)
    if run.source.collection not in collections:
        raise PermissionError("operation source is outside instance authority")
    if operation["kind"] == "report":
        return "complete" if operation.get("receipt") else "waiting"
    status = str(getattr(run.status, "value", run.status))
    if status in {"failed", "cancelled"}:
        return "failed"
    return "complete" if status in {"succeeded", "complete", "completed"} else "waiting"
