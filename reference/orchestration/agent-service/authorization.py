# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the agent service authorizes requests to its own routes (registered in ``part.py``).

Core's request authorization (``api/authorization.py``) calls these checks: one for
requests made with an agent deployment's workload credential, and one for a user's
requests that change agent execution records.

A workload credential reaches only its own instance's execution lifecycle here. On the
toolkit's routes, core checks workload credentials itself, with this service's admission
through the orchestration port (decision P212), and the toolkit and its packs name the
tools for their routes, so this service names none of them.
"""

from __future__ import annotations

from fastapi import HTTPException

from .store import AgentNotFoundError


def authorize_workload(request, runtime, principal, body):
    """Admit a workload request to the agent service's own routes."""
    _workload(request, runtime, principal, body)


def authorize_control(request, runtime, principal, body):
    """Only a deployment's owner changes its instances, conversations and runs."""
    path = request.url.path
    params, store = request.path_params, getattr(runtime, "agent_store", None)
    deployment_id = None
    # The toolkit's own operations act for a deployment's workload, not as its owner, and
    # need its delegate scope (decision P211).
    if path.startswith("/v1/orchestration/"):
        return
    if store:
        try:
            if "deployment_id" in params:
                deployment_id = params["deployment_id"]
            elif "instance_id" in params:
                deployment_id = store.get_instance(params["instance_id"]).deployment_id
            elif "conversation_id" in params:
                deployment_id = store.get_conversation(params["conversation_id"]).deployment_id
            elif "run_id" in params and path.startswith("/v1/runs/"):
                deployment_id = store.get_run(params["run_id"]).deployment_id
            elif path == "/v1/conversations":
                deployment_id = body.get("deployment_id")
                if not deployment_id:
                    raise HTTPException(422, "select an owned deployment for the conversation")
            if deployment_id and store.get_deployment(deployment_id).owner_id != principal.user_id:
                raise HTTPException(403, "execution is controlled by its owner")
        except AgentNotFoundError as exc:
            raise HTTPException(404, "execution record not found") from exc


def _workload(request, runtime, principal, body):
    """A workload credential reaches only its instance's task lifecycle on these routes."""
    from datetime import UTC, datetime

    from .models import DeploymentStatus

    deployment = runtime.agent_store.get_deployment(principal.deployment_id)
    if deployment.status not in {DeploymentStatus.DEPLOYING, DeploymentStatus.HEALTHY} or (
        getattr(deployment, "expires_at", None) and deployment.expires_at <= datetime.now(UTC)
    ):
        raise HTTPException(401, "workload credential is inactive")
    grant, path = principal.grant or {}, request.url.path
    project = request.headers.get("x-geonemo-project-id", "default")
    if project != grant.get("project_id"):
        raise HTTPException(403, "outside workload project")
    tools = set(grant.get("tools", []))
    if "/execution" in path and "instance_id" in request.path_params:
        instance = runtime.agent_store.get_instance(request.path_params["instance_id"])
        required = "agent_task_get" if path.endswith("/context") else "agent_task_commit"
        if (
            instance.deployment_id != deployment.id
            or request.method != "POST"
            or not path.endswith(("/context", "/commit"))
            or required not in tools
        ):
            raise HTTPException(403, "outside workload lifecycle authority")
        return
    raise HTTPException(403, "tool is outside workload authority")
