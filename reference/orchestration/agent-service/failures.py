# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Product-safe explanations derived from retained execution failures.

Raw exception text is evidence for classification only. Never echo it into the
public explanation: it can contain private URLs, paths, prompts and credentials.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class AgentFailure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    stage: Literal["deployment", "session", "startup", "execution"]
    summary: str
    recovery: str
    run_id: str | None = None
    occurred_at: datetime | None = None
    trace_id: str | None = None


def explain_failure(
    error: str | None,
    *,
    stage: Literal["deployment", "session", "execution"] = "execution",
    missing_collections: bool = False,
    run_id: str | None = None,
    occurred_at: datetime | None = None,
    trace_id: str | None = None,
) -> AgentFailure:
    """Explain known signatures, including older truncated startup errors."""
    evidence = (error or "").lower()
    startup = any(
        marker in evidence
        for marker in ("fabric runtime startup failed", "lifecycle_adapter_start_failed")
    )
    if missing_collections and (startup or "geonemo_allowed_collections" in evidence):
        code, stage, summary, recovery = (
            "collection_scope_required",
            "startup",
            "No imagery collection was selected for tools that require one.",
            "Launch a new agent with at least one imagery collection selected. "
            "Retrying this task will keep the same empty collection scope.",
        )
    elif startup:
        code, stage, summary, recovery = (
            "runtime_startup_failed",
            "startup",
            "The agent's tool runtime could not start.",
            "Check the agent's launch settings. If they are correct, share the diagnostic "
            "identifiers with an administrator to inspect runtime startup logs.",
        )
    elif stage == "session":
        code, summary, recovery = (
            "session_provisioning_failed",
            "The agent's conversation could not be prepared.",
            "Ask an administrator to check session provisioning using this agent's identifier.",
        )
    elif stage == "deployment":
        code, summary, recovery = (
            "deployment_failed",
            "The agent deployment could not become ready.",
            "Ask an administrator to check deployment health using the diagnostic identifiers.",
        )
    elif "worker_interrupted" in evidence:
        code, summary, recovery = (
            "worker_interrupted",
            "Task execution was interrupted by a worker restart.",
            "Review saved results before submitting the task again to avoid duplicate work.",
        )
    elif "timeout" in evidence or "timed out" in evidence:
        code, summary, recovery = (
            "execution_timeout",
            "Task execution exceeded a response deadline.",
            "Review any saved results, then try a smaller task. If this repeats, ask an "
            "administrator to check service responsiveness.",
        )
    elif "ratelimiterror" in evidence or "agents gateway http 429" in evidence:
        code, summary, recovery = (
            "request_rate_limited",
            "Task execution was rate limited.",
            "Wait for the service limit to reset, then review saved results before retrying.",
        )
    elif any(
        marker in evidence
        for marker in (
            "authenticationerror",
            "permissiondeniederror",
            "agents gateway http 401",
            "agents gateway http 403",
        )
    ):
        code, summary, recovery = (
            "request_not_authorized",
            "A service rejected the task's authorization.",
            "Check the selected inference connection and your access. If they are correct, "
            "share the diagnostic identifiers with an administrator.",
        )
    elif "graphrecursionerror" in evidence or "recursion limit" in evidence:
        code, summary, recovery = (
            "step_limit_reached",
            "The agent reached its execution step limit.",
            "Review saved results and submit a smaller task, or launch an agent with an "
            "appropriate step limit.",
        )
    elif "context_length_exceeded" in evidence:
        code, summary, recovery = (
            "model_context_exceeded",
            "The task exceeded the model's context capacity.",
            "Use a shorter prompt or start a new conversation with a smaller task.",
        )
    elif "agents gateway http" in evidence:
        code, summary, recovery = (
            "agent_request_failed",
            "The agent service rejected or could not complete the task.",
            "Review the launch settings and saved results. Share the diagnostic identifiers "
            "with an administrator if the cause is still unclear.",
        )
    else:
        code, summary, recovery = (
            "task_failed",
            "Task failed before it returned a completed result.",
            "Review any saved results. Share the diagnostic identifiers with an administrator "
            "to find the retained execution error.",
        )
    return AgentFailure(
        code=code,
        stage=stage,
        summary=summary,
        recovery=recovery,
        run_id=run_id,
        occurred_at=occurred_at,
        trace_id=trace_id,
    )
