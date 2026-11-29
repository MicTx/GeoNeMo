# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owned lifecycle controls and narrow leased workload task operations."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query

from geonemo.core.api.deps import RuntimeDep
from geonemo.reference.orchestration.agent_service.client.agent_execution import (
    AgentTask,
    TaskAssignment,
    TaskCommit,
    TaskContext,
    TaskPage,
)
from geonemo.reference.orchestration.agent_service.store import (
    AgentConflictError,
    AgentNotFoundError,
)

router = APIRouter(prefix="/v1/agent-instances/{instance_id}/execution", tags=["agent-execution"])


def _service(runtime):
    service = getattr(runtime, "agent_execution", None)
    if service is None:
        raise HTTPException(503, "durable agent execution is unavailable")
    return service


def _invoke(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except AgentNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except AgentConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/tasks", response_model=TaskPage, summary="List execution tasks")
def list_tasks(
    instance_id: str,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Lists an instance's durable execution tasks, with the total and whether execution is paused.
    Paged by `limit` (at most 100) and `offset`. Returns 503 when durable execution is unavailable.
    """
    return _invoke(_service(runtime).tasks, instance_id, limit=limit, offset=offset)


@router.post("/tasks/{task_id}/context", response_model=TaskContext, summary="Get task context")
def task_context(instance_id: str, task_id: str, body: TaskAssignment, runtime: RuntimeDep):
    """Returns what a task needs to run: its mission input, the instance checkpoint and the results
    of its dependencies. The caller must hold the task's current assignment (409 otherwise).
    """
    return _invoke(_service(runtime).context, instance_id, task_id, body)


@router.post("/tasks/{task_id}/commit", response_model=AgentTask, summary="Commit task outcome")
def task_commit(instance_id: str, task_id: str, body: TaskCommit, runtime: RuntimeDep):
    """Commits a task's outcome and, optionally, an instance checkpoint. Repeating the same commit
    returns the same task; a different outcome returns 409, as does a task the caller no longer
    holds.
    """
    return _invoke(_service(runtime).commit, instance_id, task_id, body)


@router.post("/{action}", response_model=TaskPage, summary="Pause, resume or retry execution")
def control_execution(
    instance_id: str,
    runtime: RuntimeDep,
    action: Annotated[str, Path(pattern="^(pause|resume|retry)$")],
):
    """Applies `pause`, `resume` or `retry` to an instance's durable execution and returns its
    tasks. Pausing returns running tasks to ready; retry reopens tasks that need attention. Returns
    409 for terminal executions or releases without durable execution.
    """
    return _invoke(_service(runtime).control, instance_id, action)
