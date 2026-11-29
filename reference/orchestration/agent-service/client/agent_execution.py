# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mission-independent durable task and explicit continuation contracts."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from geonemo.client._base import ServiceAreaClient
from geonemo.client._models import WireModel, path_identifier

EXECUTION_CONTRACT = "geonemo-agent-execution/v1"


class TaskDependency(WireModel):
    kind: Literal["task", "operation", "timer", "event"]
    id: str | None = Field(default=None, min_length=1, max_length=256)
    at: datetime | None = None
    event: Literal["catalog", "knowledge", "manual"] | None = None

    @model_validator(mode="after")
    def coherent(self):
        fields = {"task": {"id"}, "operation": {"id"}, "timer": {"at"}, "event": {"event"}}[
            self.kind
        ]
        if any(getattr(self, field) is not None for field in {"id", "at", "event"} - fields):
            raise ValueError("dependency fields must match its kind")
        if self.kind in {"task", "operation"} and not self.id:
            raise ValueError("task and operation dependencies require an exact ID")
        if self.kind == "timer" and (self.at is None or self.at.tzinfo is None):
            raise ValueError("timer dependencies require an aware timestamp")
        if self.kind == "event" and self.event is None:
            raise ValueError("event dependencies require an event type")
        return self


class TaskOutput(WireModel):
    label: str = Field(min_length=1, max_length=128)
    path: str = Field(min_length=1, max_length=2048, pattern=r"^/[^/\\].*")


class TaskInput(WireModel):
    key: str = Field(min_length=1, max_length=128)
    input: str = Field(min_length=1, max_length=100_000)
    checkpoint: dict[str, Any] = Field(default_factory=dict)
    dependencies: list[TaskDependency] = Field(default_factory=list, max_length=32)


class TaskAssignment(WireModel):
    assignment_token: str = Field(min_length=32, max_length=128)
    lease_epoch: int = Field(ge=1)


class TaskCommit(TaskAssignment):
    outcome: Literal["continue", "wait", "complete", "needs_attention"]
    checkpoint: dict[str, Any] = Field(default_factory=dict)
    tasks: list[TaskInput] = Field(default_factory=list, max_length=100)
    dependencies: list[TaskDependency] = Field(default_factory=list, max_length=32)
    receipts: list[str] = Field(default_factory=list, max_length=100)
    outputs: list[TaskOutput] = Field(default_factory=list, max_length=20)
    reason: str | None = Field(default=None, max_length=1024)
    event_selector: dict[str, Any] | None = None
    instance_checkpoint: dict[str, Any] | None = None

    @model_validator(mode="after")
    def bounded_commit(self):
        public = self.model_dump(mode="json", exclude={"assignment_token", "lease_epoch"})
        if self.assignment_token in json.dumps(public, allow_nan=False):
            raise ValueError("assignment tokens cannot be copied into durable task content")
        if len(json.dumps(self.model_dump(mode="json"), allow_nan=False).encode()) > 262_144:
            raise ValueError("task commit exceeds 256 KiB")
        if len({task.key for task in self.tasks}) != len(self.tasks):
            raise ValueError("follow-on task keys must be unique")
        if self.outcome == "wait" and not self.dependencies:
            raise ValueError("wait requires a dependency")
        if self.outcome != "wait" and self.dependencies:
            raise ValueError("only wait accepts task dependencies")
        if self.outcome == "continue" and not self.tasks:
            raise ValueError("continue requires follow-on work")
        if self.outcome == "needs_attention" and not self.reason:
            raise ValueError("needs_attention requires a reason")
        return self


class AgentTask(WireModel):
    id: str
    instance_id: str
    activation_id: str
    key: str
    input: str
    checkpoint: dict[str, Any] = Field(default_factory=dict)
    dependencies: list[TaskDependency] = Field(default_factory=list)
    status: Literal["ready", "running", "waiting", "complete", "needs_attention", "cancelled"] = (
        "ready"
    )
    outcome: str | None = None
    reason: str | None = None
    attempts: int = 0
    lease_epoch: int = 0
    run_id: str | None = None
    conversation_id: str | None = None
    retry_at: datetime | None = None
    receipts: list[str] = Field(default_factory=list)
    outputs: list[TaskOutput] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class TaskContext(AgentTask):
    execution_contract: Literal["geonemo-agent-execution/v1"] = EXECUTION_CONTRACT
    mission_input: str = ""
    instance_checkpoint: dict[str, Any] = Field(default_factory=dict)
    dependency_results: list[AgentTask] = Field(default_factory=list)


class TaskPage(WireModel):
    items: list[AgentTask]
    total: int
    paused: bool = False


class AgentExecutionClient(ServiceAreaClient):
    @staticmethod
    def _path(instance_id, task_id=None):
        path_identifier(instance_id, field_name="instance ID")
        base = f"/v1/agent-instances/{instance_id}/execution"
        if task_id is not None:
            path_identifier(task_id, field_name="task ID")
            base += f"/tasks/{task_id}"
        return base

    def tasks(self, instance_id: str, *, limit=50, offset=0) -> TaskPage:
        return self._transport.request_json(
            "GET",
            self._path(instance_id) + "/tasks",
            TaskPage,
            operation="agent tasks",
            params={"limit": limit, "offset": offset},
        )

    def context(self, instance_id: str, task_id: str, assignment: TaskAssignment) -> TaskContext:
        return self._transport.request_json(
            "POST",
            self._path(instance_id, task_id) + "/context",
            TaskContext,
            operation="task context",
            json=assignment.model_dump(mode="json"),
        )

    def commit(self, instance_id: str, task_id: str, commit: TaskCommit) -> AgentTask:
        return self._transport.request_json(
            "POST",
            self._path(instance_id, task_id) + "/commit",
            AgentTask,
            operation="task commit",
            json=commit.model_dump(mode="json"),
        )

    def control(self, instance_id: str, action: Literal["pause", "resume", "retry"]) -> TaskPage:
        return self._transport.request_json(
            "POST",
            self._path(instance_id) + "/" + action,
            TaskPage,
            operation="execution control",
        )
