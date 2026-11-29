# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable, mission-independent task scheduling under the event transaction lock."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import uuid
from datetime import datetime, timedelta

from pydantic import ConfigDict, Field

from geonemo.client.agent_runs import AgentTraceRelation
from geonemo.client.source_events import now
from geonemo.reference.orchestration.agent_service.client.agent_execution import (
    EXECUTION_CONTRACT,
    AgentTask,
    TaskCommit,
    TaskContext,
    TaskDependency,
    TaskInput,
)

from .models import DeploymentStatus, RunStatus
from .store import AgentConflictError, AgentNotFoundError

LIFECYCLE_TOOLS = {"agent_task_get", "agent_task_commit"}
RETIRED_MESSAGE = (
    "Specialized workflows are retired; stop this instance and relaunch with run conditions."
)
OPERATION_WAIT_TIMEOUT = "operation_wait_timeout"
logger = logging.getLogger(__name__)


class TaskRecord(AgentTask):
    assignment_token: str | None = None
    commit_digest: str | None = None
    committed_epoch: int | None = None
    consecutive_failures: int = 0
    lease_expires_at: datetime | None = None
    ancestry: list[str] = Field(default_factory=list)
    trace_relations: list[AgentTraceRelation] = Field(default_factory=list)
    input_digest: str | None = None
    resolved_dependencies: list[TaskDependency] = Field(default_factory=list)
    operation_deadlines: dict[str, datetime] = Field(default_factory=dict)
    model_config = ConfigDict(extra="forbid", frozen=False)


def public_task(record):
    return AgentTask.model_validate(record.model_dump(include=set(AgentTask.model_fields)))


class ExecutionService:
    def __init__(self, runtime, store):
        self.runtime, self.store = runtime, store
        offset = 0
        while True:
            instances, total = runtime.agent_store.list_instances(limit=100, offset=offset)
            for instance in instances:
                deployment = runtime.agent_store.get_deployment(instance.deployment_id)
                if instance.work_mode != "interactive" and deployment.status not in {
                    DeploymentStatus.STOPPED,
                    DeploymentStatus.EXPIRED,
                    DeploymentStatus.FAILED,
                }:
                    raise AgentConflictError("Upgrade preflight: " + RETIRED_MESSAGE)
            offset += len(instances)
            if offset >= total or not instances:
                break

    def durable(self, instance):
        return instance.execution_contract == EXECUTION_CONTRACT

    def _live(self, instance):
        deployment = self.runtime.agent_store.get_deployment(instance.deployment_id)
        return deployment.status == DeploymentStatus.HEALTHY and (
            deployment.expires_at is None or deployment.expires_at > now()
        )

    def _task(self, tx, instance_id, task_id):
        record = tx.task(task_id)
        if record is None or record.instance_id != instance_id:
            raise AgentNotFoundError("agent task was not found")
        return record

    def enqueue(self, tx, instance, task, *, activation_id, ancestry=(), validate=True):
        identifier = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"task:{instance.id}:{activation_id}:{task.key}")
        )
        existing = tx.task(identifier)
        input_digest = hashlib.sha256(task.model_dump_json().encode()).hexdigest()
        if existing:
            if existing.input_digest != input_digest:
                raise AgentConflictError("task identity was used for different input")
            return existing
        if validate:
            self._validate_dependencies(tx, instance, task.dependencies)
        timestamp = now()
        record = TaskRecord(
            id=identifier,
            instance_id=instance.id,
            activation_id=activation_id,
            key=task.key,
            input=task.input,
            checkpoint=task.checkpoint,
            dependencies=task.dependencies,
            ancestry=list(ancestry),
            input_digest=input_digest,
            status="waiting" if task.dependencies else "ready",
            created_at=timestamp,
            updated_at=timestamp,
        )
        self._operation_deadlines(tx, record, timestamp)
        tx.task_save(record)
        return record

    def submit(self, instance_id, message, key):
        instance = self.runtime.agent_store.get_instance(instance_id)
        if not self._live(instance):
            raise AgentConflictError("instance is not available for follow-up work")
        with self.store.transaction() as tx:
            control = tx.execution_control(instance.id)
            if control.get("stopped"):
                raise AgentConflictError("stopped execution cannot accept tasks")
            record = self.enqueue(
                tx, instance, TaskInput(key="user", input=message), activation_id="user:" + key
            )
            # A user reply acknowledges an input request, without bypassing pause.
            for old in tx.tasks(instance.id):
                if old.outcome == "needs_attention" and old.reason == "user_input_required":
                    old.status = "complete"
                    tx.task_save(old)
            return public_task(record)

    def _validate_dependencies(self, tx, instance, dependencies):
        policy = tx.state(instance.id).policy
        for dep in dependencies:
            if dep.kind == "task":
                self._task(tx, instance.id, dep.id)
            elif dep.kind == "operation":
                operation = tx.operation(dep.id)
                if not operation or operation["instance_id"] != instance.id:
                    raise AgentConflictError("operation is outside instance authority")
            elif dep.kind == "event":
                if dep.event == "catalog" and not policy.catalog_changes:
                    raise AgentConflictError("catalog events were not enabled by the owner")
                if dep.event == "knowledge" and not policy.gkb_project_changes:
                    raise AgentConflictError("knowledge events were not enabled by the owner")

    def _assigned(self, tx, instance, task_id, assignment):
        task = self._task(tx, instance.id, task_id)
        if (
            not self._live(instance)
            or tx.execution_control(instance.id).get("paused")
            or task.status != "running"
            or task.lease_epoch != assignment.lease_epoch
            or not task.assignment_token
            or not secrets.compare_digest(task.assignment_token, assignment.assignment_token)
            or task.lease_expires_at <= now()
        ):
            raise AgentConflictError("task is not assigned in this live execution lease")
        return task

    def context(self, instance_id, task_id, assignment):
        instance = self.runtime.agent_store.get_instance(instance_id)
        with self.store.transaction() as tx:
            task = self._assigned(tx, instance, task_id, assignment)
            return TaskContext(
                **public_task(task).model_dump(),
                mission_input=instance.initial_prompt,
                instance_checkpoint=tx.execution_control(instance.id).get("checkpoint", {}),
                dependency_results=[
                    public_task(self._task(tx, instance.id, dependency.id))
                    for dependency in task.resolved_dependencies
                    if dependency.kind == "task"
                ],
            )

    def commit(self, instance_id, task_id, commit: TaskCommit):
        instance = self.runtime.agent_store.get_instance(instance_id)
        digest = hashlib.sha256(
            json.dumps(
                commit.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        with self.store.transaction() as tx:
            task = self._task(tx, instance.id, task_id)
            if task.commit_digest:
                if task.commit_digest != digest:
                    raise AgentConflictError("task outcome was already committed differently")
                return public_task(task)
            task = self._assigned(tx, instance, task_id, commit)
            if commit.instance_checkpoint is not None:
                control = tx.execution_control(instance.id)
                control["checkpoint"] = commit.instance_checkpoint
                tx.execution_control_save(instance.id, control)
            if commit.event_selector is not None:
                from .events.selectors import validate_selector

                selector = validate_selector(commit.event_selector)
                control = tx.execution_control(instance.id)
                control["event_selector"] = selector
                tx.execution_control_save(instance.id, control)
            self._validate_dependencies(tx, instance, commit.dependencies)
            for receipt in commit.receipts:
                operation = tx.operation(receipt)
                if not operation or operation["instance_id"] != instance.id:
                    raise AgentConflictError("receipt is outside instance authority")
            # Admit the whole batch before saving the page/checkpoint. Rollback
            # leaves both unchanged if any child fails validation.
            specifications = []
            for child in commit.tasks:
                dependencies = []
                for dependency in child.dependencies:
                    if dependency.kind == "task" and dependency.id.startswith("key:"):
                        key = dependency.id[4:]
                        if key not in {entry.key for entry in commit.tasks}:
                            raise AgentConflictError("unknown follow-on task key")
                        dependency = dependency.model_copy(
                            update={
                                "id": str(
                                    uuid.uuid5(
                                        uuid.NAMESPACE_URL,
                                        f"task:{instance.id}:{task.activation_id}:{key}",
                                    )
                                )
                            }
                        )
                    dependencies.append(dependency)
                specifications.append(child.model_copy(update={"dependencies": dependencies}))
            children = [
                self.enqueue(
                    tx,
                    instance,
                    child,
                    activation_id=task.activation_id,
                    ancestry=task.ancestry,
                    validate=False,
                )
                for child in specifications
            ]
            for child in children:
                self._validate_dependencies(tx, instance, child.dependencies)
                inherited = list(task.trace_relations)
                if task.run_id:
                    inherited.append(
                        AgentTraceRelation(work_item_id=task.id, predecessor_run_id=task.run_id)
                    )
                relations = {r.model_dump_json(): r for r in [*child.trace_relations, *inherited]}
                child.trace_relations = list(relations.values())
                tx.task_save(child)

            def visit(identifier, ancestors):
                if identifier in ancestors or len(ancestors) > 100:
                    raise AgentConflictError("task dependency cycle or excessive depth")
                current = self._task(tx, instance.id, identifier)
                for dependency in current.dependencies:
                    if dependency.kind == "task":
                        visit(dependency.id, ancestors | {identifier})

            for child in children:
                visit(child.id, set())
            if any(child.id == task.id for child in children):
                raise AgentConflictError("a task cannot enqueue itself")
            task.checkpoint, task.outcome, task.reason = (
                commit.checkpoint,
                commit.outcome,
                commit.reason,
            )
            task.dependencies, task.receipts = commit.dependencies, commit.receipts
            task.outputs = commit.outputs
            task.status = {
                "continue": "complete",
                "complete": "complete",
                "wait": "waiting",
                "needs_attention": "needs_attention",
            }[commit.outcome]
            task.commit_digest, task.committed_epoch = digest, task.lease_epoch
            task.consecutive_failures = 0
            task.updated_at = now()
            self._operation_deadlines(tx, task, task.updated_at)
            tx.task_save(task)
            return public_task(task)

    def tasks(self, instance_id, *, limit=50, offset=0):
        from geonemo.reference.orchestration.agent_service.client.agent_execution import TaskPage

        self.runtime.agent_store.get_instance(instance_id)
        with self.store.transaction() as tx:
            rows = tx.tasks(instance_id)
            return TaskPage(
                items=[public_task(task) for task in rows[offset : offset + limit]],
                total=len(rows),
                paused=bool(tx.execution_control(instance_id).get("paused")),
            )

    def control(self, instance_id, action):
        instance = self.runtime.agent_store.get_instance(instance_id)
        if not self.durable(instance):
            raise AgentConflictError("this release does not support durable execution controls")
        with self.store.transaction() as tx:
            control = tx.execution_control(instance_id)
            if action != "stop" and (control.get("stopped") or not self._live(instance)):
                raise AgentConflictError("terminal executions cannot resume")
            if action in {"pause", "stop"}:
                control["paused"] = True
                if action == "stop":
                    control["stopped"] = True
                for task in tx.tasks(instance_id):
                    if task.status == "running":
                        self.runtime.agent_store.request_run_cancel(task.run_id)
                        task.assignment_token = None
                        task.lease_epoch += 1
                        task.status = "ready" if action == "pause" else "cancelled"
                        tx.task_save(task)
                    elif action == "stop" and task.status in {"ready", "waiting"}:
                        task.status = "cancelled"
                        tx.task_save(task)
            elif action in {"resume", "retry"}:
                control["paused"] = False
                if action == "retry":
                    for task in tx.tasks(instance_id):
                        if task.status == "needs_attention":
                            retry_wait = task.reason in {
                                OPERATION_WAIT_TIMEOUT,
                                "operation_failed",
                                "dependency_failed",
                            } and bool(task.dependencies)
                            task.status, task.attempts, task.reason = "ready", 0, None
                            if retry_wait:
                                # Recheck the existing resource before giving the
                                # checkpoint back to a model. Never resubmit it.
                                task.status, task.outcome = "waiting", "wait"
                                task.operation_deadlines = {}
                                self._operation_deadlines(tx, task, now(), retry=True)
                            task.updated_at = now()
                            task.commit_digest = None
                            task.consecutive_failures = 0
                            tx.task_save(task)
                state = tx.state(instance_id)
                state.operator_required = False
                tx.save(instance_id, state)
            else:
                raise ValueError("unknown execution control")
            tx.execution_control_save(instance_id, control)
        return self.tasks(instance_id)

    def summary(self, instance_id):
        with self.store.transaction() as tx:
            return (
                bool(tx.execution_control(instance_id).get("paused")),
                {task.status for task in tx.tasks(instance_id)},
            )

    def quiescent(self, instance, tx=None):
        if tx is None:
            with self.store.transaction() as session:
                return self.quiescent(instance, session)
        tasks = tx.tasks(instance.id)
        return (
            not any(t.status in {"ready", "running"} for t in tasks),
            any(t.status == "needs_attention" for t in tasks),
        )

    def waiting(self, instance, tx):
        return any(t.status == "waiting" for t in tx.tasks(instance.id))

    def wake(self, tx, instance, wake, input, *, trace_relations=()):
        # Event waits resume their existing checkpoint. Other missions receive
        # a new activation, containing context rather than prescribed procedures.
        event_kind = {
            "catalog.record.changed.v1": "catalog",
            "gkb.project.changed.v1": "knowledge",
        }.get(wake.cause, "manual" if wake.cause == "manual" else None)
        resumed = None
        for task in tx.tasks(instance.id):
            if task.status == "waiting" and any(
                dep.kind == "event" and dep.event == event_kind for dep in task.dependencies
            ):
                matched = [
                    dep
                    for dep in task.dependencies
                    if dep.kind == "event" and dep.event == event_kind
                ]
                task.resolved_dependencies.extend(matched)
                task.dependencies = [dep for dep in task.dependencies if dep not in matched]
                task.ancestry = sorted(set(task.ancestry) | set(wake.ancestry))
                task.status = "waiting" if task.dependencies else "ready"
                if not task.dependencies:
                    task.commit_digest = None
                tx.task_save(task)
                resumed = task
        task = resumed or self.enqueue(
            tx,
            instance,
            TaskInput(key="wake", input=input),
            activation_id=wake.id,
            ancestry=wake.ancestry,
        )
        relations = {r.model_dump_json(): r for r in [*task.trace_relations, *trace_relations]}
        task.trace_relations = list(relations.values())
        tx.task_save(task)
        return task

    # Work a durable task waits on, which the toolkit's APIs record through the
    # orchestration port (orchestration.py, decision P213).

    def register_operation(self, instance_id, kind, resource_id, *, receipt=None):
        identifier = kind + ":" + instance_id + ":" + resource_id
        with self.store.transaction() as tx:
            existing = tx.operation(identifier)
            if existing and existing["instance_id"] != instance_id:
                raise AgentConflictError("operation belongs to another instance")
            if existing and receipt is not None and existing.get("receipt") not in (None, receipt):
                raise AgentConflictError("operation receipt was already committed differently")
            tx.operation_save(
                identifier,
                {
                    "instance_id": instance_id,
                    "kind": kind,
                    "resource_id": resource_id,
                    "receipt": receipt if receipt is not None else (existing or {}).get("receipt"),
                    "created_at": (existing or {}).get("created_at") or now().isoformat(),
                },
            )
        return identifier

    def _operation_deadlines(self, tx, task, timestamp, *, retry=False):
        deadlines = {}
        for dependency in task.dependencies:
            if dependency.kind != "operation":
                continue
            deadline = task.operation_deadlines.get(dependency.id)
            if deadline is None:
                operation = tx.operation(dependency.id)
                started = (operation or {}).get("created_at")
                anchor = timestamp
                if started and not retry:
                    anchor = min(anchor, datetime.fromisoformat(started))
                deadline = anchor + timedelta(
                    seconds=self.runtime.settings.agent_operation_wait_seconds
                )
            deadlines[dependency.id] = deadline
        task.operation_deadlines = deadlines

    def _dependencies_ready(self, tx, task):
        # Older records have no deadline. Anchor their budget to the original
        # checkpoint, rather than the time this controller recovers it.
        self._operation_deadlines(tx, task, task.updated_at)
        ready = True
        for dep in task.dependencies:
            if dep.kind == "event":
                ready = False
            if dep.kind == "timer" and dep.at > now():
                ready = False
            if dep.kind == "task":
                other = self._task(tx, task.instance_id, dep.id)
                if other.status in {"needs_attention", "cancelled"}:
                    task.status, task.reason = "needs_attention", "dependency_failed"
                    return False
                if other.status != "complete":
                    ready = False
            if dep.kind == "operation":
                operation = tx.operation(dep.id)
                adapter = getattr(self.runtime, "execution_operations", None)
                state = "waiting"
                if adapter is not None:
                    try:
                        state = adapter.state(operation)
                    except (AgentConflictError, AgentNotFoundError):
                        state = "failed"
                    except Exception:
                        # Inspection outages must not roll back the timeout or
                        # prevent other instances from making progress.
                        logger.warning("Unable to inspect operation %s", dep.id, exc_info=True)
                if state == "failed":
                    task.status, task.reason = "needs_attention", "operation_failed"
                    return False
                if state != "complete":
                    if now() >= task.operation_deadlines[dep.id]:
                        task.status = task.outcome = "needs_attention"
                        task.reason = OPERATION_WAIT_TIMEOUT
                        task.updated_at = now()
                        return False
                    ready = False
        return ready

    def tick(self, platform):
        agents = self.runtime.agent_store
        offset = 0
        while True:
            instances, total = agents.list_instances(limit=100, offset=offset)
            for instance in instances:
                initial_run_id = None
                if not self.durable(instance):
                    continue
                if not self._live(instance):
                    deployment = agents.get_deployment(instance.deployment_id)
                    if deployment.status in {
                        DeploymentStatus.STOPPING,
                        DeploymentStatus.STOPPED,
                        DeploymentStatus.EXPIRED,
                        DeploymentStatus.FAILED,
                    } or (deployment.expires_at and deployment.expires_at <= now()):
                        self.control(instance.id, "stop")
                    continue
                with self.store.transaction() as tx:
                    control = tx.execution_control(instance.id)
                    if control.get("paused") or control.get("stopped"):
                        continue
                    if instance.run_immediately:
                        initial = self.enqueue(
                            tx,
                            instance,
                            TaskInput(key="initial", input=instance.initial_prompt),
                            activation_id="initial",
                        )
                    else:
                        initial = None
                    tasks = tx.tasks(instance.id)
                    for task in tasks:
                        if task.status == "waiting":
                            if self._dependencies_ready(tx, task):
                                task.resolved_dependencies.extend(task.dependencies)
                                task.status, task.dependencies, task.commit_digest = (
                                    "ready",
                                    [],
                                    None,
                                )
                            tx.task_save(task)
                        if task.run_id:
                            run = agents.get_run(task.run_id)
                            if run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
                                if task.status == "running" and task.lease_expires_at <= now():
                                    agents.request_run_cancel(run.id)
                                continue
                            if task.conversation_id:
                                conversation = agents.get_conversation(task.conversation_id)
                                if not conversation.closed_at:
                                    agents.begin_conversation_close(conversation.id)
                                    if conversation.platform_session_name:
                                        platform.close_session(conversation.platform_session_name)
                                    agents.complete_conversation_close(conversation.id)
                            if task.status == "running" and not task.commit_digest:
                                task.consecutive_failures += 1
                                task.status = (
                                    "needs_attention" if task.consecutive_failures >= 3 else "ready"
                                )
                                task.reason = "task_outcome_missing"
                                task.assignment_token = None
                                task.retry_at = now() + timedelta(seconds=30)
                                tx.task_save(task)
                    # A committed outcome is durable before its session shuts
                    # down. Never overlap that session with another task.
                    if any(
                        agents.instance_active_run(instance.id, status=status)
                        for status in (RunStatus.RUNNING, RunStatus.QUEUED)
                    ):
                        continue
                    if any(task.status == "needs_attention" for task in tx.tasks(instance.id)):
                        continue
                    ready = next(
                        (
                            task
                            for task in tx.tasks(instance.id)
                            if task.status in {"ready", "running"}
                            and (task.retry_at is None or task.retry_at <= now())
                        ),
                        None,
                    )
                    if ready is None:
                        continue
                    if ready.status == "ready":
                        if ready.run_id:
                            previous = AgentTraceRelation(
                                work_item_id=ready.id, predecessor_run_id=ready.run_id
                            )
                            if previous not in ready.trace_relations:
                                ready.trace_relations.append(previous)
                        ready.status, ready.attempts = "running", ready.attempts + 1
                        ready.lease_epoch += 1
                        ready.assignment_token = secrets.token_hex(32)
                        ready.lease_expires_at = now() + timedelta(seconds=3660)
                        ready.conversation_id = str(
                            uuid.uuid5(
                                uuid.NAMESPACE_URL, f"task-session:{ready.id}:{ready.lease_epoch}"
                            )
                        )
                        ready.run_id = None
                        tx.task_save(ready)
                    # Cross-store enqueue is idempotent; saved assignment intent
                    # replays after interruption, rather than issuing a new task.
                    conversation = agents.create_conversation(
                        agent_id=instance.agent_id,
                        deployment_id=instance.deployment_id,
                        project_id=instance.project_id,
                        title="Agent task",
                        conversation_id=ready.conversation_id,
                    )
                    descriptor = {
                        "execution_contract": EXECUTION_CONTRACT,
                        "task_id": ready.id,
                        "assignment_token": ready.assignment_token,
                        "lease_epoch": ready.lease_epoch,
                        "input": ready.input,
                    }
                    run = agents.create_run(
                        conversation.id,
                        json.dumps(descriptor),
                        idempotency_key=f"task:{ready.id}:{ready.lease_epoch}",
                        trace_relations=[
                            *ready.trace_relations,
                            AgentTraceRelation(
                                workflow_execution_id=str(
                                    uuid.uuid5(
                                        uuid.NAMESPACE_URL,
                                        f"geonemo:activation:{instance.id}:{ready.activation_id}",
                                    )
                                ),
                                work_item_id=ready.id,
                            ),
                        ],
                    )
                    ready.run_id = run.id
                    tx.task_save(ready)
                    if initial and ready.id == initial.id and not instance.initial_run_id:
                        initial_run_id = run.id
                # New task rows hold a foreign-key lock on the instance. Updating
                # its projection in a separate store connection must follow commit.
                if initial_run_id:
                    agents.update_instance(instance.id, initial_run_id=initial_run_id)
            offset += len(instances)
            if offset >= total:
                break
