# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operation waits outlive model turns, but never their durable waiting budget."""

# ruff: noqa: F811

from datetime import timedelta
from types import SimpleNamespace

import pytest

from geonemo.client.source_events import now
from geonemo.reference.orchestration.agent_service import execution
from geonemo.reference.orchestration.agent_service.api.agent_instances import _view
from geonemo.reference.orchestration.agent_service.client.agent_execution import (
    TaskDependency,
    TaskInput,
)
from geonemo.reference.orchestration.agent_service.events.wake_models import Wake
from geonemo.reference.orchestration.agent_service.execution_operations import ExecutionOperations
from test_agent_execution import assigned, commit_for, finish_run, system  # noqa: F401
from test_agent_instances import runtime  # noqa: F401


def wait(system, *, extra=(), state="waiting"):
    task = assigned(system)
    operation = system.execution.register_operation(system.instance.id, "example", "pending")
    system.runtime.execution_operations = SimpleNamespace(state=lambda operation: state)
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(
            task,
            "wait",
            checkpoint={"operation": operation, "cursor": "page:2"},
            dependencies=[*extra, TaskDependency(kind="operation", id=operation)],
        ),
    )
    finish_run(system, task)
    with system.events.transaction() as tx:
        return tx.task(task.id), operation


def advance(monkeypatch, timestamp):
    monkeypatch.setattr(execution, "now", lambda: timestamp)


@pytest.mark.parametrize("state", ["queued", "validating", "running", "waiting"])
def test_pending_operation_times_out_after_model_turn_ends(system, monkeypatch, state):
    task, operation = wait(system, state=state)
    system.runtime.vessel_detection_store = SimpleNamespace(
        get_run=lambda *args, **kwargs: SimpleNamespace(
            status=state, source=SimpleNamespace(collection=system.instance.collections[0])
        )
    )
    system.runtime.execution_operations = ExecutionOperations(system.runtime)
    with system.events.transaction() as tx:
        record = tx.operation(operation)
        record["kind"] = "detection"
        tx.operation_save(operation, record)
    assert system.runtime.agent_store.get_run(task.run_id).status.value == "succeeded"
    advance(monkeypatch, task.operation_deadlines[operation])
    system.execution.tick(system.platform)
    saved = system.execution.tasks(system.instance.id).items[0]
    assert saved.status == saved.outcome == "needs_attention"
    assert saved.reason == execution.OPERATION_WAIT_TIMEOUT
    assert saved.checkpoint == task.checkpoint and saved.dependencies == task.dependencies
    assert system.execution.summary(system.instance.id) == (False, {"needs_attention"})
    instance = system.runtime.agent_store.get_instance(system.instance.id)
    assert _view(system.runtime, instance).status == "needs_attention"
    assert "operation_deadlines" not in saved.model_dump()
    assert not system.runtime.agent_store.get_run(task.run_id).cancel_requested


def test_restart_serialization_and_registration_replay_cannot_extend_deadline(system, monkeypatch):
    task, operation = wait(system)
    deadline = task.operation_deadlines[operation]
    advance(monkeypatch, deadline - timedelta(seconds=1))
    with system.events.transaction() as tx:
        saved = tx.task(task.id)
        saved.lease_expires_at = deadline + timedelta(days=1)
        tx.task_save(execution.TaskRecord.model_validate_json(saved.model_dump_json()))
    assert (
        system.execution.register_operation(system.instance.id, "example", "pending") == operation
    )
    system.execution = execution.ExecutionService(system.runtime, system.events)
    system.runtime.settings.agent_operation_wait_seconds = 7200
    system.execution.tick(system.platform)
    assert system.execution.tasks(system.instance.id).items[0].status == "waiting"
    with system.events.transaction() as tx:
        assert tx.task(task.id).operation_deadlines[operation] == deadline
    advance(monkeypatch, deadline)
    system.execution.tick(system.platform)
    assert (
        system.execution.tasks(system.instance.id).items[0].reason
        == execution.OPERATION_WAIT_TIMEOUT
    )


def test_old_wait_is_anchored_to_original_checkpoint(system, monkeypatch):
    task, operation = wait(system)
    with system.events.transaction() as tx:
        saved = tx.task(task.id)
        saved.operation_deadlines = {}
        saved.updated_at = now() - timedelta(hours=2)
        tx.task_save(saved)
        record = tx.operation(operation)
        record.pop("created_at")
        tx.operation_save(operation, record)
    system.execution.tick(system.platform)
    assert (
        system.execution.tasks(system.instance.id).items[0].reason
        == execution.OPERATION_WAIT_TIMEOUT
    )


def test_wait_budget_includes_time_before_checkpoint_commit(system, monkeypatch):
    task = assigned(system)
    operation = system.execution.register_operation(system.instance.id, "example", "pending")
    system.runtime.execution_operations = SimpleNamespace(state=lambda operation: "waiting")
    with system.events.transaction() as tx:
        created = tx.operation(operation)["created_at"]
    advance(monkeypatch, now() + timedelta(minutes=30))
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(task, "wait", dependencies=[TaskDependency(kind="operation", id=operation)]),
    )
    with system.events.transaction() as tx:
        deadline = tx.task(task.id).operation_deadlines[operation]
    assert deadline == execution.datetime.fromisoformat(created) + timedelta(hours=1)


def test_completed_operation_does_not_timeout_while_event_or_timer_is_pending(system, monkeypatch):
    task, operation = wait(
        system,
        state="complete",
        extra=[
            TaskDependency(kind="event", event="manual"),
            TaskDependency(kind="timer", at=now() + timedelta(hours=3)),
        ],
    )
    advance(monkeypatch, task.operation_deadlines[operation] + timedelta(hours=1))
    system.execution.tick(system.platform)
    assert system.execution.tasks(system.instance.id).items[0].status == "waiting"


def test_timeout_still_applies_without_adapter_and_behind_event(system, monkeypatch):
    task, operation = wait(system, extra=[TaskDependency(kind="event", event="manual")])
    system.runtime.execution_operations = None
    advance(monkeypatch, task.operation_deadlines[operation])
    system.execution.tick(system.platform)
    assert (
        system.execution.tasks(system.instance.id).items[0].reason
        == execution.OPERATION_WAIT_TIMEOUT
    )
    with system.events.transaction() as tx:
        system.execution.wake(
            tx,
            system.instance,
            Wake(id="late", generation=1, cause="manual", deadline=now()),
            "Wake",
        )
    assert system.execution.tasks(system.instance.id).items[0].status == "needs_attention"


def test_completed_late_operation_resumes_with_same_checkpoint(system, monkeypatch):
    task, operation = wait(system)
    system.runtime.execution_operations.state = lambda operation: "complete"
    advance(monkeypatch, task.operation_deadlines[operation])
    system.execution.tick(system.platform)
    resumed = assigned(system)
    assert resumed.id == task.id and resumed.checkpoint == task.checkpoint
    assert resumed.lease_epoch > task.lease_epoch


def test_retry_renews_only_wait_and_rechecks_same_operation(system, monkeypatch):
    task, operation = wait(system)
    advance(monkeypatch, task.operation_deadlines[operation])
    system.execution.tick(system.platform)
    system.execution.control(system.instance.id, "retry")
    with system.events.transaction() as tx:
        retried = tx.task(task.id)
        assert retried.status == "waiting" and retried.dependencies == task.dependencies
        assert retried.checkpoint == task.checkpoint
        assert retried.operation_deadlines[operation] == execution.now() + timedelta(hours=1)
        assert list(tx.operations) == [operation]
    system.execution.tick(system.platform)
    assert system.execution.tasks(system.instance.id).items[0].status == "waiting"
    system.runtime.execution_operations.state = lambda operation: "complete"
    system.execution.tick(system.platform)
    assert assigned(system).checkpoint == task.checkpoint


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_owner_control_prevents_timeout_from_releasing_pause_or_stop(system, monkeypatch, action):
    task, operation = wait(system)
    system.execution.control(system.instance.id, action)
    advance(monkeypatch, task.operation_deadlines[operation])
    system.execution.tick(system.platform)
    page = system.execution.tasks(system.instance.id)
    assert page.paused and page.items[0].status == ("waiting" if action == "pause" else "cancelled")
    if action == "pause":
        system.execution.control(system.instance.id, "resume")
        system.execution.tick(system.platform)
        assert (
            system.execution.tasks(system.instance.id).items[0].reason
            == execution.OPERATION_WAIT_TIMEOUT
        )


def test_retry_transaction_failure_keeps_timeout_and_deadline(system, monkeypatch):
    task, operation = wait(system)
    advance(monkeypatch, task.operation_deadlines[operation])
    system.execution.tick(system.platform)
    save = system.events.task_save

    def interrupted(record):
        save(record)
        raise OSError("lost retry commit")

    with monkeypatch.context() as patch:
        patch.setattr(system.events, "task_save", interrupted)
        with pytest.raises(OSError, match="lost retry"):
            system.execution.control(system.instance.id, "retry")
    with system.events.transaction() as tx:
        saved = tx.task(task.id)
        assert saved.status == "needs_attention"
        assert saved.operation_deadlines == task.operation_deadlines
    system.execution.tick(system.platform)
    assert (
        system.execution.tasks(system.instance.id).items[0].reason
        == execution.OPERATION_WAIT_TIMEOUT
    )


def test_completed_old_operation_does_not_expire_new_operation(system, monkeypatch):
    task = assigned(system)
    old = system.execution.register_operation(system.instance.id, "example", "old")
    with system.events.transaction() as tx:
        record = tx.operation(old)
        record["created_at"] = (now() - timedelta(hours=2)).isoformat()
        tx.operation_save(old, record)
    pending = system.execution.register_operation(system.instance.id, "example", "new")
    system.runtime.execution_operations = SimpleNamespace(
        state=lambda op: "complete" if op["resource_id"] == "old" else "waiting"
    )
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(
            task,
            "wait",
            dependencies=[
                TaskDependency(kind="operation", id=old),
                TaskDependency(kind="operation", id=pending),
            ],
        ),
    )
    finish_run(system, task)
    assert system.execution.tasks(system.instance.id).items[0].status == "waiting"


def test_inspection_failure_cannot_prevent_timeout(system, monkeypatch):
    task, operation = wait(system)

    def unavailable(operation):
        raise OSError("inspection unavailable")

    system.runtime.execution_operations.state = unavailable
    system.execution.tick(system.platform)
    assert system.execution.tasks(system.instance.id).items[0].status == "waiting"
    advance(monkeypatch, task.operation_deadlines[operation])
    system.execution.tick(system.platform)
    assert (
        system.execution.tasks(system.instance.id).items[0].reason
        == execution.OPERATION_WAIT_TIMEOUT
    )


def test_retry_does_not_bypass_join_after_child_timeout(system, monkeypatch):
    initial = assigned(system)
    operation = system.execution.register_operation(system.instance.id, "example", "child")
    system.runtime.execution_operations = SimpleNamespace(state=lambda operation: "waiting")
    system.execution.commit(
        system.instance.id,
        initial.id,
        commit_for(
            initial,
            "continue",
            tasks=[
                TaskInput(
                    key="join",
                    input="Read child",
                    dependencies=[TaskDependency(kind="task", id="key:child")],
                ),
                TaskInput(
                    key="child",
                    input="Wait",
                    dependencies=[TaskDependency(kind="operation", id=operation)],
                ),
            ],
        ),
    )
    finish_run(system, initial)
    with system.events.transaction() as tx:
        child = next(task for task in tx.tasks(system.instance.id) if task.key == "child")
    advance(monkeypatch, child.operation_deadlines[operation])
    system.execution.tick(system.platform)
    system.execution.tick(system.platform)
    assert all(
        task.status == "needs_attention"
        for task in system.execution.tasks(system.instance.id).items
        if task.key in {"child", "join"}
    )
    system.execution.control(system.instance.id, "retry")
    system.execution.tick(system.platform)
    assert all(
        task.status == "waiting"
        for task in system.execution.tasks(system.instance.id).items
        if task.key in {"child", "join"}
    )
    system.runtime.execution_operations.state = lambda operation: "complete"
    system.execution.tick(system.platform)
    child = assigned(system)
    assert child.key == "child"
    system.execution.commit(system.instance.id, child.id, commit_for(child))
    finish_run(system, child)
    assert assigned(system).key == "join"


def test_follow_on_operation_wait_has_deadline_at_admission(system, monkeypatch):
    task = assigned(system)
    operation = system.execution.register_operation(system.instance.id, "example", "child")
    system.runtime.execution_operations = SimpleNamespace(state=lambda operation: "waiting")
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(
            task,
            "continue",
            tasks=[
                TaskInput(
                    key="child",
                    input="Wait",
                    dependencies=[TaskDependency(kind="operation", id=operation)],
                )
            ],
        ),
    )
    finish_run(system, task)
    with system.events.transaction() as tx:
        child = next(task for task in tx.tasks(system.instance.id) if task.key == "child")
    advance(monkeypatch, child.operation_deadlines[operation])
    system.execution.tick(system.platform)
    assert (
        next(
            task for task in system.execution.tasks(system.instance.id).items if task.key == "child"
        ).reason
        == execution.OPERATION_WAIT_TIMEOUT
    )
