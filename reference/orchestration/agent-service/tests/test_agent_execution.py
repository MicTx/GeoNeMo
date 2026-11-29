# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline acceptance for durable continuations independent of any EO mission."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from geonemo.client.source_events import now
from geonemo.reference.orchestration.agent_service.client.agent_execution import (
    EXECUTION_CONTRACT,
    TaskAssignment,
    TaskCommit,
    TaskDependency,
    TaskInput,
)
from geonemo.reference.orchestration.agent_service.controller import AgentController
from geonemo.reference.orchestration.agent_service.events.store import MemoryEventStore
from geonemo.reference.orchestration.agent_service.events.wake_models import WakePolicy
from geonemo.reference.orchestration.agent_service.events.wakes import WakeService
from geonemo.reference.orchestration.agent_service.execution import ExecutionService
from geonemo.reference.orchestration.agent_service.models import RunStatus
from geonemo.reference.orchestration.agent_service.store import AgentConflictError
from test_agent_instances import Platform, launch, runtime  # noqa: F401


@pytest.fixture
def system(runtime):  # noqa: F811
    runtime.settings.agent_event_wakes_enabled = True
    events = MemoryEventStore()
    runtime.agent_wakes = WakeService(runtime, events)
    runtime.agent_execution = ExecutionService(runtime, events)
    instance = launch(runtime)
    runtime.agent_store.instances[instance.id].execution_contract = EXECUTION_CONTRACT
    platform = Platform()
    controller = AgentController(runtime.agent_store, platform, execution=runtime.agent_execution)
    controller.process_once(execute_runs=False)
    return SimpleNamespace(
        runtime=runtime,
        events=events,
        execution=runtime.agent_execution,
        instance=instance,
        controller=controller,
        platform=platform,
    )


def assigned(system):
    with system.events.transaction() as tx:
        return next(t for t in tx.tasks(system.instance.id) if t.status == "running")


def commit_for(task, outcome="complete", **kwargs):
    return TaskCommit(
        assignment_token=task.assignment_token,
        lease_epoch=task.lease_epoch,
        outcome=outcome,
        **kwargs,
    )


def finish_run(system, task, status=RunStatus.SUCCEEDED):
    with system.runtime.agent_store.owned_run() as run:
        assert run.id == task.run_id
        if status == RunStatus.SUCCEEDED:
            system.runtime.agent_store.complete_run(
                task.run_id,
                content="Done",
                platform_session_id="test",
                trace_id=None,
                trace_url=None,
            )
        else:
            system.runtime.agent_store.fail_run(task.run_id, error="Interrupted")
    system.execution.tick(system.platform)


def test_plain_non_eo_task_explicitly_commits_and_queues_fresh_session(system):
    task = assigned(system)
    first = system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(
            task,
            "continue",
            checkpoint={"opaque_business_cursor": "page:2"},
            tasks=[TaskInput(key="page:2", input="Continue the audit")],
        ),
    )
    assert first.checkpoint == {"opaque_business_cursor": "page:2"}
    # A committed tool call followed by a failed model turn is still complete.
    finish_run(system, task, RunStatus.FAILED)
    second = assigned(system)
    assert second.id != task.id and second.conversation_id != task.conversation_id
    assert system.runtime.agent_store.get_conversation(task.conversation_id).closed_at


def test_replay_and_conflicting_commit(system):
    task = assigned(system)
    commit = commit_for(task)
    result = system.execution.commit(system.instance.id, task.id, commit)
    assert system.execution.commit(system.instance.id, task.id, commit) == result
    with pytest.raises(AgentConflictError, match="differently"):
        system.execution.commit(
            system.instance.id, task.id, commit_for(task, checkpoint={"changed": 1})
        )


def test_operation_receipts_cannot_change_on_replay(system):
    operation = system.execution.register_operation(
        system.instance.id, "example", "receipt", receipt={"result": "original"}
    )
    assert (
        system.execution.register_operation(system.instance.id, "example", "receipt") == operation
    )
    with pytest.raises(AgentConflictError, match="differently"):
        system.execution.register_operation(
            system.instance.id, "example", "receipt", receipt={"result": "changed"}
        )


def test_workload_cannot_cross_instance_scope_or_control_its_owner(system):
    from geonemo.core.access.security import Principal
    from test_agent_private_access import _workload

    task = assigned(system)
    principal = Principal(
        "owner",
        frozenset({"services:read"}),
        deployment_id=system.instance.deployment_id,
        grant={
            "project_id": system.instance.project_id,
            "collections": ["north"],
            "tools": ["agent_task_get", "agent_task_commit", "catalog_scan"],
        },
    )
    headers = [
        (b"x-geonemo-project-id", system.instance.project_id.encode()),
        (b"x-geonemo-task-id", task.id.encode()),
        (b"x-geonemo-assignment-token", task.assignment_token.encode()),
        (b"x-geonemo-lease-epoch", str(task.lease_epoch).encode()),
    ]

    def request(path, *, method="POST", selected_headers=None, path_params=None):
        return Request(
            {
                "type": "http",
                "method": method,
                "path": path,
                "query_string": b"",
                "headers": headers if selected_headers is None else selected_headers,
                "path_params": path_params or {},
            }
        )

    _workload(request("/v1/catalog/scan"), system.runtime, principal, {"collection": "north"})
    for forbidden in [
        request("/v1/catalog/scan", selected_headers=headers[:1]),
        request(
            "/v1/agent-instances/foreign/execution/tasks/task/context",
            path_params={"instance_id": launch(system.runtime, key="foreign").id},
        ),
        request(
            f"/v1/agent-instances/{system.instance.id}/execution/pause",
            path_params={"instance_id": system.instance.id},
        ),
    ]:
        with pytest.raises(HTTPException) as caught:
            _workload(forbidden, system.runtime, principal, {"collection": "north"})
        assert caught.value.status_code == 403
    with pytest.raises(HTTPException) as caught:
        _workload(request("/v1/catalog/scan"), system.runtime, principal, {"collection": "south"})
    assert caught.value.status_code == 403


def test_failed_operation_is_visible_even_with_an_unsatisfied_event(system):
    task = assigned(system)
    operation = system.execution.register_operation(system.instance.id, "example", "failed")
    system.runtime.execution_operations = SimpleNamespace(state=lambda operation: "failed")
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(
            task,
            "wait",
            dependencies=[
                TaskDependency(kind="event", event="manual"),
                TaskDependency(kind="operation", id=operation),
            ],
        ),
    )
    finish_run(system, task)
    assert system.execution.tasks(system.instance.id).items[0].status == "needs_attention"


def test_atomic_batch_failure_preserves_checkpoint_and_children(system):
    task = assigned(system)
    with pytest.raises(AgentConflictError, match="outside instance"):
        system.execution.commit(
            system.instance.id,
            task.id,
            commit_for(
                task,
                "continue",
                checkpoint={"cursor": "advanced"},
                tasks=[
                    TaskInput(key="valid", input="First child"),
                    TaskInput(
                        key="bad",
                        input="Second child",
                        dependencies=[TaskDependency(kind="operation", id="unowned")],
                    ),
                ],
            ),
        )
    assert len(system.execution.tasks(system.instance.id).items) == 1
    assert assigned(system).checkpoint == {}


def test_pause_fences_tokens_and_keeps_user_messages_queued(system):
    task = assigned(system)
    system.execution.control(system.instance.id, "pause")
    with pytest.raises(AgentConflictError, match="live execution lease"):
        system.execution.commit(system.instance.id, task.id, commit_for(task))
    system.execution.submit(system.instance.id, "Additional context", "reply")
    assert system.execution.tasks(system.instance.id).paused
    assert system.execution.tasks(system.instance.id).total == 2


def test_missing_outcome_retries_three_times_with_new_fenced_leases(system):
    initial = assigned(system)
    for attempt in range(3):
        task = assigned(system)
        finish_run(system, task, RunStatus.FAILED)
        with system.events.transaction() as tx:
            saved = tx.task(task.id)
            if attempt < 2:
                assert saved.status == "ready"
                saved.retry_at = now() - timedelta(seconds=1)
                tx.task_save(saved)
        system.execution.tick(system.platform)
    failed = system.execution.tasks(system.instance.id).items[0]
    assert failed.status == "needs_attention" and failed.attempts == 3
    with pytest.raises(AgentConflictError):
        system.execution.context(
            system.instance.id,
            initial.id,
            TaskAssignment(
                assignment_token=initial.assignment_token,
                lease_epoch=initial.lease_epoch,
            ),
        )


def test_operation_completed_before_wait_registration_resumes_checkpoint(system):
    task = assigned(system)
    identifier = system.execution.register_operation(system.instance.id, "example", "ready")
    system.runtime.execution_operations = SimpleNamespace(state=lambda operation: "complete")
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(
            task,
            "wait",
            checkpoint={"step": "publish"},
            dependencies=[TaskDependency(kind="operation", id=identifier)],
        ),
    )
    finish_run(system, task)
    resumed = assigned(system)
    assert resumed.id == task.id and resumed.checkpoint == {"step": "publish"}
    assert resumed.lease_epoch > task.lease_epoch


def test_event_wait_cannot_expand_owner_subscriptions(system):
    task = assigned(system)
    with pytest.raises(AgentConflictError, match="not enabled"):
        system.execution.commit(
            system.instance.id,
            task.id,
            commit_for(
                task,
                "wait",
                dependencies=[TaskDependency(kind="event", event="knowledge")],
            ),
        )


def test_sleep_and_timer_wake_without_model_polling(system):
    task = assigned(system)
    system.execution.commit(system.instance.id, task.id, commit_for(task))
    finish_run(system, task)
    system.runtime.agent_wakes.configure(
        system.instance.id,
        WakePolicy(
            wake_at=now() - timedelta(seconds=1),
            interval_seconds=60,
        ),
        catch_up=False,
    )
    system.runtime.agent_wakes.tick()
    state = system.runtime.agent_wakes.state(system.instance.id)
    assert state.timer_fired_at and state.active
    count = system.execution.tasks(system.instance.id).total
    system.runtime.agent_wakes._next_poll = 0
    system.runtime.agent_wakes.tick()
    assert system.execution.tasks(system.instance.id).total == count


def test_private_tokens_are_not_in_task_monitoring(system):
    task = assigned(system)
    assert task.assignment_token not in system.execution.tasks(system.instance.id).model_dump_json()


def test_waiting_checkpoint_survives_store_serialization(system):
    from geonemo.reference.orchestration.agent_service.execution import TaskRecord

    task = assigned(system)
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(
            task,
            "wait",
            dependencies=[TaskDependency(kind="timer", at=now() + timedelta(hours=1))],
            checkpoint={"cursor": "opaque"},
        ),
    )
    with system.events.transaction() as tx:
        saved = tx.task(task.id)
        tx.task_save(TaskRecord.model_validate_json(saved.model_dump_json()))
    finish_run(system, task)
    assert system.execution.tasks(system.instance.id).items[0].status == "waiting"


def test_follow_on_dependencies_wait_and_expose_committed_results(system):
    initial = assigned(system)
    system.execution.commit(
        system.instance.id,
        initial.id,
        commit_for(
            initial,
            "continue",
            tasks=[
                TaskInput(
                    key="join",
                    input="Read the output",
                    dependencies=[TaskDependency(kind="task", id="key:child")],
                ),
                TaskInput(key="child", input="Produce output"),
            ],
        ),
    )
    finish_run(system, initial)
    child = assigned(system)
    assert child.key == "child"
    assert (
        next(t for t in system.execution.tasks(system.instance.id).items if t.key == "join").status
        == "waiting"
    )
    system.execution.commit(
        system.instance.id, child.id, commit_for(child, checkpoint={"output": "canonical:123"})
    )
    finish_run(system, child)
    joined = assigned(system)
    assert joined.key == "join"
    context = system.execution.context(
        system.instance.id,
        joined.id,
        TaskAssignment(assignment_token=joined.assignment_token, lease_epoch=joined.lease_epoch),
    )
    assert context.dependency_results[0].checkpoint == {"output": "canonical:123"}


def test_dependency_cycle_rolls_back_whole_batch(system):
    task = assigned(system)
    with pytest.raises(AgentConflictError, match="cycle"):
        system.execution.commit(
            system.instance.id,
            task.id,
            commit_for(
                task,
                "continue",
                tasks=[
                    TaskInput(
                        key="a", input="A", dependencies=[TaskDependency(kind="task", id="key:b")]
                    ),
                    TaskInput(
                        key="b", input="B", dependencies=[TaskDependency(kind="task", id="key:a")]
                    ),
                ],
            ),
        )
    assert system.execution.tasks(system.instance.id).total == 1


def test_event_does_not_bypass_unfinished_operation_dependency(system):
    task = assigned(system)
    identifier = system.execution.register_operation(system.instance.id, "example", "pending")
    system.runtime.execution_operations = SimpleNamespace(state=lambda operation: "waiting")
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(
            task,
            "wait",
            dependencies=[
                TaskDependency(kind="event", event="manual"),
                TaskDependency(kind="operation", id=identifier),
            ],
        ),
    )
    finish_run(system, task)
    from geonemo.reference.orchestration.agent_service.events.wake_models import Wake

    with system.events.transaction() as tx:
        system.execution.wake(
            tx,
            system.instance,
            Wake(id="wake:test", generation=1, cause="manual", deadline=now()),
            "Wake",
        )
    system.execution.tick(system.platform)
    saved = system.execution.tasks(system.instance.id).items[0]
    assert saved.status == "waiting" and len(saved.dependencies) == 1


def test_upgrade_preflight_rejects_active_legacy_instance(system):
    system.runtime.agent_store.instances[system.instance.id].work_mode = "collection_vessel_reports"
    with pytest.raises(AgentConflictError, match="Upgrade preflight"):
        ExecutionService(system.runtime, system.events)


def test_expiry_fences_task_and_preserves_history(system):
    task = assigned(system)
    system.runtime.agent_store.deployments[system.instance.deployment_id].expires_at = (
        now() - timedelta(seconds=1)
    )
    system.execution.tick(system.platform)
    assert system.execution.tasks(system.instance.id).items[0].status == "cancelled"
    with pytest.raises(AgentConflictError):
        system.execution.commit(system.instance.id, task.id, commit_for(task))


def test_assignment_token_cannot_leak_into_public_checkpoint(system):
    from pydantic import ValidationError

    task = assigned(system)
    with pytest.raises(ValidationError, match="cannot be copied"):
        commit_for(task, checkpoint={"token": task.assignment_token})


def test_continuations_share_activation_membership_and_keep_causal_run(system):
    import uuid

    task = assigned(system)
    first = system.runtime.agent_store.get_run(task.run_id)
    original = system.runtime.agent_store.run_trace_relations(first.id)
    membership = original[0].workflow_execution_id
    assert uuid.UUID(membership)
    system.execution.commit(
        system.instance.id,
        task.id,
        commit_for(task, "continue", tasks=[TaskInput(key="next", input="Continue")]),
    )
    finish_run(system, task)
    child = assigned(system)
    second = system.runtime.agent_store.get_run(child.run_id)
    assert second.trace_context.workflow_execution_ids == first.trace_context.workflow_execution_ids
    assert second.conversation_id != first.conversation_id
    relations = system.runtime.agent_store.run_trace_relations(second.id)
    assert any(r.predecessor_run_id == first.id for r in relations)
    assert any(
        r.workflow_execution_id == membership and r.work_item_id == child.id for r in relations
    )


def test_merged_wake_memberships_survive_generic_task_dispatch(system):
    import uuid

    from geonemo.client.agent_runs import AgentTraceRelation
    from geonemo.reference.orchestration.agent_service.events.wake_models import Wake

    first = assigned(system)
    system.execution.commit(system.instance.id, first.id, commit_for(first))
    finish_run(system, first)
    source_a, source_b = str(uuid.uuid4()), str(uuid.uuid4())
    wake = Wake(
        id=str(uuid.uuid4()),
        cause="manual",
        event_ids=[],
        ancestry=[],
        generation=1,
        deadline=now(),
    )
    relations = [
        AgentTraceRelation(workflow_execution_id=source_a, predecessor_run_id=first.run_id),
        AgentTraceRelation(workflow_execution_id=source_b),
    ]
    with system.events.transaction() as tx:
        system.execution.wake(tx, system.instance, wake, "Continue", trace_relations=relations)
    system.execution.tick(system.platform)
    task = assigned(system)
    run = system.runtime.agent_store.get_run(task.run_id)
    assert {source_a, source_b} < set(run.trace_context.workflow_execution_ids)
    assert any(
        r.predecessor_run_id == first.run_id
        for r in system.runtime.agent_store.run_trace_relations(run.id)
    )
