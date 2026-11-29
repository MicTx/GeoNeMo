# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline acceptance tests for independent launches and persistent sessions."""

# The upgrade rehearsal (ci/server/upgrade_rehearsal.py) imports this module inside the
# previous release's image, which only has the old geonemo_services names. Keep them until
# the alias is removed (decision P63).

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from geonemo_services.agents.controller import AgentController
from geonemo_services.agents.models import (
    AgentLifecycle,
    DeploymentStatus,
    RunStatus,
)
from geonemo_services.agents.store import AgentConflictError
from geonemo_services.api.agent_definitions import (
    CopyAgentDefinitionRequest,
    SaveAgentDefinitionRequest,
    copy_agent_definition,
    get_agent_definition,
)
from geonemo_services.api.agent_instances import (
    InstanceMetadata,
    LaunchAgentInstanceRequest,
    get_instance,
    instance_history,
    list_instances,
    stop_instance,
    submit_task,
    update_instance,
)
from geonemo_services.api.agent_instances import (
    launch_instance as _launch_instance,
)
from geonemo_services.api.agents import CreateRunRequest
from geonemo_services.config import Settings
from geonemo_services.telemetry.agent_monitoring import MemoryAgentMonitoringStore
from test_agent_hosting import IMAGE_PREFIX, LOCKED_VALIDATOR, _healthy_store


class Platform:
    def __init__(self, barrier=None):
        self.barrier = barrier
        self.projected = []
        self.stopped = []
        self.closed = []

    def deploy(self, release, deployment, archive):
        self.projected.append((release, deployment, archive))
        return SimpleNamespace(id=f"native-{deployment.id}", name=f"instance-{deployment.id}")

    def ensure_session(self, deployment, *, conversation_id):
        return SimpleNamespace(id=f"session-{conversation_id}", name=f"session-{conversation_id}")

    def invoke(self, deployment, messages, **kwargs):
        if self.barrier:
            self.barrier.wait(timeout=3)
        return SimpleNamespace(
            content=f"Result: {messages[0].content}",
            session_id=kwargs["session_id"],
            trace_id=None,
            trace_url=None,
        )

    def logs(self, deployment, **kwargs):
        return []

    def stop(self, deployment):
        self.stopped.append(deployment.id)

    def close_session(self, name):
        self.closed.append(name)


@pytest.fixture
def runtime():
    store, agent, release, deployment = _healthy_store()
    runtime = SimpleNamespace(
        settings=Settings(
            _env_file=None,
            agent_allowed_image_prefixes=[IMAGE_PREFIX],
            agent_approved_model_ids=["vlm-default"],
            gkb_projection_enabled=False,
        ),
        agent_store=store,
        agent_platform=LOCKED_VALIDATOR,
        agent=agent,
        release=release,
        catalog_collections=set,
        _vectors={},
        vector_store=None,
        spatial_catalog=SimpleNamespace(collection_counts=lambda **kw: {"north": 3, "south": 0}),
        agent_monitoring_store=MemoryAgentMonitoringStore(),
    )
    return with_inventory(runtime)


def with_inventory(runtime):
    """Attach the toolkit inventory, as knowledge does in a server process (decision P156).

    A launch is checked against it. The upgrade rehearsal imports this module in the
    previous release's image (P71), which checks a launch without it.
    """
    if getattr(runtime, "toolkit_inventory", None) is None:
        try:
            from geonemo.knowledge.inventory import ToolkitInventory
        except ImportError:
            return runtime
        runtime.toolkit_inventory = ToolkitInventory(runtime)
    return runtime


def body(runtime, name="North investigator", prompt="Inspect north", instructions="Use north"):
    definition = get_agent_definition(runtime.agent.id, runtime)
    specialization = SaveAgentDefinitionRequest(
        description=definition.description,
        system_instructions=instructions,
        task_instructions="Summarize evidence",
        model_id=definition.model_id,
        temperature=0.3,
        skills=definition.skills,
        allowed_tools=definition.allowed_tools,
        timeout_seconds=definition.timeout_seconds,
        max_turns=definition.max_turns,
        lifecycle=definition.lifecycle,
        interaction_modes=["chat"],
        expected_definition_digest=definition.definition_digest,
    )
    return LaunchAgentInstanceRequest(
        connection_id="offline-fixture",
        model_id=specialization.model_id,
        agent_id=runtime.agent.id,
        release_id=runtime.release.id,
        name=name,
        initial_prompt=prompt,
        project_id="coast-project",
        collections=["north", "south"],
        swarm_name="Coast exploration",
        specialization=specialization,
    )


def launch_instance(body, runtime, key):
    from geonemo_services.access.security import SCOPES, Principal

    request = SimpleNamespace(
        state=SimpleNamespace(principal=Principal("offline-development", frozenset(SCOPES)))
    )
    return _launch_instance(request, body, with_inventory(runtime), key)


def launch(runtime, key="launch-one", **kwargs):
    return launch_instance(body(runtime, **kwargs), runtime, key).instance


def test_launch_captures_only_registered_datasets_and_retry_cannot_expand_them(runtime):
    runtime.retrieval_service = SimpleNamespace(
        reader=SimpleNamespace(sources={"dataset": SimpleNamespace(configs={"conus": object()})})
    )
    request = body(runtime).model_copy(update={"datasets": ["conus"]})
    accepted = launch_instance(request, runtime, "dataset-launch")
    assert accepted.instance.datasets == ["conus"]
    assert runtime.agent_store.get_deployment(accepted.instance.deployment_id).datasets == ["conus"]
    assert launch_instance(request, runtime, "dataset-launch").instance.id == accepted.instance.id
    changed = request.model_copy(update={"datasets": ["outside"]})
    with pytest.raises(HTTPException) as error:
        launch_instance(changed, runtime, "dataset-launch")
    assert error.value.status_code == 409
    with pytest.raises(HTTPException) as error:
        launch_instance(changed, runtime, "unknown-dataset")
    assert error.value.status_code == 422


def test_manual_launches_snapshot_independent_config_sessions_and_results(runtime):
    first = launch(runtime)
    second = launch(
        runtime,
        key="launch-two",
        name="South investigator",
        prompt="Inspect south",
        instructions="Use south",
    )
    assert first.id != second.id
    assert first.deployment_id != second.deployment_id
    assert first.collections == ["north", "south"]
    assert len(runtime.agent_store.list_instances()[0]) == 2
    platform = Platform()
    controller = AgentController(runtime.agent_store, platform)
    controller.process_once()
    controller.process_once()
    one = get_instance(first.id, runtime).instance
    two = get_instance(second.id, runtime).instance
    assert one.status == two.status == "idle"
    assert one.conversation_id != two.conversation_id
    assert one.specialization["system_instructions"] == "Use north"
    assert two.specialization["system_instructions"] == "Use south"
    assert instance_history(one.id, runtime).items[0].output == "Result: Inspect north"
    assert instance_history(two.id, runtime).items[0].output == "Result: Inspect south"
    assert platform.projected[0][0].config["instructions"]["system"]["content"] == "Use north"
    original = get_agent_definition(runtime.agent.id, runtime)
    assert original.definition_digest == runtime.release.definition_digest
    assert original.system_instructions != "Use north"
    # Mutating returned snapshots or later template metadata cannot alter the instance.
    one.specialization["system_instructions"] = "Edited later"
    runtime.agent_store.update_agent_profile(
        runtime.agent.id,
        lifecycle=AgentLifecycle.ARCHIVED,
        interaction_modes=[],
        source_revision="later",
        synchronized_at=datetime.now(UTC),
    )
    followup = submit_task(
        first.id, CreateRunRequest(message="Follow-up north"), runtime, "followup"
    )
    controller.process_once()
    assert runtime.agent_store.get_run(followup.id).status == RunStatus.SUCCEEDED
    assert (
        get_instance(first.id, runtime).instance.specialization["system_instructions"]
        == "Use north"
    )
    assert get_instance(first.id, runtime).instance.conversation_id == one.conversation_id


def test_launch_retry_is_atomic_and_different_payload_conflicts(runtime):
    request = body(runtime)
    with ThreadPoolExecutor(max_workers=3) as pool:
        accepted = list(pool.map(lambda _: launch_instance(request, runtime, "same-key"), range(3)))
    assert len({a.instance.id for a in accepted}) == 1
    assert len(runtime.agent_store.list_instances()[0]) == 1
    with pytest.raises(HTTPException, match="409"):
        launch_instance(body(runtime, prompt="changed"), runtime, "same-key")
    assert launch_instance(request, runtime, "same-key").detail_url.endswith(
        accepted[0].instance.id
    )


def test_initial_task_replays_after_crash_without_duplicate(runtime):
    instance = launch(runtime)
    platform = Platform()
    controller = AgentController(runtime.agent_store, platform)
    controller.process_once(execute_runs=False)
    initial = runtime.agent_store.get_instance(instance.id).initial_run_id
    # Simulate the enqueue/bind crash window, then restart recovery.
    runtime.agent_store.update_instance(instance.id, initial_run_id=None)
    AgentController(runtime.agent_store, platform).process_once()
    assert runtime.agent_store.get_instance(instance.id).initial_run_id == initial
    assert runtime.agent_store.instance_runs(instance.id)[1] == 1


def test_parallel_instances_overlap_and_followups_serialize(runtime):
    first = launch(runtime)
    second = launch(runtime, key="second", name="Second")
    control = AgentController(runtime.agent_store, Platform())
    control.process_once(execute_runs=False)
    control.process_once(execute_runs=False)
    submit_task(first.id, CreateRunRequest(message="After first"), runtime, "followup-a")
    submit_task(first.id, CreateRunRequest(message="After that"), runtime, "followup-b")
    one, two = runtime.agent_store.claim_run(), runtime.agent_store.claim_run()
    assert {one.deployment_id, two.deployment_id} == {first.deployment_id, second.deployment_id}
    assert runtime.agent_store.claim_run() is None
    barrier = Barrier(2)
    workers = [AgentController(runtime.agent_store, Platform(barrier)) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda pair: pair[0]._execute_run(pair[1]), zip(workers, [one, two], strict=True)
            )
        )
    assert results == [0, 0]
    queued = runtime.agent_store.claim_run()
    assert queued.deployment_id == first.deployment_id
    assert runtime.agent_store.claim_run() is None
    workers[0].platform.barrier = None
    workers[0]._execute_run(queued)
    control.process_once()
    assert instance_history(first.id, runtime).total == 3
    assert get_instance(first.id, runtime).instance.status == "idle"


def test_grouping_only_changes_metadata_and_stop_targets_own_session(runtime):
    first = launch(runtime)
    second = launch(runtime, key="second")
    platform = Platform()
    controller = AgentController(runtime.agent_store, platform)
    controller.process_once()
    controller.process_once()
    original = runtime.agent_store.get_instance(first.id)
    updated = update_instance(first.id, InstanceMetadata(name="Renamed", swarm_name=None), runtime)
    assert updated.swarm_name is None
    assert (
        runtime.agent_store.get_instance(first.id).effective_release == original.effective_release
    )
    assert list_instances(runtime, search="Renamed").total == 1
    stop_instance(first.id, runtime)
    with pytest.raises(HTTPException):
        submit_task(first.id, CreateRunRequest(message="Too late"), runtime, "late")
    controller.process_once()
    assert get_instance(first.id, runtime).instance.status == "stopped"
    assert get_instance(second.id, runtime).instance.status == "idle"
    assert platform.stopped == [first.deployment_id]
    assert platform.closed == [f"session-{original.conversation_id}"]
    assert list_instances(runtime, live_only=True).total == 1
    assert instance_history(first.id, runtime).total == 1


def test_failure_restart_cancellation_expiry_preserve_history(runtime):
    first = launch(runtime)
    platform = Platform()
    controller = AgentController(runtime.agent_store, platform)
    controller.process_once(execute_runs=False)
    run = runtime.agent_store.claim_run()
    recovered = AgentController(runtime.agent_store, platform)
    recovered.process_once()
    assert runtime.agent_store.get_run(run.id).status == RunStatus.FAILED
    assert get_instance(first.id, runtime).instance.status == "idle"
    followup = submit_task(first.id, CreateRunRequest(message="cancel me"), runtime, "cancel")
    runtime.agent_store.request_run_cancel(followup.id)
    assert instance_history(first.id, runtime).items[0].run.status == RunStatus.CANCELLED
    runtime.agent_store.deployments[first.deployment_id].expires_at = datetime.now(UTC) - timedelta(
        seconds=1
    )
    recovered.process_once()
    assert get_instance(first.id, runtime).instance.status == "expired"
    assert instance_history(first.id, runtime).total == 2


def test_provision_failure_is_visible_without_telemetry(runtime):
    first = launch(runtime)

    class Broken(Platform):
        def ensure_session(self, *args, **kwargs):
            raise RuntimeError("session unavailable")

    AgentController(runtime.agent_store, Broken()).process_once()
    runtime.agent_monitoring_store = None
    detail = get_instance(first.id, runtime).instance
    assert detail.status == "failed"
    assert detail.error == "session_provisioning_failed"
    assert "session unavailable" in runtime.agent_store.get_instance(first.id).error
    assert list_instances(runtime, live_only=True).total == 0
    assert list_instances(runtime).total == 1


def test_copy_does_not_mutate_starting_definition_or_launched_snapshot(runtime):
    first = launch(runtime)
    copy = copy_agent_definition(
        runtime.agent.id,
        CopyAgentDefinitionRequest(
            name="specialized-coast", specialization=body(runtime).specialization
        ),
        runtime,
    )
    assert copy.agent.id != runtime.agent.id
    assert (
        get_agent_definition(runtime.agent.id, runtime).definition_digest
        == runtime.release.definition_digest
    )
    assert (
        get_instance(first.id, runtime).instance.specialization["system_instructions"]
        == "Use north"
    )


def test_single_coordinator_excludes_second_owner(runtime):
    with runtime.agent_store.coordinator():
        with pytest.raises(AgentConflictError, match="already owns"):
            with runtime.agent_store.coordinator():
                pass
    with runtime.agent_store.coordinator():
        pass


def test_real_execution_pool_uses_independent_clients_and_overlaps(runtime):
    import threading
    import time

    launch(runtime)
    launch(runtime, key="pool-second", name="Second worker")
    stop = threading.Event()
    barrier = Barrier(2)
    clients = []

    def factory():
        client = Platform(barrier)
        clients.append(client)
        return client

    controller = AgentController(runtime.agent_store, Platform())
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            controller.run_forever,
            poll_seconds=0.01,
            max_concurrent_runs=2,
            platform_factory=factory,
            stop_event=stop,
        )
        try:
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                rows, _ = runtime.agent_store.list_runs()
                if len(rows) == 2 and all(r.status == RunStatus.SUCCEEDED for r in rows):
                    break
                time.sleep(0.01)
            assert len(rows) == 2
            assert all(r.status == RunStatus.SUCCEEDED for r in rows)
            assert len(clients) == 2 and clients[0] is not clients[1]
        finally:
            stop.set()
        future.result(timeout=4)


def test_resource_and_activity_observations_remain_per_deployment(runtime):
    from geonemo_services.telemetry.agent_monitoring import (
        AgentActivity,
        AgentResourceSample,
    )

    first = launch(runtime)
    second = launch(runtime, key="second")
    controller = AgentController(runtime.agent_store, Platform())
    controller.process_once()
    controller.process_once()
    now = datetime.now(UTC)
    old = now - timedelta(days=2)
    for instance, cpu, summary in [(first, 1.0, "North tool"), (second, 2.0, "South tool")]:
        latest = runtime.agent_store.instance_runs(instance.id)[0][0]
        runtime.agent_monitoring_store.record_sample(
            AgentResourceSample(
                id=instance.id,
                agent_id=instance.agent_id,
                deployment_id=instance.deployment_id,
                run_id=latest.id,
                observed_at=now,
                cpu_cores=cpu,
            )
        )
        runtime.agent_monitoring_store.record_activity(
            AgentActivity(
                id=instance.id,
                agent_id=instance.agent_id,
                deployment_id=instance.deployment_id,
                run_id=latest.id,
                kind="tool",
                name="catalog_search",
                status="succeeded",
                started_at=now,
                summary=summary,
            )
        )
    assert get_instance(first.id, runtime).instance.resources.sample.cpu_cores == 1.0
    assert get_instance(second.id, runtime).instance.last_activity.summary == "South tool"
    # Durable active work remains visible beyond the former 24-hour monitoring window.
    followup = submit_task(first.id, CreateRunRequest(message="Long task"), runtime, "long")
    runtime.agent_store.runs[followup.id].created_at = old
    runtime.agent_store.claim_run()
    assert get_instance(first.id, runtime).instance.status == "working"
    assert get_instance(first.id, runtime).instance.current_prompt == "Long task"
    assert runtime.agent_store.list_runs(deployment_id=second.deployment_id)[1] == 1


def test_expiry_blocks_submission_before_next_controller_tick(runtime):
    first = launch(runtime)
    AgentController(runtime.agent_store, Platform()).process_once()
    runtime.agent_store.deployments[first.deployment_id].expires_at = datetime.now(UTC) - timedelta(
        seconds=1
    )
    with pytest.raises(HTTPException, match="expired"):
        submit_task(first.id, CreateRunRequest(message="Too late"), runtime, "expired-turn")


def test_stop_during_provision_does_not_resurrect_instance(runtime):
    first = launch(runtime)

    class StoppedWhileDeploying(Platform):
        def deploy(self, release, deployment, archive):
            stop_instance(first.id, runtime)
            return super().deploy(release, deployment, archive)

    controller = AgentController(runtime.agent_store, StoppedWhileDeploying())
    controller.process_once()
    assert get_instance(first.id, runtime).instance.status == "stopping"
    controller.process_once()
    assert get_instance(first.id, runtime).instance.status == "stopped"
    assert instance_history(first.id, runtime).total == 0


def test_public_history_hides_private_platform_binding_and_failure_payload(runtime):
    first = launch(runtime)
    AgentController(runtime.agent_store, Platform()).process_once()
    run = runtime.agent_store.instance_runs(first.id)[0][0]
    runtime.agent_store.runs[
        run.id
    ].error = "private endpoint http://platform.invalid token=credential"
    payload = instance_history(first.id, runtime).model_dump_json()
    assert "platform.invalid" not in payload
    assert "credential" not in payload
    assert "session-" not in payload
    assert "Task failed" in payload


def test_launch_rejects_missing_collection_before_creating_instance(runtime):
    request = body(runtime)
    request.collections = []
    with pytest.raises(HTTPException) as exc:
        launch_instance(request, runtime, "missing-collection")
    assert exc.value.status_code == 422
    assert "Select at least one imagery collection" in exc.value.detail
    assert runtime.agent_store.list_instances()[1] == 0


def test_run_diagnostics_keep_final_cause_in_host_logs_with_correlated_identifiers(runtime, caplog):
    from geonemo_services.agents.platform import NeMoPlatformInvocationError

    class StartupFailure(Platform):
        def invoke(self, *args, **kwargs):
            raise NeMoPlatformInvocationError(
                "Fabric runtime startup failed: "
                + "x" * 2_500
                + " final validation cause http://private.invalid token=SECRET",
                trace_id=None,
                trace_url=None,
            )

    first = launch(runtime)
    AgentController(runtime.agent_store, StartupFailure()).process_once()
    run = runtime.agent_store.instance_runs(first.id)[0][0]
    assert run.status == RunStatus.FAILED
    assert "final validation cause" not in run.error  # Existing bounded durable receipt.
    assert "final validation cause" in caplog.text
    assert f"run_id={run.id}" in caplog.text
    assert f"deployment_id={first.deployment_id}" in caplog.text
    assert "private.invalid" not in caplog.text
    assert "SECRET" not in caplog.text


def test_legacy_startup_failure_explains_missing_scope_without_leaking_details(runtime):
    first = launch(runtime)
    AgentController(runtime.agent_store, Platform()).process_once(execute_runs=False)
    # Reproduce an older accepted launch and its bounded, incomplete traceback.
    runtime.agent_store.update_instance(first.id, collections=[])
    run = runtime.agent_store.instance_runs(first.id)[0][0]
    runtime.agent_store.fail_run(
        run.id,
        "NeMoPlatformInvocationError: Agents gateway HTTP 502: Agent returned 503: "
        "Fabric runtime startup failed: lifecycle_adapter_start_failed "
        "Settings.from_scope_file(args.scope_file) http://private.invalid token=credential",
    )
    detail = get_instance(first.id, runtime).instance
    assert detail.status == "idle"  # Container readiness remains independent of task failure.
    assert detail.failure.code == "collection_scope_required"
    assert detail.failure.stage == "startup"
    assert detail.failure.run_id == run.id
    assert detail.failure.occurred_at is not None
    assert "Launch a new agent" in detail.failure.recovery
    past = instance_history(first.id, runtime)
    assert past.items[0].failure == detail.failure
    for payload in (detail.model_dump_json(), past.model_dump_json()):
        assert "private.invalid" not in payload
        assert "credential" not in payload
        assert "Settings.from_scope_file" not in payload
    # A successful follow-up clears the current failure but retains the older explanation.
    followup = submit_task(
        first.id, CreateRunRequest(message="Follow-up"), runtime, "after-failure"
    )
    AgentController(runtime.agent_store, Platform()).process_once()
    assert runtime.agent_store.get_run(followup.id).status == RunStatus.SUCCEEDED
    assert get_instance(first.id, runtime).instance.failure is None
    assert instance_history(first.id, runtime).items[1].failure.code == "collection_scope_required"


def test_monitoring_routes_preserve_strict_legacy_response_shapes(runtime, monkeypatch):
    from geonemo_services.api.agent_definitions import (
        AgentDefinitionOptions,
    )
    from geonemo_services.api.agent_instances import (
        InstanceAccepted,
        InstanceDetail,
        InstanceHistory,
        InstancePage,
        InstanceView,
    )
    from geonemo_services.api.app import create_app
    from test_agent_hosting import _request

    monkeypatch.setattr("geonemo_services.api.app.configure_tracing", lambda **kwargs: None)
    app = create_app(settings=runtime.settings, runtime=runtime)
    app.state.runtime = runtime
    accepted = _request(
        app,
        "POST",
        "/v1/agent-instances",
        headers={"Idempotency-Key": "strict-launch"},
        json=body(runtime).model_dump(mode="json"),
    )
    assert accepted.status_code == 202, accepted.text
    instance = InstanceAccepted.model_validate(accepted.json()).instance
    AgentController(runtime.agent_store, Platform()).process_once(execute_runs=False)
    run = runtime.agent_store.instance_runs(instance.id)[0][0]
    runtime.agent_store.fail_run(run.id, "ReadTimeout")

    for suffix, model in (
        ("", InstancePage),
        (f"/{instance.id}", InstanceDetail),
        (f"/{instance.id}/history", InstanceHistory),
    ):
        legacy = _request(app, "GET", f"/v1/agent-instances{suffix}")
        assert legacy.status_code == 200, legacy.text
        model.model_validate(legacy.json())  # All nested schemas forbid extra properties.
        assert '"failure"' not in legacy.text
        monitoring = _request(app, "GET", f"/v1/agent-instance-monitoring{suffix}")
        assert monitoring.status_code == 200, monitoring.text
        assert '"execution_timeout"' in monitoring.text

    options = _request(app, "GET", f"/v1/agent-definitions/{runtime.agent.id}/editor-options")
    AgentDefinitionOptions.model_validate(options.json())
    assert "collection_required_tools" not in options.json()
    requirements = _request(
        app, "GET", f"/v1/agent-definitions/{runtime.agent.id}/launch-requirements"
    )
    assert requirements.status_code == 200
    assert "catalog_search" in requirements.json()["collection_required_tools"]
    updated = _request(
        app,
        "PATCH",
        f"/v1/agent-instances/{instance.id}",
        json={"name": "Updated name", "swarm_name": None},
    )
    assert updated.status_code == 200, updated.text
    InstanceView.model_validate(updated.json())


def test_atomic_stop_intent_survives_late_healthy_result(runtime):
    first = launch(runtime)
    stop_instance(first.id, runtime)
    runtime.agent_store.update_deployment(
        first.deployment_id,
        status=DeploymentStatus.HEALTHY,
        platform_deployment_id="late-native-binding",
    )
    deployment = runtime.agent_store.get_deployment(first.deployment_id)
    assert deployment.status == DeploymentStatus.STOPPING
    assert deployment.platform_deployment_id == "late-native-binding"


def test_stop_during_session_provision_closes_session_without_initial_task(runtime):
    first = launch(runtime)

    class StoppedWhileStartingSession(Platform):
        def ensure_session(self, deployment, *, conversation_id):
            stop_instance(first.id, runtime)
            return super().ensure_session(deployment, conversation_id=conversation_id)

    platform = StoppedWhileStartingSession()
    controller = AgentController(runtime.agent_store, platform)
    controller.process_once()
    assert get_instance(first.id, runtime).instance.status == "stopping"
    assert runtime.agent_store.get_instance(first.id).error is None
    controller.process_once()
    assert get_instance(first.id, runtime).instance.status == "stopped"
    assert len(platform.closed) == 1
    assert instance_history(first.id, runtime).total == 0


def test_controller_handoff_keeps_active_stream_and_next_turn(runtime, tmp_path):
    import threading
    import time

    from geonemo_services.gkb import (
        ArtifactDraft,
        FilesystemKnowledgeRepository,
        KnowledgeArtifact,
        RepositoryKnowledgeSink,
        Source,
    )
    from geonemo_services.gkb.artifacts import new_artifact_id
    from geonemo_services.gkb.writer_lease import FilesystemWriterSetLease

    root = tmp_path / "gkb"
    sinks = []
    for _ in range(2):
        lease = FilesystemWriterSetLease(
            root, writer_set_id="production", ttl_seconds=30, refresh_seconds=5
        )
        with lease.write_access():
            repository = FilesystemKnowledgeRepository(root, writer_access=lease.write_access)
        sinks.append(
            RepositoryKnowledgeSink(
                repository, writer_guard=lease.ensure_active, writer_access=lease.write_access
            )
        )
    publications = []
    first = launch(runtime, prompt="old turn")
    entered = threading.Event()
    finish = threading.Event()
    old_stop = threading.Event()
    new_stop = threading.Event()
    prepared = threading.Event()
    invocations = []
    sessions = []

    class Execution(Platform):
        def invoke(self, deployment, messages, **kwargs):
            invocations.append(kwargs["run_id"])
            sessions.append(kwargs["session_id"])
            if messages[0].content == "old turn":
                entered.set()
                assert finish.wait(5)
            sink = sinks[0] if messages[0].content == "old turn" else sinks[1]
            artifact = KnowledgeArtifact.from_draft(
                ArtifactDraft(
                    artifact_id=new_artifact_id(),
                    kind="observation",
                    title="Turn result",
                    summary="Controller handoff fixture",
                    source=Source("handoff-test", "1"),
                    confidence=1,
                    finding=messages[0].content,
                    project_id="coast-project",
                )
            )
            publications.append(
                sink.contribute_artifact(artifact, idempotency_key=kwargs["run_id"])
            )
            return super().invoke(deployment, messages, **kwargs)

    old = AgentController(runtime.agent_store, Platform())
    new = AgentController(runtime.agent_store, Platform())
    with ThreadPoolExecutor(max_workers=2) as pool:
        old_future = pool.submit(
            old.run_forever,
            poll_seconds=0.005,
            platform_factory=Execution,
            stop_event=old_stop,
            max_concurrent_runs=1,
        )
        new_future = None
        try:
            assert entered.wait(4)
            old_stop.set()
            deadline = time.monotonic() + 3
            while getattr(runtime.agent_store, "_coordinator_owned", False):
                assert time.monotonic() < deadline
                time.sleep(0.005)
            second = launch(runtime, key="new-instance", prompt="new turn")
            new_future = pool.submit(
                new.run_forever,
                poll_seconds=0.005,
                platform_factory=Execution,
                stop_event=new_stop,
                max_concurrent_runs=1,
                prepare_runtime=prepared.set,
            )
            assert prepared.wait(3)
            deadline = time.monotonic() + 3
            while True:
                runs, _ = runtime.agent_store.instance_runs(second.id)
                if runs and runs[0].status == RunStatus.SUCCEEDED:
                    break
                assert time.monotonic() < deadline
                time.sleep(0.005)
            old_runs, _ = runtime.agent_store.instance_runs(first.id)
            assert old_runs[0].status == RunStatus.RUNNING
            assert not old_future.done()
            conversation = runtime.agent_store.get_instance(first.id).conversation_id
            followup = runtime.agent_store.create_run(conversation, "followup")
            finish.set()
            old_future.result(timeout=3)
            deadline = time.monotonic() + 3
            while runtime.agent_store.get_run(followup.id).status != RunStatus.SUCCEEDED:
                assert time.monotonic() < deadline
                time.sleep(0.005)
            assert len(invocations) == len(set(invocations)) == 3
            assert len(publications) == 3
            assert all(not receipt.duplicate for receipt in publications)
            assert all(sinks[1].repository.get(receipt.artifact_id) for receipt in publications)
            assert sessions[0] == sessions[-1]
            assert runtime.agent_store.get_run(old_runs[0].id).status == RunStatus.SUCCEEDED
        finally:
            finish.set()
            old_stop.set()
            new_stop.set()
            old_future.result(timeout=3)
            if new_future:
                new_future.result(timeout=3)
