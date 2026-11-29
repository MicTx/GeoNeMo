# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable projection controller for private NeMo Platform workloads."""

from __future__ import annotations

import inspect
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from geonemo.client.agent_runs import AgentTraceContext, AgentTraceRelation
from geonemo.reference.orchestration.agent_service.nemo_platform.gateway_stream import (
    safe_gateway_detail,
)
from geonemo.reference.orchestration.agent_service.nemo_platform.ports import AgentPlatformClient

from .models import ConversationSessionStatus, DeploymentStatus
from .platform import (
    NeMoPlatformDeploymentError,
    NeMoPlatformError,
    NeMoPlatformInvocationCancelled,
    NeMoPlatformInvocationError,
)

logger = logging.getLogger(__name__)


class AgentController:
    """One control coordinator and bounded independent session executors."""

    def __init__(
        self, store: Any, platform: AgentPlatformClient, *, wakes=None, execution=None
    ) -> None:
        self.store = store
        self.platform = platform
        self._recovered = False
        self.wakes = wakes
        self.execution = execution

    def _revoke_workload(self, deployment):
        revoke = getattr(self.platform, "revoke_workload", None)
        if callable(revoke):
            revoke(deployment)

    def _recover_once(self) -> None:
        if not self._recovered:
            self.store.recover_interrupted_work()
            self._recovered = True

    def _require_routable(self, deployment: Any) -> None:
        read_state = getattr(self.platform, "deployment_state", None)
        if not callable(read_state):
            return
        state = read_state(deployment)
        if state.routable:
            return
        detail = state.detail or state.status
        message = f"NeMo Platform deployment entered {state.status}: {detail}"[:2_000]
        if state.terminal and deployment.status == DeploymentStatus.HEALTHY:
            self._revoke_workload(deployment)
            self.store.update_deployment(
                deployment.id, status=DeploymentStatus.FAILED, error=message
            )
            self.store.append_deployment_log(deployment.id, "error", message)
        raise NeMoPlatformError(message)

    def process_once(self, *, execute_runs: bool = True) -> dict[str, int]:
        self._recover_once()
        counts = {"deployments": 0, "runs": 0, "failures": 0}
        deployment = self.store.claim_deployment()
        if deployment is not None:
            counts["deployments"] = 1
            try:
                if deployment.status == DeploymentStatus.STOPPING:
                    self.store.cancel_deployment_runs(deployment.id)
                    if self.store.deployment_running(deployment.id):
                        # Cancellation is cooperative; finish session shutdown on a later tick.
                        self.store.update_deployment(
                            deployment.id, status=DeploymentStatus.STOPPING
                        )
                        return counts
                    for conversation in self.store.deployment_conversations(deployment.id):
                        if conversation.closed_at:
                            continue
                        if conversation.session_status != ConversationSessionStatus.CLOSING:
                            self.store.begin_conversation_close(conversation.id)
                        if conversation.platform_session_name:
                            self.platform.close_session(conversation.platform_session_name)
                        self.store.complete_conversation_close(conversation.id)
                    self.platform.stop(deployment)
                    expired = (
                        deployment.expires_at is not None
                        and deployment.expires_at <= datetime.now(UTC)
                    )
                    target = DeploymentStatus.EXPIRED if expired else DeploymentStatus.STOPPED
                    self.store.update_deployment(deployment.id, status=target)
                    self.store.append_deployment_log(
                        deployment.id,
                        "info",
                        "Deployment expired" if expired else "Deployment stopped",
                    )
                else:
                    release = self.store.get_release_by_id(deployment.release_id)
                    instance = self.store.instance_for_deployment(deployment.id)
                    if instance:
                        deployment = deployment.model_copy(
                            update={"managed_instance_id": instance.id}
                        )
                        release = instance.effective_release
                        archive = self.store.instance_archive(instance.id)
                        if instance.execution_contract:
                            deployment = deployment.model_copy(
                                update={
                                    "inference_binding": {
                                        **deployment.inference_binding,
                                        "execution_instance_id": instance.id,
                                    }
                                }
                            )
                    else:
                        archive = self.store.release_archive(release.id)
                    self.store.append_deployment_log(
                        deployment.id, "info", "Projecting release into NeMo Platform"
                    )
                    projected = self.platform.deploy(release, deployment, archive)
                    current = self.store.get_deployment(deployment.id)
                    stopping = current.status == DeploymentStatus.STOPPING or (
                        current.expires_at is not None and current.expires_at <= datetime.now(UTC)
                    )
                    self.store.update_deployment(
                        deployment.id,
                        status=DeploymentStatus.STOPPING if stopping else DeploymentStatus.HEALTHY,
                        platform_deployment_id=projected.id,
                        platform_deployment_name=projected.name,
                    )
                    self.store.append_deployment_log(deployment.id, "info", "Deployment is healthy")
                    for line in self.platform.logs(
                        self.store.get_deployment(deployment.id), tail=100
                    ):
                        self.store.append_deployment_log(deployment.id, "info", line)
            except NeMoPlatformDeploymentError as exc:
                self._revoke_workload(deployment)
                counts["failures"] += 1
                message = _bounded_error(exc)
                self.store.update_deployment(
                    deployment.id,
                    status=DeploymentStatus.FAILED,
                    error=message,
                    platform_deployment_id=exc.deployment.id,
                    platform_deployment_name=exc.deployment.name,
                )
                self.store.append_deployment_log(deployment.id, "error", message)
                failed = self.store.get_deployment(deployment.id)
                try:
                    for line in self.platform.logs(failed, tail=500):
                        self.store.append_deployment_log(deployment.id, "error", line)
                except Exception as log_error:  # noqa: BLE001 - retain primary failure
                    self.store.append_deployment_log(
                        deployment.id,
                        "error",
                        f"Platform logs unavailable: {_bounded_error(log_error)}",
                    )
            except Exception as exc:  # noqa: BLE001 - durable failure boundary
                self._revoke_workload(deployment)
                counts["failures"] += 1
                message = _bounded_error(exc)
                self.store.update_deployment(
                    deployment.id,
                    status=DeploymentStatus.FAILED,
                    error=message,
                )
                self.store.append_deployment_log(deployment.id, "error", message)

        self._advance_launches(counts)
        if self.execution is not None:
            self.execution.tick(self.platform)
        if self.wakes is not None:
            try:
                self.wakes.tick()
            except Exception as exc:  # event outage must not stop current work or TTL cleanup
                self.wakes.report(exc, "controller-tick")
        if execute_runs:
            with self.store.owned_run() as run:
                if run is not None:
                    counts["runs"] = 1
                    counts["failures"] += self._execute_run(run)
        return counts

    def _advance_launches(self, counts):
        for instance in self.store.pending_instance_launches():
            if (
                instance.work_mode != "interactive"
                or instance.execution_contract
                or not instance.run_immediately
            ):
                continue
            try:
                conversation = self.store.prepare_instance_conversation(instance.id)
                deployment = self.store.get_deployment(instance.deployment_id)
                if deployment.status != DeploymentStatus.HEALTHY:
                    continue
                if not conversation.platform_session_id:
                    session = self.platform.ensure_session(
                        deployment, conversation_id=conversation.id
                    )
                    self.store.set_conversation_platform_session(
                        conversation.id, session_id=session.id, session_name=session.name
                    )
                # A crash between enqueue and binding is replayed through run idempotency.
                run = self.store.create_run(
                    conversation.id,
                    instance.initial_prompt,
                    idempotency_key=f"instance-initial:{instance.id}",
                )
                self.store.update_instance(instance.id, initial_run_id=run.id)
            except Exception as exc:  # noqa: BLE001 - durable launch boundary
                # Stop can arrive while session provisioning is in flight. Keep its
                # cleanup intent and the session binding instead of reporting a launch failure.
                if self.store.get_deployment(instance.deployment_id).status in {
                    DeploymentStatus.STOPPING,
                    DeploymentStatus.STOPPED,
                    DeploymentStatus.EXPIRED,
                }:
                    continue
                counts["failures"] += 1
                self.store.update_instance(instance.id, error=_bounded_error(exc))
                self.store.update_deployment(
                    instance.deployment_id,
                    status=DeploymentStatus.FAILED,
                    error=_bounded_error(exc),
                )

    def _execute_run(self, run):
        counts = {"failures": 0}
        try:
            if self.wakes is not None:
                instance = self.store.instance_for_deployment(run.deployment_id)
                if instance:
                    self.wakes.started(instance.id)
            deployment = self.store.get_deployment(run.deployment_id)
            instance = self.store.instance_for_deployment(deployment.id)
            context = run.trace_context or AgentTraceContext(
                environment=deployment.trace_environment
                or getattr(self.platform, "environment", "development"),
                phoenix_project=deployment.trace_phoenix_project
                or getattr(self.platform, "phoenix_project", "default"),
                project_id=deployment.project_id,
                agent_id=deployment.agent_id,
                agent_instance_id=instance.id if instance else None,
                release_id=deployment.release_id,
                deployment_id=deployment.id,
                conversation_id=run.conversation_id,
                run_id=run.id,
            )
            self.store.bind_trace_context(run.id, context)
            if not self.store.run_trace_relations(run.id):
                import uuid

                self.store.add_trace_relations(
                    run.id,
                    [
                        AgentTraceRelation(
                            workflow_execution_id=str(uuid.uuid4()),
                        )
                    ],
                )
            self._require_routable(deployment)
            conversation = self.store.get_conversation(run.conversation_id)
            if not conversation.platform_session_id or not conversation.platform_session_name:
                try:
                    session = self.platform.ensure_session(
                        deployment, conversation_id=conversation.id
                    )
                    conversation = self.store.set_conversation_platform_session(
                        conversation.id,
                        session_id=session.id,
                        session_name=session.name,
                    )
                except Exception as exc:  # noqa: BLE001 - durable saga boundary
                    self.store.fail_conversation_session(conversation.id, _bounded_error(exc))
                    raise
            messages = self.store.conversation_messages(
                run.conversation_id,
                through_sequence=run.input_sequence,
            )
            # Platform owns context inside the persistent session. Send only
            # the new turn while retaining finalized local messages as the
            # review read model.
            messages = [message for message in messages if message.sequence == run.input_sequence]
            messages = [_message_with_reference_envelope(message) for message in messages]
            self.store.set_run_platform_session(run.id, conversation.platform_session_id)
            deltas = _DeltaRecorder(self.store, run.id)
            invoke_kwargs = {
                "run_id": run.id,
                "session_id": conversation.platform_session_id,
                "session_name": conversation.platform_session_name,
                "cancelled": lambda: (
                    (state := self.store.get_run(run.id)).cancel_requested
                    or state.status.value != "running"
                ),
            }
            parameters = inspect.signature(self.platform.invoke).parameters
            if "trace_context" in parameters:
                from geonemo.client.agent_runs import request_uuid

                self.store.record_run_trace(run.id, request_uuid(run.id).hex)
                if "on_trace" in parameters:
                    invoke_kwargs["on_trace"] = lambda trace_id, span_id: (
                        self.store.record_run_trace(run.id, trace_id, root_span_id=span_id)
                    )
                invoke_kwargs["trace_context"] = context
                predecessors = set()
                for relation in self.store.run_trace_relations(run.id):
                    if relation.predecessor_run_id:
                        try:
                            source = self.store.get_run(relation.predecessor_run_id)
                        except Exception:
                            continue
                        if source.trace_id and source.trace_root_span_id:
                            predecessors.add((source.trace_id, source.trace_root_span_id))
                invoke_kwargs["predecessors"] = sorted(predecessors)
            if "on_delta" in parameters:
                invoke_kwargs["on_delta"] = deltas.append
            try:
                invoked = self.platform.invoke(deployment, messages, **invoke_kwargs)
            finally:
                deltas.flush()
            if self.store.get_run(run.id).cancel_requested:
                self.store.cancel_running_run(run.id)
            else:
                self.store.complete_run(
                    run.id,
                    content=invoked.content,
                    platform_session_id=invoked.session_id,
                    trace_id=invoked.trace_id,
                    trace_url=invoked.trace_url,
                )
        except NeMoPlatformInvocationCancelled:
            self.store.cancel_running_run(run.id)
        except NeMoPlatformInvocationError as exc:
            counts["failures"] += 1
            logger.error(
                "Agent task failed run_id=%s deployment_id=%s diagnostic=%s",
                run.id,
                run.deployment_id,
                safe_gateway_detail(exc),
            )
            message = _bounded_error(exc)
            self.store.fail_run(
                run.id,
                message,
                trace_id=exc.trace_id,
                trace_url=exc.trace_url,
            )
            self.store.append_deployment_log(
                run.deployment_id,
                "error",
                f"Run {run.id} failed: {message}",
            )
        except Exception as exc:  # noqa: BLE001 - durable failure boundary
            counts["failures"] += 1
            if self.store.get_run(run.id).cancel_requested:
                self.store.cancel_running_run(run.id)
            else:
                logger.error(
                    "Agent task failed run_id=%s deployment_id=%s diagnostic=%s",
                    run.id,
                    run.deployment_id,
                    safe_gateway_detail(exc),
                )
                self.store.fail_run(run.id, _bounded_error(exc))
        return counts["failures"]

    def run_forever(
        self,
        *,
        poll_seconds: float,
        max_concurrent_runs: int = 4,
        platform_factory=None,
        stop_event=None,
        prepare_runtime=None,
    ) -> None:
        if platform_factory is None:
            raise ValueError("execution workers require an independent Platform client factory")
        shutdown = stop_event if stop_event is not None else threading.Event()

        def worker():
            platform = platform_factory()
            executor = AgentController(self.store, platform, wakes=self.wakes)
            executor._recovered = True  # Only the owning coordinator runs recovery.
            try:
                while not shutdown.is_set():
                    with self.store.owned_run() as run:
                        if run is None:
                            shutdown.wait(poll_seconds)
                        else:
                            executor._execute_run(run)
            finally:
                close = getattr(platform, "close", None)
                if callable(close):
                    close()

        # Release coordinator ownership before waiting for old execution workers.
        # Their per-run ownership survives the handoff until each stream completes.
        with ThreadPoolExecutor(
            max_workers=max_concurrent_runs, thread_name_prefix="agent-session"
        ) as pool:
            with self.store.coordinator():
                if prepare_runtime is not None:
                    prepare_runtime()
                self._recover_once()
                workers = [pool.submit(worker) for _ in range(max_concurrent_runs)]
                try:
                    while not shutdown.is_set():
                        for future in workers:
                            if future.done():
                                future.result()
                                raise RuntimeError("agent execution worker exited unexpectedly")
                        # Owners may disappear after startup or during handoff.
                        # Reconcile runs repeatedly, without treating this
                        # coordinator's provisioning work as interrupted.
                        self.store.recover_interrupted_work(recover_deployments=False)
                        self.process_once(execute_runs=False)
                        shutdown.wait(poll_seconds)
                finally:
                    shutdown.set()


def _bounded_error(error: Exception) -> str:
    name = type(error).__name__
    detail = str(error).replace("\r", " ").replace("\n", " ")[:2_000]
    return f"{name}: {detail}" if detail else name


def _message_with_reference_envelope(message: Any) -> Any:
    references = getattr(message, "references", [])
    if not references:
        return message
    payload = json.dumps(
        [item.model_dump(mode="json", by_alias=True) for item in references],
        sort_keys=True,
        separators=(",", ":"),
    )
    content = (
        f'{message.content}\n\n<geonemo-references schema="1">\n{payload}\n</geonemo-references>'
    )
    return message.model_copy(update={"content": content})


class _DeltaRecorder:
    """Persist replayable output chunks without one database write per token."""

    def __init__(self, store: Any, run_id: str, *, batch_chars: int = 512) -> None:
        self.store = store
        self.run_id = run_id
        self.batch_chars = batch_chars
        self.parts: list[str] = []
        self.size = 0

    def append(self, delta: str) -> None:
        if not delta:
            return
        self.parts.append(delta)
        self.size += len(delta)
        if self.size >= self.batch_chars:
            self.flush()

    def flush(self) -> None:
        if not self.parts:
            return
        self.store.append_run_event(
            self.run_id,
            "assistant.delta",
            {"delta": "".join(self.parts)},
        )
        self.parts.clear()
        self.size = 0
