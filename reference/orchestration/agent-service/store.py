# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistence ports and an offline in-memory agent registry."""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from geonemo.client.agent_runs import AgentTraceContext, AgentTraceRelation
from geonemo.core.conflicts import ConflictError, RecordNotFoundError

from .admission import AdmittedAgentRoot
from .instance_store import MemoryInstanceStore
from .models import (
    Agent,
    AgentDeployment,
    AgentImport,
    AgentInstance,
    AgentLifecycle,
    AgentRelease,
    Conversation,
    ConversationMessage,
    ConversationSessionStatus,
    DeploymentLog,
    DeploymentStatus,
    ImportStatus,
    MessageReference,
    PlatformRegistrationStatus,
    Run,
    RunEvent,
    RunStatus,
)


class AgentStoreError(RuntimeError):
    pass


class AgentNotFoundError(AgentStoreError, RecordNotFoundError):
    pass


class AgentConflictError(AgentStoreError, ConflictError):
    pass


class AgentStore(Protocol):
    def coordinator(self) -> AbstractContextManager[None]: ...

    def bind_trace_context(self, run_id: str, context: AgentTraceContext) -> Run: ...

    def record_run_trace(
        self, run_id: str, trace_id: str, *, root_span_id: str | None = None
    ) -> None: ...

    def add_trace_relations(self, run_id: str, relations: list[AgentTraceRelation]) -> None: ...

    def run_trace_relations(self, run_id: str) -> list[AgentTraceRelation]: ...

    def runs_trace_relations(self, run_ids: list[str]) -> dict[str, list[AgentTraceRelation]]:
        """Each listed run's trace relations, in one read (a listed run has some, or [])."""
        ...

    def create_instance(
        self,
        *,
        base: AgentRelease,
        admitted: AdmittedAgentRoot,
        name: str,
        specialization: dict[str, Any],
        initial_prompt: str,
        project_id: str,
        collections: list[str],
        swarm_name: str | None,
        ttl_seconds: int | None,
        request_digest: str,
        idempotency_key: str,
        datasets: list[str] | None = None,
    ) -> AgentInstance: ...

    def deployment_conversations(self, deployment_id: str) -> list[Conversation]: ...

    def get_instance(self, instance_id: str) -> AgentInstance: ...

    def instance_for_deployment(self, deployment_id: str) -> AgentInstance | None: ...

    def find_instance_launch(self, key: str) -> AgentInstance | None: ...

    def list_instances(
        self,
        *,
        agent_id: str | None = None,
        live_only: bool = False,
        search: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AgentInstance], int]: ...

    def instance_archive(self, instance_id: str) -> bytes: ...

    def instance_runs(
        self,
        instance_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[Run], int]: ...

    def instance_active_run(self, instance_id: str, *, status: RunStatus) -> Run | None: ...

    def pending_instance_launches(self) -> list[AgentInstance]: ...

    def prepare_instance_conversation(self, instance_id: str) -> Conversation: ...

    def update_instance(self, instance_id: str, **updates: Any) -> AgentInstance: ...

    def cancel_deployment_runs(self, deployment_id: str) -> None: ...

    def deployment_running(self, deployment_id: str) -> bool: ...

    def create_import(
        self,
        admitted: AdmittedAgentRoot,
        *,
        source_repository: str | None,
        source_revision: str | None,
        ci_provenance: dict[str, Any],
    ) -> AgentImport: ...

    def get_import(self, import_id: str) -> AgentImport: ...

    def import_archive(self, import_id: str) -> bytes: ...

    def commit_import(self, import_id: str) -> AgentRelease: ...

    def release_archive(self, release_id: str) -> bytes: ...

    def complete_release_registration(
        self,
        import_id: str,
        release_id: str,
        *,
        workspace: str,
        platform_agent_id: str,
        platform_agent_name: str,
        platform_fileset_name: str,
        platform_config_digest: str,
    ) -> AgentRelease: ...

    def fail_release_registration(
        self, import_id: str, release_id: str, error: str
    ) -> AgentRelease: ...

    def list_agents(self) -> list[Agent]: ...

    def get_agent(self, agent_id: str) -> Agent: ...

    def sync_agent_profiles(
        self,
        profiles: list[dict[str, Any]],
        *,
        source_revision: str,
        synchronized_at: datetime,
    ) -> list[Agent]: ...

    def update_agent_profile(
        self,
        agent_id: str,
        *,
        lifecycle: AgentLifecycle,
        interaction_modes: list[str],
        source_revision: str,
        synchronized_at: datetime,
    ) -> Agent: ...

    def list_releases(self, agent_id: str) -> list[AgentRelease]: ...

    def get_release(self, agent_id: str, release_id: str) -> AgentRelease: ...

    def promote_release(self, agent_id: str, release_id: str, channel: str) -> Agent: ...

    def release_has_successful_canary(self, agent_id: str, release_id: str) -> bool: ...

    def create_deployment(
        self,
        *,
        agent_id: str,
        release_id: str,
        channel: str,
        project_id: str,
        collections: list[str],
        ttl_seconds: int | None,
        owner_id: str | None = None,
        inference_binding: dict | None = None,
        datasets: list[str] | None = None,
    ) -> AgentDeployment: ...

    def list_deployments(self, agent_id: str) -> list[AgentDeployment]: ...

    def list_all_deployments(
        self,
        *,
        agent_id: str | None = None,
        project_id: str | None = None,
        status: DeploymentStatus | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AgentDeployment], int]: ...

    def get_deployment(self, deployment_id: str) -> AgentDeployment: ...

    def update_deployment(
        self,
        deployment_id: str,
        *,
        status: DeploymentStatus,
        platform_deployment_id: str | None = None,
        platform_deployment_name: str | None = None,
        error: str | None = None,
    ) -> AgentDeployment: ...

    def retry_deployment(self, deployment_id: str) -> AgentDeployment: ...

    def append_deployment_log(
        self, deployment_id: str, level: str, message: str
    ) -> DeploymentLog: ...

    def deployment_logs(
        self, deployment_id: str, *, after_sequence: int = 0
    ) -> list[DeploymentLog]: ...

    def create_conversation(
        self,
        *,
        agent_id: str,
        deployment_id: str | None,
        project_id: str,
        title: str | None,
        conversation_id: str | None = None,
    ) -> Conversation: ...

    def list_conversations(self, *, project_id: str | None = None) -> list[Conversation]: ...

    def get_conversation(self, conversation_id: str) -> Conversation: ...

    def conversation_messages(
        self, conversation_id: str, *, through_sequence: int | None = None
    ) -> list[ConversationMessage]: ...

    def set_conversation_platform_session(
        self, conversation_id: str, *, session_id: str, session_name: str
    ) -> Conversation: ...

    def fail_conversation_session(self, conversation_id: str, error: str) -> Conversation: ...

    def begin_conversation_close(self, conversation_id: str) -> Conversation: ...

    def complete_conversation_close(self, conversation_id: str) -> Conversation: ...

    def create_run(
        self,
        conversation_id: str,
        content: str,
        *,
        references: list[MessageReference] | None = None,
        idempotency_key: str | None = None,
        trace_relations: list[AgentTraceRelation] | None = None,
    ) -> Run: ...

    def get_run(self, run_id: str) -> Run: ...

    def list_runs(
        self,
        *,
        agent_id: str | None = None,
        agent_instance_id: str | None = None,
        release_id: str | None = None,
        conversation_id: str | None = None,
        workflow_execution_id: str | None = None,
        related_to_run_id: str | None = None,
        deployment_id: str | None = None,
        project_id: str | None = None,
        status: RunStatus | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[Run], int]: ...

    def run_events(self, run_id: str, *, after_sequence: int = 0) -> list[RunEvent]: ...

    def request_run_cancel(self, run_id: str) -> Run: ...

    def set_run_platform_session(self, run_id: str, session_id: str) -> Run: ...

    def owned_run(self) -> AbstractContextManager[Run | None]: ...

    def recover_interrupted_work(self, *, recover_deployments=True) -> dict[str, int]: ...


def _now() -> datetime:
    return datetime.now(UTC)


def _id() -> str:
    return str(uuid.uuid4())


class MemoryAgentStore(MemoryInstanceStore):
    """Thread-safe executable contract used by API and controller unit tests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.imports: dict[str, AgentImport] = {}
        self.import_archives: dict[str, bytes] = {}
        self.agents: dict[str, Agent] = {}
        self.agent_ids_by_name: dict[str, str] = {}
        self.releases: dict[str, AgentRelease] = {}
        self.release_archives: dict[str, bytes] = {}
        self.release_ids_by_key: dict[tuple[str, str], str] = {}
        self.deployments: dict[str, AgentDeployment] = {}
        self.logs: dict[str, list[DeploymentLog]] = {}
        self.conversations: dict[str, Conversation] = {}
        self.messages: dict[str, list[ConversationMessage]] = {}
        self.runs: dict[str, Run] = {}
        self.trace_relations: dict[str, list[AgentTraceRelation]] = {}
        self.trace_environment = "development"
        self.trace_project = "default"
        self.events: dict[str, list[RunEvent]] = {}

    @staticmethod
    def _copy(value):
        return value.model_copy(deep=True)

    def create_import(
        self,
        admitted: AdmittedAgentRoot,
        *,
        source_repository: str | None,
        source_revision: str | None,
        ci_provenance: dict[str, Any],
    ) -> AgentImport:
        with self._lock:
            for record in self.imports.values():
                if (
                    record.definition_digest == admitted.definition_digest
                    and record.image_digest == admitted.image_digest
                ):
                    return self._copy(record)
            record = AgentImport(
                id=_id(),
                status=ImportStatus.READY,
                agent_name=admitted.agent_name,
                description=admitted.description,
                definition_digest=admitted.definition_digest,
                image_ref=admitted.image_ref,
                image_digest=admitted.image_digest,
                source_repository=source_repository,
                source_revision=source_revision,
                ci_provenance=ci_provenance,
                config=admitted.config,
                skills_revision=admitted.skills_revision,
                skill_paths=list(admitted.skill_paths),
                allowed_tools=list(admitted.allowed_tools),
                files=list(admitted.files),
                created_at=_now(),
            )
            self.imports[record.id] = record
            self.import_archives[record.id] = admitted.archive
            return self._copy(record)

    def get_import(self, import_id: str) -> AgentImport:
        with self._lock:
            try:
                return self._copy(self.imports[import_id])
            except KeyError as exc:
                raise AgentNotFoundError("agent import was not found") from exc

    def import_archive(self, import_id: str) -> bytes:
        with self._lock:
            try:
                return bytes(self.import_archives[import_id])
            except KeyError as exc:
                raise AgentNotFoundError("agent import was not found") from exc

    def commit_import(self, import_id: str) -> AgentRelease:
        with self._lock:
            imported = self.imports.get(import_id)
            if imported is None:
                raise AgentNotFoundError("agent import was not found")
            key = (imported.definition_digest, imported.image_digest)
            existing_id = self.release_ids_by_key.get(key)
            if existing_id is not None:
                existing = self.releases[existing_id]
                imported.status = (
                    ImportStatus.COMMITTED
                    if existing.platform_registration_status
                    == PlatformRegistrationStatus.REGISTERED
                    else ImportStatus.REGISTERING
                )
                imported.committed_release_id = existing_id
                imported.registration_error = None
                if existing.platform_registration_status == PlatformRegistrationStatus.FAILED:
                    existing.platform_registration_status = PlatformRegistrationStatus.REGISTERING
                    existing.platform_registration_error = None
                return self._copy(existing)

            agent_id = self.agent_ids_by_name.get(imported.agent_name)
            if agent_id is None:
                agent_id = _id()
                agent = Agent(
                    id=agent_id,
                    name=imported.agent_name,
                    description=imported.description,
                    created_at=_now(),
                    skill_paths=imported.skill_paths,
                    allowed_tools=imported.allowed_tools,
                )
                self.agents[agent_id] = agent
                self.agent_ids_by_name[agent.name] = agent_id
            else:
                agent = self.agents[agent_id]
                agent.description = imported.description
                agent.skill_paths = list(imported.skill_paths)
                agent.allowed_tools = list(imported.allowed_tools)
            sequence = 1 + sum(r.agent_id == agent_id for r in self.releases.values())
            release = AgentRelease(
                id=_id(),
                agent_id=agent_id,
                sequence=sequence,
                definition_digest=imported.definition_digest,
                image_ref=imported.image_ref,
                image_digest=imported.image_digest,
                source_repository=imported.source_repository,
                source_revision=imported.source_revision,
                ci_provenance=imported.ci_provenance,
                config=imported.config,
                skills_revision=imported.skills_revision,
                skill_paths=imported.skill_paths,
                allowed_tools=imported.allowed_tools,
                files=imported.files,
                created_at=_now(),
            )
            self.releases[release.id] = release
            self.release_archives[release.id] = self.import_archives[import_id]
            self.release_ids_by_key[key] = release.id
            imported.status = ImportStatus.REGISTERING
            imported.committed_release_id = release.id
            return self._copy(release)

    def complete_release_registration(
        self,
        import_id: str,
        release_id: str,
        *,
        workspace: str,
        platform_agent_id: str,
        platform_agent_name: str,
        platform_fileset_name: str,
        platform_config_digest: str,
    ) -> AgentRelease:
        with self._lock:
            imported = self.imports.get(import_id)
            release = self.releases.get(release_id)
            if imported is None or release is None or imported.committed_release_id != release_id:
                raise AgentNotFoundError("agent release registration was not found")
            release.platform_workspace = workspace
            release.platform_agent_id = platform_agent_id
            release.platform_agent_name = platform_agent_name
            release.platform_fileset_name = platform_fileset_name
            release.platform_config_digest = platform_config_digest
            release.platform_registration_status = PlatformRegistrationStatus.REGISTERED
            release.platform_registration_error = None
            release.platform_registered_at = _now()
            imported.status = ImportStatus.COMMITTED
            imported.registration_error = None
            self.agents[release.agent_id].latest_release_id = release.id
            return self._copy(release)

    def fail_release_registration(
        self, import_id: str, release_id: str, error: str
    ) -> AgentRelease:
        with self._lock:
            imported = self.imports.get(import_id)
            release = self.releases.get(release_id)
            if imported is None or release is None or imported.committed_release_id != release_id:
                raise AgentNotFoundError("agent release registration was not found")
            if release.platform_registration_status == PlatformRegistrationStatus.REGISTERED:
                imported.status = ImportStatus.COMMITTED
                imported.registration_error = None
                return self._copy(release)
            bounded = error[:1_000]
            imported.status = ImportStatus.REGISTRATION_FAILED
            imported.registration_error = bounded
            release.platform_registration_status = PlatformRegistrationStatus.FAILED
            release.platform_registration_error = bounded
            return self._copy(release)

    def list_agents(self) -> list[Agent]:
        with self._lock:
            return [
                self._copy(item) for item in sorted(self.agents.values(), key=lambda row: row.name)
            ]

    def get_agent(self, agent_id: str) -> Agent:
        with self._lock:
            try:
                return self._copy(self.agents[agent_id])
            except KeyError as exc:
                raise AgentNotFoundError("agent was not found") from exc

    def sync_agent_profiles(
        self,
        profiles: list[dict[str, Any]],
        *,
        source_revision: str,
        synchronized_at: datetime,
    ) -> list[Agent]:
        with self._lock:
            names = {str(item.get("name", "")) for item in profiles}
            missing = sorted(name for name in names if name not in self.agent_ids_by_name)
            if missing:
                raise AgentNotFoundError(
                    f"catalog contains unpublished agents: {', '.join(missing)}"
                )
            updated: list[Agent] = []
            for profile in profiles:
                agent = self.agents[self.agent_ids_by_name[str(profile["name"])]]
                agent.lifecycle = AgentLifecycle(str(profile["lifecycle"]))
                agent.interaction_modes = list(profile.get("interaction_modes", []))
                agent.source_revision = source_revision
                agent.source_synchronized_at = synchronized_at
                if agent.lifecycle == AgentLifecycle.ARCHIVED:
                    for deployment in self.deployments.values():
                        if (
                            self.instance_for_deployment(deployment.id) is None
                            and deployment.agent_id == agent.id
                            and deployment.status
                            in {
                                DeploymentStatus.PENDING,
                                DeploymentStatus.DEPLOYING,
                                DeploymentStatus.HEALTHY,
                            }
                        ):
                            deployment.status = DeploymentStatus.STOPPING
                            deployment.updated_at = synchronized_at
                            self.append_deployment_log(
                                deployment.id, "info", "Deployment stopping: agent archived"
                            )
                updated.append(self._copy(agent))
            return sorted(updated, key=lambda item: item.name)

    def update_agent_profile(
        self,
        agent_id: str,
        *,
        lifecycle: AgentLifecycle,
        interaction_modes: list[str],
        source_revision: str,
        synchronized_at: datetime,
    ) -> Agent:
        with self._lock:
            agent = self.agents.get(agent_id)
            if agent is None:
                raise AgentNotFoundError("agent was not found")
            agent.lifecycle = lifecycle
            agent.interaction_modes = list(interaction_modes)
            agent.source_revision = source_revision
            agent.source_synchronized_at = synchronized_at
            if lifecycle == AgentLifecycle.ARCHIVED:
                for deployment in self.deployments.values():
                    if (
                        self.instance_for_deployment(deployment.id) is None
                        and deployment.agent_id == agent.id
                        and deployment.status
                        in {
                            DeploymentStatus.PENDING,
                            DeploymentStatus.DEPLOYING,
                            DeploymentStatus.HEALTHY,
                        }
                    ):
                        deployment.status = DeploymentStatus.STOPPING
                        deployment.updated_at = synchronized_at
                        self.append_deployment_log(
                            deployment.id, "info", "Deployment stopping: agent archived"
                        )
            return self._copy(agent)

    def list_releases(self, agent_id: str) -> list[AgentRelease]:
        self.get_agent(agent_id)
        with self._lock:
            rows = [row for row in self.releases.values() if row.agent_id == agent_id]
            return [
                self._copy(row) for row in sorted(rows, key=lambda row: row.sequence, reverse=True)
            ]

    def get_release(self, agent_id: str, release_id: str) -> AgentRelease:
        with self._lock:
            row = self.releases.get(release_id)
            if row is None or row.agent_id != agent_id:
                raise AgentNotFoundError("agent release was not found")
            return self._copy(row)

    def get_release_by_id(self, release_id: str) -> AgentRelease:
        with self._lock:
            try:
                return self._copy(self.releases[release_id])
            except KeyError as exc:
                raise AgentNotFoundError("agent release was not found") from exc

    def release_archive(self, release_id: str) -> bytes:
        with self._lock:
            try:
                return bytes(self.release_archives[release_id])
            except KeyError as exc:
                raise AgentNotFoundError("agent release was not found") from exc

    def promote_release(self, agent_id: str, release_id: str, channel: str) -> Agent:
        with self._lock:
            self.get_release(agent_id, release_id)
            agent = self.agents[agent_id]
            agent.channels[channel] = release_id
            return self._copy(agent)

    def release_has_successful_canary(self, agent_id: str, release_id: str) -> bool:
        with self._lock:
            return any(
                row.agent_id == agent_id
                and row.release_id == release_id
                and row.canary_succeeded_at is not None
                for row in self.deployments.values()
            )

    def create_deployment(
        self,
        *,
        agent_id: str,
        release_id: str,
        channel: str,
        project_id: str,
        collections: list[str],
        ttl_seconds: int | None,
        owner_id: str | None = None,
        inference_binding: dict | None = None,
        datasets: list[str] | None = None,
    ) -> AgentDeployment:
        with self._lock:
            self.get_release(agent_id, release_id)
            now = _now()
            row = AgentDeployment(
                trace_environment=self.trace_environment,
                trace_phoenix_project=self.trace_project,
                id=_id(),
                agent_id=agent_id,
                release_id=release_id,
                channel=channel,
                project_id=project_id,
                collections=collections,
                datasets=list(datasets or []),
                owner_id=owner_id,
                inference_binding=inference_binding or {},
                status=DeploymentStatus.PENDING,
                expires_at=now + timedelta(seconds=ttl_seconds) if ttl_seconds else None,
                created_at=now,
                updated_at=now,
            )
            self.deployments[row.id] = row
            self.logs[row.id] = []
            self.append_deployment_log(row.id, "info", "Deployment queued")
            return self._copy(row)

    def list_deployments(self, agent_id: str) -> list[AgentDeployment]:
        self.get_agent(agent_id)
        with self._lock:
            rows = [row for row in self.deployments.values() if row.agent_id == agent_id]
            return [
                self._copy(row)
                for row in sorted(rows, key=lambda row: row.created_at, reverse=True)
            ]

    def list_all_deployments(
        self,
        *,
        agent_id: str | None = None,
        project_id: str | None = None,
        status: DeploymentStatus | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AgentDeployment], int]:
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        with self._lock:
            rows = [
                row
                for row in self.deployments.values()
                if (agent_id is None or row.agent_id == agent_id)
                and (project_id is None or row.project_id == project_id)
                and (status is None or row.status == status)
                and (from_time is None or row.created_at >= from_time)
                and (to_time is None or row.created_at <= to_time)
            ]
        rows.sort(key=lambda row: (row.created_at, row.id), reverse=True)
        return [self._copy(row) for row in rows[offset : offset + limit]], len(rows)

    def get_deployment(self, deployment_id: str) -> AgentDeployment:
        with self._lock:
            try:
                return self._copy(self.deployments[deployment_id])
            except KeyError as exc:
                raise AgentNotFoundError("deployment was not found") from exc

    def update_deployment(
        self,
        deployment_id: str,
        *,
        status: DeploymentStatus,
        platform_deployment_id: str | None = None,
        platform_deployment_name: str | None = None,
        error: str | None = None,
    ) -> AgentDeployment:
        with self._lock:
            row = self.deployments.get(deployment_id)
            if row is None:
                raise AgentNotFoundError("deployment was not found")
            # A late provisioning result must preserve a concurrently accepted stop.
            if not (row.status == DeploymentStatus.STOPPING and status == DeploymentStatus.HEALTHY):
                row.status = status
            if platform_deployment_id is not None:
                row.platform_deployment_id = platform_deployment_id
            if platform_deployment_name is not None:
                row.platform_deployment_name = platform_deployment_name
            row.error = error
            row.updated_at = _now()
            return self._copy(row)

    def retry_deployment(self, deployment_id: str) -> AgentDeployment:
        with self._lock:
            row = self.deployments.get(deployment_id)
            if row is None:
                raise AgentNotFoundError("deployment was not found")
            if row.status not in {
                DeploymentStatus.FAILED,
                DeploymentStatus.STOPPED,
            }:
                raise AgentConflictError("only failed or stopped deployments can be retried")
            row.status = DeploymentStatus.PENDING
            row.platform_deployment_id = None
            row.error = None
            row.updated_at = _now()
            self.append_deployment_log(row.id, "info", "Deployment retry queued")
            return self._copy(row)

    def append_deployment_log(self, deployment_id: str, level: str, message: str) -> DeploymentLog:
        with self._lock:
            if deployment_id not in self.deployments:
                raise AgentNotFoundError("deployment was not found")
            entries = self.logs.setdefault(deployment_id, [])
            row = DeploymentLog(
                sequence=len(entries) + 1,
                timestamp=_now(),
                level=level,
                message=message[:16_384],
            )
            entries.append(row)
            return self._copy(row)

    def deployment_logs(
        self, deployment_id: str, *, after_sequence: int = 0
    ) -> list[DeploymentLog]:
        self.get_deployment(deployment_id)
        with self._lock:
            return [
                self._copy(row)
                for row in self.logs.get(deployment_id, [])
                if row.sequence > after_sequence
            ]

    def create_conversation(
        self,
        *,
        agent_id: str,
        deployment_id: str | None,
        project_id: str,
        title: str | None,
        conversation_id: str | None = None,
    ) -> Conversation:
        with self._lock:
            if conversation_id and conversation_id in self.conversations:
                existing = self.conversations[conversation_id]
                if (existing.agent_id, existing.deployment_id, existing.project_id) != (
                    agent_id,
                    deployment_id,
                    project_id,
                ):
                    raise AgentConflictError("conversation identity changed")
                return self._copy(existing)
            self.get_agent(agent_id)
            if deployment_id is not None:
                deployment = self.get_deployment(deployment_id)
                if deployment.agent_id != agent_id:
                    raise AgentConflictError("deployment belongs to another agent")
                if deployment.project_id != project_id:
                    raise AgentConflictError("deployment belongs to another project")
                if deployment.status != DeploymentStatus.HEALTHY:
                    raise AgentConflictError("conversation deployment is not healthy")
            else:
                candidates = [
                    row
                    for row in self.deployments.values()
                    if row.agent_id == agent_id
                    and row.project_id == project_id
                    and row.status == DeploymentStatus.HEALTHY
                ]
                if not candidates:
                    raise AgentConflictError("agent has no healthy deployment for this project")
                deployment = max(candidates, key=lambda row: row.updated_at)
            now = _now()
            row = Conversation(
                id=conversation_id or _id(),
                agent_id=agent_id,
                deployment_id=deployment.id,
                release_id=deployment.release_id,
                project_id=project_id,
                collections=list(deployment.collections),
                title=title,
                created_at=now,
                updated_at=now,
            )
            self.conversations[row.id] = row
            self.messages[row.id] = []
            return self._copy(row)

    def list_conversations(self, *, project_id: str | None = None) -> list[Conversation]:
        with self._lock:
            rows = [
                row
                for row in self.conversations.values()
                if project_id is None or row.project_id == project_id
            ]
            return [
                self._copy(row)
                for row in sorted(rows, key=lambda row: row.updated_at, reverse=True)
            ]

    def get_conversation(self, conversation_id: str) -> Conversation:
        with self._lock:
            try:
                return self._copy(self.conversations[conversation_id])
            except KeyError as exc:
                raise AgentNotFoundError("conversation was not found") from exc

    def conversation_messages(
        self, conversation_id: str, *, through_sequence: int | None = None
    ) -> list[ConversationMessage]:
        self.get_conversation(conversation_id)
        with self._lock:
            return [
                self._copy(row)
                for row in self.messages.get(conversation_id, [])
                if through_sequence is None or row.sequence <= through_sequence
            ]

    def set_conversation_platform_session(
        self, conversation_id: str, *, session_id: str, session_name: str
    ) -> Conversation:
        with self._lock:
            row = self.conversations.get(conversation_id)
            if row is None:
                raise AgentNotFoundError("conversation was not found")
            if (
                row.session_status
                in {
                    ConversationSessionStatus.CLOSING,
                    ConversationSessionStatus.CLOSED,
                }
                or row.close_requested_at is not None
            ):
                raise AgentConflictError("conversation is closing or closed")
            if row.platform_session_id and row.platform_session_id != session_id:
                raise AgentConflictError("conversation session identity changed")
            row.platform_session_id = session_id
            row.platform_session_name = session_name
            row.session_status = ConversationSessionStatus.READY
            row.session_error = None
            row.session_created_at = row.session_created_at or _now()
            row.updated_at = _now()
            return self._copy(row)

    def fail_conversation_session(self, conversation_id: str, error: str) -> Conversation:
        with self._lock:
            row = self.conversations.get(conversation_id)
            if row is None:
                raise AgentNotFoundError("conversation was not found")
            if row.session_status == ConversationSessionStatus.CLOSED:
                return self._copy(row)
            row.session_status = ConversationSessionStatus.FAILED
            row.session_error = error[:1_000]
            row.updated_at = _now()
            return self._copy(row)

    def begin_conversation_close(self, conversation_id: str) -> Conversation:
        with self._lock:
            row = self.conversations.get(conversation_id)
            if row is None:
                raise AgentNotFoundError("conversation was not found")
            if row.session_status == ConversationSessionStatus.CLOSED:
                return self._copy(row)
            if row.session_status == ConversationSessionStatus.CLOSING:
                raise AgentConflictError("conversation close is already in progress")
            if any(
                run.conversation_id == conversation_id
                and run.status in {RunStatus.QUEUED, RunStatus.RUNNING}
                for run in self.runs.values()
            ):
                raise AgentConflictError("conversation has an active run")
            row.session_status = ConversationSessionStatus.CLOSING
            row.session_error = None
            row.close_requested_at = row.close_requested_at or _now()
            row.updated_at = _now()
            return self._copy(row)

    def complete_conversation_close(self, conversation_id: str) -> Conversation:
        with self._lock:
            row = self.conversations.get(conversation_id)
            if row is None:
                raise AgentNotFoundError("conversation was not found")
            if row.session_status == ConversationSessionStatus.CLOSED:
                return self._copy(row)
            if (
                row.session_status != ConversationSessionStatus.CLOSING
                or row.close_requested_at is None
            ):
                raise AgentConflictError("conversation close was not claimed")
            row.session_status = ConversationSessionStatus.CLOSED
            row.closed_at = row.closed_at or _now()
            row.updated_at = _now()
            return self._copy(row)

    def create_run(
        self,
        conversation_id: str,
        content: str,
        *,
        references: list[MessageReference] | None = None,
        idempotency_key: str | None = None,
        trace_relations: list[AgentTraceRelation] | None = None,
    ) -> Run:
        with self._lock:
            references = list(references or [])
            conversation = self.conversations.get(conversation_id)
            if conversation is None:
                raise AgentNotFoundError("conversation was not found")
            if (
                conversation.session_status
                in {
                    ConversationSessionStatus.CLOSING,
                    ConversationSessionStatus.CLOSED,
                }
                or conversation.close_requested_at is not None
            ):
                raise AgentConflictError("conversation is closing or closed")
            if idempotency_key is not None:
                for existing in self.runs.values():
                    if (
                        existing.conversation_id == conversation_id
                        and existing.idempotency_key == idempotency_key
                    ):
                        messages = self.messages.get(conversation_id, [])
                        original = next(
                            item for item in messages if item.id == existing.input_message_id
                        )
                        if original.content != content or original.references != references:
                            raise AgentConflictError(
                                "idempotency key was already used with another message"
                            )
                        return self._copy(existing)
            if self.instance_for_deployment(conversation.deployment_id) is None and any(
                row.conversation_id == conversation_id
                and row.status in {RunStatus.QUEUED, RunStatus.RUNNING}
                for row in self.runs.values()
            ):
                raise AgentConflictError("conversation already has an active run")
            deployment = self.get_deployment(conversation.deployment_id)
            if deployment.status != DeploymentStatus.HEALTHY or (
                deployment.expires_at is not None and deployment.expires_at <= _now()
            ):
                raise AgentConflictError("conversation deployment is not healthy or has expired")
            messages = self.messages.setdefault(conversation_id, [])
            message = ConversationMessage(
                id=_id(),
                conversation_id=conversation_id,
                sequence=len(messages) + 1,
                role="user",
                content=content,
                references=references,
                created_at=_now(),
            )
            messages.append(message)
            row = Run(
                id=_id(),
                conversation_id=conversation_id,
                deployment_id=deployment.id,
                status=RunStatus.QUEUED,
                input_message_id=message.id,
                input_sequence=message.sequence,
                idempotency_key=idempotency_key,
                created_at=_now(),
            )
            instance = self.instance_for_deployment(deployment.id)
            memberships = (
                trace_relations
                if trace_relations is not None
                else [AgentTraceRelation(workflow_execution_id=str(uuid.uuid4()))]
            )
            executions = sorted(
                {
                    relation.workflow_execution_id
                    for relation in memberships
                    if relation.workflow_execution_id
                }
            )
            row.trace_context = AgentTraceContext(
                workflow_execution_ids=tuple(executions[:128]) or None,
                workflow_execution_count=len(executions) or None,
                environment=deployment.trace_environment or self.trace_environment,
                phoenix_project=deployment.trace_phoenix_project or self.trace_project,
                project_id=deployment.project_id,
                agent_id=deployment.agent_id,
                release_id=deployment.release_id,
                deployment_id=deployment.id,
                agent_instance_id=instance.id if instance else None,
                run_id=row.id,
                conversation_id=conversation_id,
            )
            message.run_id = row.id
            self.runs[row.id] = row
            self.trace_relations[row.id] = list(memberships)
            self.events[row.id] = []
            self.append_run_event(row.id, "run.queued", {"deployment_id": deployment.id})
            conversation.deployment_id = deployment.id
            conversation.updated_at = _now()
            return self._copy(row)

    def get_run(self, run_id: str) -> Run:
        with self._lock:
            try:
                return self._copy(self.runs[run_id])
            except KeyError as exc:
                raise AgentNotFoundError("run was not found") from exc

    def list_runs(
        self,
        *,
        agent_id: str | None = None,
        agent_instance_id: str | None = None,
        release_id: str | None = None,
        conversation_id: str | None = None,
        workflow_execution_id: str | None = None,
        related_to_run_id: str | None = None,
        deployment_id: str | None = None,
        project_id: str | None = None,
        status: RunStatus | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[Run], int]:
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        with self._lock:
            rows = []
            for row in self.runs.values():
                deployment = self.deployments[row.deployment_id]
                instance = self.instance_for_deployment(deployment.id)
                memberships = {
                    r.workflow_execution_id
                    for r in self.trace_relations.get(row.id, [])
                    if r.workflow_execution_id
                }
                related_memberships = {
                    r.workflow_execution_id
                    for r in self.trace_relations.get(related_to_run_id, [])
                    if r.workflow_execution_id
                }
                if (
                    (agent_id is None or deployment.agent_id == agent_id)
                    and (
                        agent_instance_id is None
                        or instance is not None
                        and instance.id == agent_instance_id
                    )
                    and (release_id is None or deployment.release_id == release_id)
                    and (conversation_id is None or row.conversation_id == conversation_id)
                    and (workflow_execution_id is None or workflow_execution_id in memberships)
                    and (
                        related_to_run_id is None
                        or row.id != related_to_run_id
                        and (
                            bool(memberships & related_memberships)
                            or any(
                                r.predecessor_run_id == related_to_run_id
                                for r in self.trace_relations.get(row.id, [])
                            )
                            or any(
                                r.predecessor_run_id == row.id
                                for r in self.trace_relations.get(related_to_run_id, [])
                            )
                        )
                    )
                    and (deployment_id is None or row.deployment_id == deployment_id)
                    and (project_id is None or deployment.project_id == project_id)
                    and (status is None or row.status == status)
                    and (from_time is None or row.created_at >= from_time)
                    and (to_time is None or row.created_at <= to_time)
                ):
                    rows.append(row)
        rows.sort(key=lambda row: (row.created_at, row.id), reverse=True)
        return [self._copy(row) for row in rows[offset : offset + limit]], len(rows)

    def bind_trace_context(self, run_id: str, context: AgentTraceContext) -> Run:
        with self._lock:
            row = self.runs[run_id]
            deployment = self.deployments[row.deployment_id]
            if (
                context.run_id,
                context.conversation_id,
                context.deployment_id,
                context.agent_id,
                context.release_id,
                context.project_id,
            ) != (
                row.id,
                row.conversation_id,
                row.deployment_id,
                deployment.agent_id,
                deployment.release_id,
                deployment.project_id,
            ):
                raise AgentConflictError("run trace identity does not match durable scope")
            instance = self.instance_for_deployment(deployment.id)
            if context.agent_instance_id != (instance.id if instance else None):
                raise AgentConflictError("run trace identity does not match durable instance")
            if (
                deployment.trace_environment and context.environment != deployment.trace_environment
            ) or (
                deployment.trace_phoenix_project
                and context.phoenix_project != deployment.trace_phoenix_project
            ):
                raise AgentConflictError(
                    "run trace identity does not match durable deployment trace scope"
                )
            if row.trace_context is not None and row.trace_context != context:
                raise AgentConflictError("run trace identity is immutable")
            row.trace_context = context
            return self._copy(row)

    def record_run_trace(
        self, run_id: str, trace_id: str, *, root_span_id: str | None = None
    ) -> None:
        with self._lock:
            row = self.runs[run_id]
            if row.trace_id is not None and row.trace_id != trace_id:
                raise AgentConflictError("run trace receipt is immutable")
            if (
                row.trace_root_span_id is not None
                and root_span_id is not None
                and row.trace_root_span_id != root_span_id
            ):
                raise AgentConflictError("run root span receipt is immutable")
            row.trace_id = trace_id
            row.trace_root_span_id = row.trace_root_span_id or root_span_id

    def add_trace_relations(self, run_id: str, relations: list[AgentTraceRelation]) -> None:
        self.get_run(run_id)
        with self._lock:
            rows = self.trace_relations.setdefault(run_id, [])
            for relation in relations:
                if relation not in rows:
                    rows.append(relation)

    def run_trace_relations(self, run_id: str) -> list[AgentTraceRelation]:
        self.get_run(run_id)
        with self._lock:
            return list(self.trace_relations.get(run_id, []))

    def runs_trace_relations(self, run_ids: list[str]) -> dict[str, list[AgentTraceRelation]]:
        with self._lock:
            return {run_id: list(self.trace_relations.get(run_id, [])) for run_id in run_ids}

    def run_events(self, run_id: str, *, after_sequence: int = 0) -> list[RunEvent]:
        self.get_run(run_id)
        with self._lock:
            return [
                self._copy(row)
                for row in self.events.get(run_id, [])
                if row.sequence > after_sequence
            ]

    def append_run_event(self, run_id: str, event: str, data: dict[str, Any]) -> RunEvent:
        with self._lock:
            if run_id not in self.runs:
                raise AgentNotFoundError("run was not found")
            entries = self.events.setdefault(run_id, [])
            row = RunEvent(
                run_id=run_id,
                sequence=len(entries) + 1,
                event=event,
                data=data,
                created_at=_now(),
            )
            entries.append(row)
            return self._copy(row)

    def request_run_cancel(self, run_id: str) -> Run:
        with self._lock:
            row = self.runs.get(run_id)
            if row is None:
                raise AgentNotFoundError("run was not found")
            if row.status in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}:
                return self._copy(row)
            row.cancel_requested = True
            if row.status == RunStatus.QUEUED:
                row.status = RunStatus.CANCELLED
                row.completed_at = _now()
                self.append_run_event(run_id, "run.cancelled", {})
            else:
                self.append_run_event(run_id, "run.cancellation_requested", {})
            return self._copy(row)

    def claim_deployment(self) -> AgentDeployment | None:
        with self._lock:
            now = _now()
            for row in self.deployments.values():
                if (
                    row.expires_at is not None
                    and row.expires_at <= now
                    and row.status
                    in {
                        DeploymentStatus.PENDING,
                        DeploymentStatus.DEPLOYING,
                        DeploymentStatus.HEALTHY,
                    }
                ):
                    row.status = DeploymentStatus.STOPPING
                    row.updated_at = now
            eligible = [
                row
                for row in self.deployments.values()
                if row.status in {DeploymentStatus.PENDING, DeploymentStatus.STOPPING}
            ]
            if not eligible:
                return None
            row = min(eligible, key=lambda item: item.updated_at)
            if row.status == DeploymentStatus.PENDING:
                row.status = DeploymentStatus.DEPLOYING
                row.updated_at = now
            return self._copy(row)

    def claim_run(self) -> Run | None:
        with self._lock:
            queued = [
                row
                for row in self.runs.values()
                if row.status == RunStatus.QUEUED
                and not row.cancel_requested
                and self.deployments[row.deployment_id].status == DeploymentStatus.HEALTHY
                and (
                    self.deployments[row.deployment_id].expires_at is None
                    or self.deployments[row.deployment_id].expires_at > _now()
                )
                and not any(
                    other.deployment_id == row.deployment_id and other.status == RunStatus.RUNNING
                    for other in self.runs.values()
                )
            ]
            if not queued:
                return None
            row = min(queued, key=lambda item: item.created_at)
            row.status = RunStatus.RUNNING
            row.started_at = _now()
            self.append_run_event(row.id, "run.started", {})
            return self._copy(row)

    def complete_run(
        self,
        run_id: str,
        *,
        content: str,
        platform_session_id: str,
        trace_id: str | None,
        trace_url: str | None,
    ) -> Run:
        with self._lock:
            row = self.runs.get(run_id)
            if row is None:
                raise AgentNotFoundError("run was not found")
            if row.status != RunStatus.RUNNING:
                raise AgentConflictError("run execution ownership is no longer active")
            messages = self.messages[row.conversation_id]
            message = ConversationMessage(
                id=_id(),
                conversation_id=row.conversation_id,
                run_id=run_id,
                sequence=len(messages) + 1,
                role="assistant",
                content=content,
                created_at=_now(),
            )
            messages.append(message)
            row.status = RunStatus.SUCCEEDED
            row.output_message_id = message.id
            row.platform_session_id = platform_session_id
            row.trace_id = row.trace_id or trace_id
            row.trace_url = row.trace_url or trace_url
            row.completed_at = _now()
            self.deployments[row.deployment_id].canary_succeeded_at = row.completed_at
            self.conversations[row.conversation_id].updated_at = _now()
            self.append_run_event(
                run_id,
                "run.succeeded",
                {"message_id": message.id, "trace_id": trace_id, "trace_url": trace_url},
            )
            return self._copy(row)

    def set_run_platform_session(self, run_id: str, session_id: str) -> Run:
        with self._lock:
            row = self.runs.get(run_id)
            if row is None:
                raise AgentNotFoundError("run was not found")
            row.platform_session_id = session_id
            return self._copy(row)

    @contextmanager
    def owned_run(self):
        with self._lock:
            run = self.claim_run()
            if not hasattr(self, "_execution_owners"):
                self._execution_owners = set()
            if run is not None:
                self._execution_owners.add(run.id)
        try:
            yield run
        finally:
            if run is not None:
                with self._lock:
                    self._execution_owners.discard(run.id)

    def recover_interrupted_work(self, *, recover_deployments=True) -> dict[str, int]:
        with self._lock:
            runs = 0
            deployments = 0
            for row in self.runs.values():
                if row.status == RunStatus.RUNNING and row.id not in getattr(
                    self, "_execution_owners", set()
                ):
                    row.status = RunStatus.FAILED
                    row.error = "worker_interrupted"
                    row.completed_at = _now()
                    self.append_run_event(row.id, "run.failed", {"error": "worker_interrupted"})
                    runs += 1
            for row in self.deployments.values():
                if recover_deployments and row.status == DeploymentStatus.DEPLOYING:
                    row.status = DeploymentStatus.FAILED
                    row.error = "worker_interrupted"
                    row.updated_at = _now()
                    self.append_deployment_log(row.id, "error", "worker_interrupted")
                    deployments += 1
            return {"runs": runs, "deployments": deployments}

    def fail_run(
        self,
        run_id: str,
        error: str,
        *,
        trace_id: str | None = None,
        trace_url: str | None = None,
    ) -> Run:
        with self._lock:
            row = self.runs.get(run_id)
            if row is None:
                raise AgentNotFoundError("run was not found")
            if row.status not in {RunStatus.QUEUED, RunStatus.RUNNING}:
                return self._copy(row)
            row.status = RunStatus.FAILED
            row.error = error[:16_384]
            row.trace_id = row.trace_id or trace_id
            row.trace_url = row.trace_url or trace_url
            row.completed_at = _now()
            self.append_run_event(
                run_id,
                "run.failed",
                {"error": error[:2_048], "trace_id": trace_id, "trace_url": trace_url},
            )
            return self._copy(row)

    def cancel_running_run(self, run_id: str) -> Run:
        with self._lock:
            row = self.runs.get(run_id)
            if row is None:
                raise AgentNotFoundError("run was not found")
            if row.status != RunStatus.RUNNING:
                return self._copy(row)
            row.status = RunStatus.CANCELLED
            row.cancel_requested = True
            row.completed_at = _now()
            self.append_run_event(run_id, "run.cancelled", {})
            return self._copy(row)


def json_document(value: Any) -> str:
    """Canonical JSON helper shared by SQL adapters and contract tests."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
