# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PostgreSQL implementation of persistent agent state."""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from geonemo.client.agent_runs import AgentTraceContext, AgentTraceRelation

from .admission import AdmittedAgentRoot
from .instance_store import PostgresInstanceStore
from .models import (
    Agent,
    AgentDeployment,
    AgentImport,
    AgentLifecycle,
    AgentRelease,
    Conversation,
    ConversationMessage,
    ConversationSessionStatus,
    DeploymentLog,
    DeploymentStatus,
    MessageReference,
    Run,
    RunEvent,
    RunStatus,
)
from .store import AgentConflictError, AgentNotFoundError

_IMPORT_COLUMNS = """
    id::text, status, agent_name, description, definition_digest,
    image_ref, image_digest, source_repository, source_revision,
    ci_provenance, config, skills_revision, skill_paths, allowed_tools,
    files, created_at, committed_release_id::text, registration_error
"""
_RELEASE_COLUMNS = """
    id::text, agent_id::text, sequence, definition_digest, image_ref,
    image_digest, source_repository, source_revision, ci_provenance,
    config, skills_revision, skill_paths, allowed_tools, files, created_at,
    platform_workspace, platform_agent_id, platform_agent_name,
    platform_fileset_name, platform_config_digest, platform_registration_status,
    platform_registration_error, platform_registered_at
"""
_DEPLOYMENT_COLUMNS = """
    id::text, agent_id::text, release_id::text, channel, project_id,
    trace_environment, trace_phoenix_project,
    owner_id, inference_binding, collections, datasets, status, expires_at, platform_deployment_id,
    platform_deployment_name, error, canary_succeeded_at,
    created_at, updated_at
"""
_CONVERSATION_COLUMNS = """
    id::text, agent_id::text, deployment_id::text, release_id::text,
    project_id, collections, title, platform_session_id, platform_session_name,
    session_status, session_error, session_created_at, close_requested_at, closed_at,
    created_at, updated_at
"""
_MESSAGE_COLUMNS = """
    id::text, conversation_id::text, run_id::text, sequence, role,
    content, reference_data AS references, created_at
"""
_RUN_COLUMNS = """
    id::text, conversation_id::text, deployment_id::text, status,
    input_message_id::text, input_sequence, idempotency_key,
    output_message_id::text, platform_session_id,
    trace_context, trace_root_span_id, trace_id, trace_url, error, cancel_requested,
    created_at, started_at,
    completed_at
"""


def _now() -> datetime:
    return datetime.now(UTC)


def _id() -> str:
    return str(uuid.uuid4())


class PostgresAgentStore(PostgresInstanceStore):
    """Least-privilege PostgreSQL data-plane adapter for agent hosting."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._schema_ready = False
        self.trace_environment = "development"
        self.trace_project = "default"

    def _connect(self):
        import psycopg

        return psycopg.connect(self.dsn, row_factory=dict_row)

    def ensure_schema(self) -> None:
        from .schema import apply_agent_schema

        with self._connect() as connection:
            apply_agent_schema(connection)
        self._schema_ready = True

    def verify_schema(self) -> None:
        if self._schema_ready:
            return
        with self._connect() as connection:
            row = connection.execute(
                "SELECT to_regclass('geonemo_agents.agent_releases')::text AS releases, "
                "to_regclass('geonemo_agents.runs')::text AS runs, "
                "to_regclass('geonemo_agents.instances')::text AS instances, "
                "to_regclass('geonemo_agents.access_records')::text AS access_records, "
                "to_regclass('geonemo_agents.trace_relations')::text AS trace_relations, "
                "EXISTS (SELECT 1 FROM information_schema.columns "
                "WHERE table_schema='geonemo_agents' "
                "AND table_name='runs' AND column_name='trace_context') AS trace_context, "
                "EXISTS (SELECT 1 FROM information_schema.columns "
                "WHERE table_schema='geonemo_agents' "
                "AND table_name='runs' AND column_name='trace_root_span_id') "
                "AS trace_root_span_id, "
                "EXISTS (SELECT 1 FROM information_schema.columns "
                "WHERE table_schema='geonemo_agents' "
                "AND table_name='deployments' AND column_name='datasets') AS datasets"
            ).fetchone()
        if (
            not row
            or not row["releases"]
            or not row["runs"]
            or not row["instances"]
            or not row.get("access_records")
            or not row.get("trace_relations")
            or not row.get("trace_context")
            or not row.get("trace_root_span_id")
            or not row.get("datasets")
        ):
            raise ConnectionError(
                "agent schema is unavailable; run 'geonemo-services database migrate'"
            )
        self._schema_ready = True

    @staticmethod
    def _import(row: dict[str, Any]) -> AgentImport:
        return AgentImport.model_validate(row)

    @staticmethod
    def _release(row: dict[str, Any]) -> AgentRelease:
        return AgentRelease.model_validate(row)

    @staticmethod
    def _deployment(row: dict[str, Any]) -> AgentDeployment:
        return AgentDeployment.model_validate(row)

    @staticmethod
    def _conversation(row: dict[str, Any]) -> Conversation:
        return Conversation.model_validate(row)

    @staticmethod
    def _message(row: dict[str, Any]) -> ConversationMessage:
        return ConversationMessage.model_validate(row)

    @staticmethod
    def _run(row: dict[str, Any]) -> Run:
        return Run.model_validate(row)

    def create_import(
        self,
        admitted: AdmittedAgentRoot,
        *,
        source_repository: str | None,
        source_revision: str | None,
        ci_provenance: dict[str, Any],
    ) -> AgentImport:
        self.verify_schema()
        with self._connect() as connection:
            existing = connection.execute(
                f"SELECT {_IMPORT_COLUMNS} FROM geonemo_agents.agent_imports "
                "WHERE definition_digest=%s AND image_digest=%s",
                (admitted.definition_digest, admitted.image_digest),
            ).fetchone()
            if existing:
                return self._import(existing)
            row = connection.execute(
                f"""
                INSERT INTO geonemo_agents.agent_imports (
                    id, status, agent_name, description, definition_digest,
                    image_ref, image_digest, source_repository, source_revision,
                    ci_provenance, config, skills_revision, skill_paths,
                    allowed_tools, files, agent_root
                ) VALUES (
                    %s, 'ready', %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s
                ) RETURNING {_IMPORT_COLUMNS}
                """,
                (
                    _id(),
                    admitted.agent_name,
                    admitted.description,
                    admitted.definition_digest,
                    admitted.image_ref,
                    admitted.image_digest,
                    source_repository,
                    source_revision,
                    Jsonb(ci_provenance),
                    Jsonb(admitted.config),
                    admitted.skills_revision,
                    Jsonb(list(admitted.skill_paths)),
                    Jsonb(list(admitted.allowed_tools)),
                    Jsonb(list(admitted.files)),
                    admitted.archive,
                ),
            ).fetchone()
        return self._import(row)

    def get_import(self, import_id: str) -> AgentImport:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {_IMPORT_COLUMNS} FROM geonemo_agents.agent_imports WHERE id=%s",
                (import_id,),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("agent import was not found")
        return self._import(row)

    def import_archive(self, import_id: str) -> bytes:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT agent_root FROM geonemo_agents.agent_imports WHERE id=%s",
                (import_id,),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("agent import was not found")
        return bytes(row["agent_root"])

    def commit_import(self, import_id: str) -> AgentRelease:
        self.verify_schema()
        with self._connect() as connection:
            imported = connection.execute(
                "SELECT *, id::text AS id_text, committed_release_id::text AS committed_text "
                "FROM geonemo_agents.agent_imports WHERE id=%s FOR UPDATE",
                (import_id,),
            ).fetchone()
            if imported is None:
                raise AgentNotFoundError("agent import was not found")
            existing = connection.execute(
                f"SELECT {_RELEASE_COLUMNS} FROM geonemo_agents.agent_releases "
                "WHERE definition_digest=%s AND image_digest=%s",
                (imported["definition_digest"], imported["image_digest"]),
            ).fetchone()
            if existing is not None:
                next_status = (
                    "committed"
                    if existing["platform_registration_status"] == "registered"
                    else "registering"
                )
                connection.execute(
                    "UPDATE geonemo_agents.agent_imports SET status=%s, "
                    "committed_release_id=%s, registration_error=NULL WHERE id=%s",
                    (next_status, existing["id"], import_id),
                )
                if existing["platform_registration_status"] == "failed":
                    existing = connection.execute(
                        f"UPDATE geonemo_agents.agent_releases SET "
                        "platform_registration_status='registering', "
                        "platform_registration_error=NULL WHERE id=%s "
                        f"RETURNING {_RELEASE_COLUMNS}",
                        (existing["id"],),
                    ).fetchone()
                return self._release(existing)

            agent_id = _id()
            agent = connection.execute(
                """
                INSERT INTO geonemo_agents.agents (
                    id, name, description, skill_paths, allowed_tools
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (name) DO UPDATE SET
                    description=EXCLUDED.description,
                    skill_paths=EXCLUDED.skill_paths,
                    allowed_tools=EXCLUDED.allowed_tools,
                    updated_at=now()
                RETURNING id::text
                """,
                (
                    agent_id,
                    imported["agent_name"],
                    imported["description"],
                    Jsonb(imported["skill_paths"]),
                    Jsonb(imported["allowed_tools"]),
                ),
            ).fetchone()
            agent_id = agent["id"]
            connection.execute(
                "SELECT id FROM geonemo_agents.agents WHERE id=%s FOR UPDATE",
                (agent_id,),
            )
            sequence = connection.execute(
                "SELECT COALESCE(max(sequence), 0) + 1 AS sequence "
                "FROM geonemo_agents.agent_releases WHERE agent_id=%s",
                (agent_id,),
            ).fetchone()["sequence"]
            release_id = _id()
            release = connection.execute(
                f"""
                INSERT INTO geonemo_agents.agent_releases (
                    id, agent_id, sequence, definition_digest, image_ref,
                    image_digest, source_repository, source_revision,
                    ci_provenance, config, skills_revision, skill_paths,
                    allowed_tools, files, agent_root
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s
                ) RETURNING {_RELEASE_COLUMNS}
                """,
                (
                    release_id,
                    agent_id,
                    sequence,
                    imported["definition_digest"],
                    imported["image_ref"],
                    imported["image_digest"],
                    imported["source_repository"],
                    imported["source_revision"],
                    Jsonb(imported["ci_provenance"]),
                    Jsonb(imported["config"]),
                    imported["skills_revision"],
                    Jsonb(imported["skill_paths"]),
                    Jsonb(imported["allowed_tools"]),
                    Jsonb(imported["files"]),
                    imported["agent_root"],
                ),
            ).fetchone()
            connection.execute(
                "UPDATE geonemo_agents.agent_imports SET status='registering', "
                "committed_release_id=%s WHERE id=%s",
                (release_id, import_id),
            )
        return self._release(release)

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
        self.verify_schema()
        with self._connect() as connection:
            imported = connection.execute(
                "SELECT committed_release_id FROM geonemo_agents.agent_imports "
                "WHERE id=%s FOR UPDATE",
                (import_id,),
            ).fetchone()
            if imported is None or str(imported["committed_release_id"]) != release_id:
                raise AgentNotFoundError("agent release registration was not found")
            release = connection.execute(
                f"""
                UPDATE geonemo_agents.agent_releases SET
                    platform_workspace=%s,
                    platform_agent_id=%s,
                    platform_agent_name=%s,
                    platform_fileset_name=%s,
                    platform_config_digest=%s,
                    platform_registration_status='registered',
                    platform_registration_error=NULL,
                    platform_registered_at=now()
                WHERE id=%s
                RETURNING {_RELEASE_COLUMNS}
                """,
                (
                    workspace,
                    platform_agent_id,
                    platform_agent_name,
                    platform_fileset_name,
                    platform_config_digest,
                    release_id,
                ),
            ).fetchone()
            if release is None:
                raise AgentNotFoundError("agent release registration was not found")
            connection.execute(
                "UPDATE geonemo_agents.agent_imports SET status='committed', "
                "registration_error=NULL WHERE id=%s",
                (import_id,),
            )
            connection.execute(
                "UPDATE geonemo_agents.agents SET latest_release_id=%s, updated_at=now() "
                "WHERE id=%s",
                (release_id, release["agent_id"]),
            )
        return self._release(release)

    def fail_release_registration(
        self, import_id: str, release_id: str, error: str
    ) -> AgentRelease:
        self.verify_schema()
        bounded = error[:1_000]
        with self._connect() as connection:
            imported = connection.execute(
                "SELECT id FROM geonemo_agents.agent_imports "
                "WHERE id=%s AND committed_release_id=%s FOR UPDATE",
                (import_id, release_id),
            ).fetchone()
            if imported is None:
                raise AgentNotFoundError("agent release registration was not found")
            release = connection.execute(
                f"SELECT {_RELEASE_COLUMNS} FROM geonemo_agents.agent_releases "
                "WHERE id=%s FOR UPDATE",
                (release_id,),
            ).fetchone()
            if release is None:
                raise AgentNotFoundError("agent release registration was not found")
            if release["platform_registration_status"] == "registered":
                connection.execute(
                    "UPDATE geonemo_agents.agent_imports SET status='committed', "
                    "registration_error=NULL WHERE id=%s",
                    (import_id,),
                )
                return self._release(release)
            connection.execute(
                "UPDATE geonemo_agents.agent_imports SET "
                "status='registration_failed', registration_error=%s WHERE id=%s",
                (bounded, import_id),
            )
            release = connection.execute(
                "UPDATE geonemo_agents.agent_releases SET "
                "platform_registration_status='failed', platform_registration_error=%s "
                f"WHERE id=%s RETURNING {_RELEASE_COLUMNS}",
                (bounded, release_id),
            ).fetchone()
        return self._release(release)

    def _agent_from_row(self, connection, row: dict[str, Any]) -> Agent:
        channels = connection.execute(
            "SELECT channel, release_id::text FROM geonemo_agents.agent_channels "
            "WHERE agent_id=%s ORDER BY channel",
            (row["id"],),
        ).fetchall()
        return Agent(
            id=str(row["id"]),
            name=row["name"],
            description=row["description"],
            skill_paths=row["skill_paths"],
            allowed_tools=row["allowed_tools"],
            lifecycle=row["lifecycle"],
            interaction_modes=row["interaction_modes"],
            source_revision=row["source_revision"],
            source_synchronized_at=row["source_synchronized_at"],
            latest_release_id=(str(row["latest_release_id"]) if row["latest_release_id"] else None),
            channels={channel["channel"]: channel["release_id"] for channel in channels},
            created_at=row["created_at"],
        )

    def list_agents(self) -> list[Agent]:
        self.verify_schema()
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM geonemo_agents.agents ORDER BY name"
            ).fetchall()
            return [self._agent_from_row(connection, row) for row in rows]

    def get_agent(self, agent_id: str) -> Agent:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM geonemo_agents.agents WHERE id=%s", (agent_id,)
            ).fetchone()
            if row is None:
                raise AgentNotFoundError("agent was not found")
            return self._agent_from_row(connection, row)

    def sync_agent_profiles(
        self,
        profiles: list[dict[str, Any]],
        *,
        source_revision: str,
        synchronized_at: datetime,
    ) -> list[Agent]:
        self.verify_schema()
        names = [str(item["name"]) for item in profiles]
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT name FROM geonemo_agents.agents WHERE name=ANY(%s)",
                (names,),
            ).fetchall()
            existing = {row["name"] for row in rows}
            missing = sorted(set(names) - existing)
            if missing:
                raise AgentNotFoundError(
                    f"catalog contains unpublished agents: {', '.join(missing)}"
                )
            for profile in profiles:
                lifecycle = AgentLifecycle(str(profile["lifecycle"]))
                agent = connection.execute(
                    "UPDATE geonemo_agents.agents SET lifecycle=%s, interaction_modes=%s, "
                    "source_revision=%s, source_synchronized_at=%s, updated_at=now() "
                    "WHERE name=%s RETURNING id::text",
                    (
                        lifecycle.value,
                        Jsonb(list(profile.get("interaction_modes", []))),
                        source_revision,
                        synchronized_at,
                        profile["name"],
                    ),
                ).fetchone()
                if lifecycle == AgentLifecycle.ARCHIVED:
                    deployment_rows = connection.execute(
                        "UPDATE geonemo_agents.deployments SET status='stopping', updated_at=%s "
                        "WHERE agent_id=%s AND status IN ('pending', 'deploying', 'healthy') "
                        "AND NOT EXISTS (SELECT 1 FROM geonemo_agents.instances i "
                        "WHERE i.deployment_id=geonemo_agents.deployments.id) "
                        "RETURNING id::text",
                        (synchronized_at, agent["id"]),
                    ).fetchall()
                    for deployment in deployment_rows:
                        connection.execute(
                            "INSERT INTO geonemo_agents.deployment_logs "
                            "(deployment_id, sequence, level, message) "
                            "SELECT %s, COALESCE(max(sequence), 0) + 1, 'info', %s "
                            "FROM geonemo_agents.deployment_logs WHERE deployment_id=%s",
                            (
                                deployment["id"],
                                "Deployment stopping: agent archived",
                                deployment["id"],
                            ),
                        )
        return [self.get_agent_by_name(name) for name in sorted(names)]

    def update_agent_profile(
        self,
        agent_id: str,
        *,
        lifecycle: AgentLifecycle,
        interaction_modes: list[str],
        source_revision: str,
        synchronized_at: datetime,
    ) -> Agent:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "UPDATE geonemo_agents.agents SET lifecycle=%s, interaction_modes=%s, "
                "source_revision=%s, source_synchronized_at=%s, updated_at=now() "
                "WHERE id=%s RETURNING id::text",
                (
                    lifecycle.value,
                    Jsonb(interaction_modes),
                    source_revision,
                    synchronized_at,
                    agent_id,
                ),
            ).fetchone()
            if row is None:
                raise AgentNotFoundError("agent was not found")
            if lifecycle == AgentLifecycle.ARCHIVED:
                deployment_rows = connection.execute(
                    "UPDATE geonemo_agents.deployments SET status='stopping', updated_at=%s "
                    "WHERE agent_id=%s AND status IN ('pending', 'deploying', 'healthy') "
                    "AND NOT EXISTS (SELECT 1 FROM geonemo_agents.instances i "
                    "WHERE i.deployment_id=geonemo_agents.deployments.id) "
                    "RETURNING id::text",
                    (synchronized_at, agent_id),
                ).fetchall()
                for deployment in deployment_rows:
                    connection.execute(
                        "INSERT INTO geonemo_agents.deployment_logs "
                        "(deployment_id, sequence, level, message) "
                        "SELECT %s, COALESCE(max(sequence), 0) + 1, 'info', %s "
                        "FROM geonemo_agents.deployment_logs WHERE deployment_id=%s",
                        (
                            deployment["id"],
                            "Deployment stopping: agent archived",
                            deployment["id"],
                        ),
                    )
        return self.get_agent(agent_id)

    def get_agent_by_name(self, name: str) -> Agent:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM geonemo_agents.agents WHERE name=%s", (name,)
            ).fetchone()
            if row is None:
                raise AgentNotFoundError("agent was not found")
            return self._agent_from_row(connection, row)

    def list_releases(self, agent_id: str) -> list[AgentRelease]:
        self.get_agent(agent_id)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {_RELEASE_COLUMNS} FROM geonemo_agents.agent_releases "
                "WHERE agent_id=%s ORDER BY sequence DESC",
                (agent_id,),
            ).fetchall()
        return [self._release(row) for row in rows]

    def get_release(self, agent_id: str, release_id: str) -> AgentRelease:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {_RELEASE_COLUMNS} FROM geonemo_agents.agent_releases "
                "WHERE id=%s AND agent_id=%s",
                (release_id, agent_id),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("agent release was not found")
        return self._release(row)

    def get_release_by_id(self, release_id: str) -> AgentRelease:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {_RELEASE_COLUMNS} FROM geonemo_agents.agent_releases WHERE id=%s",
                (release_id,),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("agent release was not found")
        return self._release(row)

    def release_archive(self, release_id: str) -> bytes:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT agent_root FROM geonemo_agents.agent_releases WHERE id=%s",
                (release_id,),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("agent release was not found")
        return bytes(row["agent_root"])

    def promote_release(self, agent_id: str, release_id: str, channel: str) -> Agent:
        self.get_release(agent_id, release_id)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO geonemo_agents.agent_channels(agent_id, channel, release_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (agent_id, channel) DO UPDATE SET
                    release_id=EXCLUDED.release_id, updated_at=now()
                """,
                (agent_id, channel, release_id),
            )
        return self.get_agent(agent_id)

    def release_has_successful_canary(self, agent_id: str, release_id: str) -> bool:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT EXISTS (SELECT 1 FROM geonemo_agents.deployments "
                "WHERE agent_id=%s AND release_id=%s "
                "AND canary_succeeded_at IS NOT NULL) AS healthy",
                (agent_id, release_id),
            ).fetchone()
        return bool(row and row["healthy"])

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
        self.get_release(agent_id, release_id)
        now = _now()
        with self._connect() as connection:
            row = connection.execute(
                f"""
                INSERT INTO geonemo_agents.deployments (
                    id, agent_id, release_id, channel, project_id,
                    collections, datasets, status, expires_at, created_at, updated_at,
                    owner_id, inference_binding, trace_environment, trace_phoenix_project
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending', %s, %s, %s, %s, %s, %s, %s)
                RETURNING {_DEPLOYMENT_COLUMNS}
                """,
                (
                    _id(),
                    agent_id,
                    release_id,
                    channel,
                    project_id,
                    Jsonb(collections),
                    Jsonb(datasets or []),
                    now + timedelta(seconds=ttl_seconds) if ttl_seconds else None,
                    now,
                    now,
                    owner_id,
                    Jsonb(inference_binding or {}),
                    self.trace_environment,
                    self.trace_project,
                ),
            ).fetchone()
        self.append_deployment_log(row["id"], "info", "Deployment queued")
        return self._deployment(row)

    def list_deployments(self, agent_id: str) -> list[AgentDeployment]:
        self.get_agent(agent_id)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {_DEPLOYMENT_COLUMNS} FROM geonemo_agents.deployments "
                "WHERE agent_id=%s ORDER BY created_at DESC",
                (agent_id,),
            ).fetchall()
        return [self._deployment(row) for row in rows]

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
        self.verify_schema()
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("agent_id", agent_id),
            ("project_id", project_id),
            ("status", status.value if status else None),
        ):
            if value is not None:
                clauses.append(f"{column}=%s")
                params.append(value)
        if from_time is not None:
            clauses.append("created_at >= %s")
            params.append(from_time)
        if to_time is not None:
            clauses.append("created_at <= %s")
            params.append(to_time)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        with self._connect() as connection:
            total = connection.execute(
                f"SELECT count(*) AS total FROM geonemo_agents.deployments {where}",
                tuple(params),
            ).fetchone()["total"]
            rows = connection.execute(
                f"SELECT {_DEPLOYMENT_COLUMNS} FROM geonemo_agents.deployments {where} "
                "ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
                (*params, limit, offset),
            ).fetchall()
        return [self._deployment(row) for row in rows], int(total)

    def get_deployment(self, deployment_id: str) -> AgentDeployment:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {_DEPLOYMENT_COLUMNS} FROM geonemo_agents.deployments WHERE id=%s",
                (deployment_id,),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("deployment was not found")
        return self._deployment(row)

    def update_deployment(
        self,
        deployment_id: str,
        *,
        status: DeploymentStatus,
        platform_deployment_id: str | None = None,
        platform_deployment_name: str | None = None,
        error: str | None = None,
    ) -> AgentDeployment:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"""
                UPDATE geonemo_agents.deployments SET
                    status=CASE WHEN status='stopping' AND %s='healthy'
                        THEN status ELSE %s END,
                    platform_deployment_id=COALESCE(%s, platform_deployment_id),
                    platform_deployment_name=COALESCE(%s, platform_deployment_name),
                    error=%s,
                    updated_at=now()
                WHERE id=%s RETURNING {_DEPLOYMENT_COLUMNS}
                """,
                (
                    status.value,
                    status.value,
                    platform_deployment_id,
                    platform_deployment_name,
                    error,
                    deployment_id,
                ),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("deployment was not found")
        return self._deployment(row)

    def retry_deployment(self, deployment_id: str) -> AgentDeployment:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"""
                UPDATE geonemo_agents.deployments SET
                    status='pending', platform_deployment_id=NULL, error=NULL, updated_at=now()
                WHERE id=%s AND status IN ('failed', 'stopped')
                RETURNING {_DEPLOYMENT_COLUMNS}
                """,
                (deployment_id,),
            ).fetchone()
            if row is None:
                exists = connection.execute(
                    "SELECT 1 FROM geonemo_agents.deployments WHERE id=%s", (deployment_id,)
                ).fetchone()
                if exists is None:
                    raise AgentNotFoundError("deployment was not found")
                raise AgentConflictError("only failed or stopped deployments can be retried")
        self.append_deployment_log(deployment_id, "info", "Deployment retry queued")
        return self._deployment(row)

    def append_deployment_log(self, deployment_id: str, level: str, message: str) -> DeploymentLog:
        self.verify_schema()
        with self._connect() as connection:
            locked = connection.execute(
                "SELECT id FROM geonemo_agents.deployments WHERE id=%s FOR UPDATE",
                (deployment_id,),
            ).fetchone()
            if locked is None:
                raise AgentNotFoundError("deployment was not found")
            row = connection.execute(
                """
                INSERT INTO geonemo_agents.deployment_logs (
                    deployment_id, sequence, level, message
                ) SELECT %s, COALESCE(max(sequence), 0) + 1, %s, %s
                  FROM geonemo_agents.deployment_logs WHERE deployment_id=%s
                RETURNING sequence, timestamp, level, message
                """,
                (deployment_id, level, message[:16_384], deployment_id),
            ).fetchone()
        return DeploymentLog.model_validate(row)

    def deployment_logs(
        self, deployment_id: str, *, after_sequence: int = 0
    ) -> list[DeploymentLog]:
        self.get_deployment(deployment_id)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT sequence, timestamp, level, message "
                "FROM geonemo_agents.deployment_logs "
                "WHERE deployment_id=%s AND sequence>%s ORDER BY sequence",
                (deployment_id, after_sequence),
            ).fetchall()
        return [DeploymentLog.model_validate(row) for row in rows]

    def create_conversation(
        self,
        *,
        agent_id: str,
        deployment_id: str | None,
        project_id: str,
        title: str | None,
        conversation_id: str | None = None,
    ) -> Conversation:
        with self._connect() as connection:
            if conversation_id:
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (conversation_id,)
                )
                existing = connection.execute(
                    f"SELECT {_CONVERSATION_COLUMNS} FROM geonemo_agents.conversations WHERE id=%s",
                    (conversation_id,),
                ).fetchone()
                if existing:
                    if (
                        str(existing["agent_id"]),
                        str(existing["deployment_id"]),
                        existing["project_id"],
                    ) != (agent_id, deployment_id, project_id):
                        raise AgentConflictError("conversation identity changed")
                    return self._conversation(existing)
            agent = connection.execute(
                "SELECT id FROM geonemo_agents.agents WHERE id=%s", (agent_id,)
            ).fetchone()
            if agent is None:
                raise AgentNotFoundError("agent was not found")
            if deployment_id is None:
                deployment = connection.execute(
                    """
                    SELECT * FROM geonemo_agents.deployments
                    WHERE agent_id=%s AND project_id=%s AND status='healthy'
                    ORDER BY updated_at DESC LIMIT 1
                    """,
                    (agent_id, project_id),
                ).fetchone()
                if deployment is None:
                    raise AgentConflictError("agent has no healthy deployment for this project")
            else:
                deployment = connection.execute(
                    "SELECT * FROM geonemo_agents.deployments WHERE id=%s",
                    (deployment_id,),
                ).fetchone()
                if deployment is None:
                    raise AgentNotFoundError("deployment was not found")
                if str(deployment["agent_id"]) != agent_id:
                    raise AgentConflictError("deployment belongs to another agent")
                if deployment["project_id"] != project_id:
                    raise AgentConflictError("deployment belongs to another project")
                if deployment["status"] != "healthy":
                    raise AgentConflictError("conversation deployment is not healthy")
            row = connection.execute(
                f"""
                INSERT INTO geonemo_agents.conversations (
                    id, agent_id, deployment_id, release_id, project_id, collections, title
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING {_CONVERSATION_COLUMNS}
                """,
                (
                    conversation_id or _id(),
                    agent_id,
                    deployment["id"],
                    deployment["release_id"],
                    project_id,
                    Jsonb(deployment["collections"]),
                    title,
                ),
            ).fetchone()
        return self._conversation(row)

    def list_conversations(self, *, project_id: str | None = None) -> list[Conversation]:
        self.verify_schema()
        where = "WHERE project_id=%s" if project_id else ""
        params = (project_id,) if project_id else ()
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {_CONVERSATION_COLUMNS} FROM geonemo_agents.conversations "
                f"{where} ORDER BY updated_at DESC",
                params,
            ).fetchall()
        return [self._conversation(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> Conversation:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {_CONVERSATION_COLUMNS} FROM geonemo_agents.conversations WHERE id=%s",
                (conversation_id,),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("conversation was not found")
        return self._conversation(row)

    def conversation_messages(
        self, conversation_id: str, *, through_sequence: int | None = None
    ) -> list[ConversationMessage]:
        self.get_conversation(conversation_id)
        sequence_filter = "AND sequence<=%s" if through_sequence is not None else ""
        params = (
            (conversation_id, through_sequence)
            if through_sequence is not None
            else (conversation_id,)
        )
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {_MESSAGE_COLUMNS} FROM geonemo_agents.conversation_messages "
                f"WHERE conversation_id=%s {sequence_filter} ORDER BY sequence",
                params,
            ).fetchall()
        return [self._message(row) for row in rows]

    def set_conversation_platform_session(
        self, conversation_id: str, *, session_id: str, session_name: str
    ) -> Conversation:
        self.verify_schema()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT platform_session_id, session_status, close_requested_at FROM "
                "geonemo_agents.conversations WHERE id=%s FOR UPDATE",
                (conversation_id,),
            ).fetchone()
            if existing is None:
                raise AgentNotFoundError("conversation was not found")
            if (
                existing["session_status"]
                in {
                    ConversationSessionStatus.CLOSING.value,
                    ConversationSessionStatus.CLOSED.value,
                }
                or existing["close_requested_at"] is not None
            ):
                raise AgentConflictError("conversation is closing or closed")
            if existing["platform_session_id"] not in {None, session_id}:
                raise AgentConflictError("conversation session identity changed")
            row = connection.execute(
                f"""
                UPDATE geonemo_agents.conversations SET
                    platform_session_id=%s,
                    platform_session_name=%s,
                    session_status='ready',
                    session_error=NULL,
                    session_created_at=COALESCE(session_created_at, now()),
                    updated_at=now()
                WHERE id=%s RETURNING {_CONVERSATION_COLUMNS}
                """,
                (session_id, session_name, conversation_id),
            ).fetchone()
        return self._conversation(row)

    def fail_conversation_session(self, conversation_id: str, error: str) -> Conversation:
        self.verify_schema()
        with self._connect() as connection:
            existing = connection.execute(
                f"SELECT {_CONVERSATION_COLUMNS} FROM geonemo_agents.conversations "
                "WHERE id=%s FOR UPDATE",
                (conversation_id,),
            ).fetchone()
            if existing is None:
                raise AgentNotFoundError("conversation was not found")
            if existing["session_status"] == ConversationSessionStatus.CLOSED.value:
                return self._conversation(existing)
            row = connection.execute(
                f"UPDATE geonemo_agents.conversations SET session_status='failed', "
                f"session_error=%s, updated_at=now() WHERE id=%s "
                f"RETURNING {_CONVERSATION_COLUMNS}",
                (error[:1_000], conversation_id),
            ).fetchone()
        return self._conversation(row)

    def begin_conversation_close(self, conversation_id: str) -> Conversation:
        self.verify_schema()
        with self._connect() as connection:
            conversation = connection.execute(
                f"SELECT {_CONVERSATION_COLUMNS} FROM geonemo_agents.conversations "
                "WHERE id=%s FOR UPDATE",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                raise AgentNotFoundError("conversation was not found")
            if conversation["session_status"] == ConversationSessionStatus.CLOSED.value:
                return self._conversation(conversation)
            if conversation["session_status"] == ConversationSessionStatus.CLOSING.value:
                raise AgentConflictError("conversation close is already in progress")
            active = connection.execute(
                "SELECT 1 FROM geonemo_agents.runs WHERE conversation_id=%s "
                "AND status IN ('queued', 'running')",
                (conversation_id,),
            ).fetchone()
            if active is not None:
                raise AgentConflictError("conversation has an active run")
            row = connection.execute(
                f"UPDATE geonemo_agents.conversations SET session_status='closing', "
                f"session_error=NULL, close_requested_at=COALESCE(close_requested_at, now()), "
                f"updated_at=now() WHERE id=%s "
                f"RETURNING {_CONVERSATION_COLUMNS}",
                (conversation_id,),
            ).fetchone()
        return self._conversation(row)

    def complete_conversation_close(self, conversation_id: str) -> Conversation:
        self.verify_schema()
        with self._connect() as connection:
            existing = connection.execute(
                f"SELECT {_CONVERSATION_COLUMNS} FROM geonemo_agents.conversations "
                "WHERE id=%s FOR UPDATE",
                (conversation_id,),
            ).fetchone()
            if existing is None:
                raise AgentNotFoundError("conversation was not found")
            if existing["session_status"] == ConversationSessionStatus.CLOSED.value:
                return self._conversation(existing)
            if (
                existing["session_status"] != ConversationSessionStatus.CLOSING.value
                or existing["close_requested_at"] is None
            ):
                raise AgentConflictError("conversation close was not claimed")
            row = connection.execute(
                f"UPDATE geonemo_agents.conversations SET session_status='closed', "
                f"session_error=NULL, closed_at=COALESCE(closed_at, now()), updated_at=now() "
                f"WHERE id=%s RETURNING {_CONVERSATION_COLUMNS}",
                (conversation_id,),
            ).fetchone()
        return self._conversation(row)

    def create_run(
        self,
        conversation_id: str,
        content: str,
        *,
        references: list[MessageReference] | None = None,
        idempotency_key: str | None = None,
        trace_relations: list[AgentTraceRelation] | None = None,
    ) -> Run:
        self.verify_schema()
        references = list(references or [])
        now = _now()
        with self._connect() as connection:
            conversation = connection.execute(
                "SELECT * FROM geonemo_agents.conversations WHERE id=%s FOR UPDATE",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                raise AgentNotFoundError("conversation was not found")
            if (
                conversation["session_status"]
                in {
                    ConversationSessionStatus.CLOSING.value,
                    ConversationSessionStatus.CLOSED.value,
                }
                or conversation["close_requested_at"] is not None
            ):
                raise AgentConflictError("conversation is closing or closed")
            if idempotency_key is not None:
                existing = connection.execute(
                    f"SELECT {_RUN_COLUMNS}, "
                    "(SELECT m.content FROM geonemo_agents.conversation_messages m "
                    "WHERE m.id=input_message_id) AS input_content, "
                    "(SELECT m.reference_data FROM geonemo_agents.conversation_messages m "
                    "WHERE m.id=input_message_id) AS input_references "
                    "FROM geonemo_agents.runs "
                    "WHERE conversation_id=%s AND idempotency_key=%s",
                    (conversation_id, idempotency_key),
                ).fetchone()
                if existing is not None:
                    expected_references = [
                        item.model_dump(mode="json", by_alias=True) for item in references
                    ]
                    if (
                        existing["input_content"] != content
                        or existing["input_references"] != expected_references
                    ):
                        raise AgentConflictError(
                            "idempotency key was already used with another message"
                        )
                    existing.pop("input_content", None)
                    existing.pop("input_references", None)
                    return self._run(existing)
            active = connection.execute(
                "SELECT 1 FROM geonemo_agents.runs "
                "WHERE conversation_id=%s AND status IN ('queued', 'running')",
                (conversation_id,),
            ).fetchone()
            instance = connection.execute(
                "SELECT id FROM geonemo_agents.instances WHERE deployment_id=%s",
                (conversation["deployment_id"],),
            ).fetchone()
            if active is not None and instance is None:
                raise AgentConflictError("conversation already has an active run")
            deployment = connection.execute(
                "SELECT * FROM geonemo_agents.deployments WHERE id=%s FOR UPDATE",
                (conversation["deployment_id"],),
            ).fetchone()
            if (
                deployment is None
                or deployment["status"] != "healthy"
                or (deployment["expires_at"] is not None and deployment["expires_at"] <= now)
            ):
                raise AgentConflictError("conversation deployment is not healthy or has expired")
            if (
                str(deployment["release_id"]) != str(conversation["release_id"])
                or deployment["project_id"] != conversation["project_id"]
                or deployment["collections"] != conversation["collections"]
            ):
                raise AgentConflictError("conversation deployment scope has changed")
            sequence = connection.execute(
                "SELECT COALESCE(max(sequence), 0) + 1 AS sequence "
                "FROM geonemo_agents.conversation_messages WHERE conversation_id=%s",
                (conversation_id,),
            ).fetchone()["sequence"]
            message_id = _id()
            run_id = _id()
            connection.execute(
                """
                INSERT INTO geonemo_agents.conversation_messages (
                    id, conversation_id, run_id, sequence, role, content,
                    reference_data, created_at
                ) VALUES (%s, %s, NULL, %s, 'user', %s, %s, %s)
                """,
                (
                    message_id,
                    conversation_id,
                    sequence,
                    content,
                    Jsonb([item.model_dump(mode="json", by_alias=True) for item in references]),
                    now,
                ),
            )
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
            context = AgentTraceContext(
                workflow_execution_ids=tuple(executions[:128]) or None,
                workflow_execution_count=len(executions) or None,
                environment=deployment["trace_environment"] or self.trace_environment,
                phoenix_project=deployment["trace_phoenix_project"] or self.trace_project,
                project_id=deployment["project_id"],
                agent_id=str(deployment["agent_id"]),
                release_id=str(deployment["release_id"]),
                deployment_id=str(deployment["id"]),
                agent_instance_id=str(instance["id"]) if instance else None,
                run_id=run_id,
                conversation_id=conversation_id,
            )
            row = connection.execute(
                f"""
                INSERT INTO geonemo_agents.runs (
                    id, conversation_id, deployment_id, status,
                    input_message_id, input_sequence, idempotency_key,
                    created_at, instance_id, trace_context
                ) VALUES (%s, %s, %s, 'queued', %s, %s, %s, %s, %s, %s)
                RETURNING {_RUN_COLUMNS}
                """,
                (
                    run_id,
                    conversation_id,
                    deployment["id"],
                    message_id,
                    sequence,
                    idempotency_key,
                    now,
                    instance["id"] if instance else None,
                    Jsonb(context.model_dump(mode="json")),
                ),
            ).fetchone()
            self._insert_trace_relations(connection, run_id, memberships)
            connection.execute(
                "UPDATE geonemo_agents.conversation_messages SET run_id=%s WHERE id=%s",
                (run_id, message_id),
            )
            connection.execute(
                "UPDATE geonemo_agents.conversations SET updated_at=%s WHERE id=%s",
                (now, conversation_id),
            )
            connection.execute(
                "INSERT INTO geonemo_agents.run_events "
                "(run_id, sequence, event, data, created_at) "
                "VALUES (%s, 1, 'run.queued', %s, %s)",
                (run_id, Jsonb({"deployment_id": str(deployment["id"])}), now),
            )
        return self._run(row)

    def get_run(self, run_id: str) -> Run:
        # Run identities are UUIDs; anything else names no run, rather than failing the
        # database's UUID cast with a server error.
        try:
            uuid.UUID(str(run_id))
        except ValueError:
            raise AgentNotFoundError("run was not found") from None
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {_RUN_COLUMNS} FROM geonemo_agents.runs WHERE id=%s",
                (run_id,),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("run was not found")
        return self._run(row)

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
        self.verify_schema()
        for identity in (
            agent_id,
            agent_instance_id,
            release_id,
            conversation_id,
            deployment_id,
            related_to_run_id,
        ):
            if identity is not None:
                try:
                    uuid.UUID(identity)
                except ValueError:
                    return [], 0
        clauses: list[str] = []
        params: list[Any] = []
        if agent_id is not None:
            clauses.append("d.agent_id=%s")
            params.append(agent_id)
        for value, column in (
            (agent_instance_id, "r.instance_id"),
            (release_id, "d.release_id"),
            (conversation_id, "r.conversation_id"),
        ):
            if value is not None:
                clauses.append(f"{column}=%s")
                params.append(value)
        if workflow_execution_id is not None:
            clauses.append(
                "EXISTS (SELECT 1 FROM geonemo_agents.trace_relations t WHERE t.run_id=r.id "
                "AND t.workflow_execution_id=%s)"
            )
            params.append(workflow_execution_id)
        if related_to_run_id is not None:
            clauses.append(
                "r.id <> %s AND (EXISTS (SELECT 1 FROM geonemo_agents.trace_relations t JOIN "
                "geonemo_agents.trace_relations source USING (workflow_execution_id) WHERE "
                "t.run_id=r.id AND source.run_id=%s) OR EXISTS "
                "(SELECT 1 FROM geonemo_agents.trace_relations edge WHERE "
                "(edge.run_id=r.id AND edge.data->>'predecessor_run_id'=%s) OR "
                "(edge.run_id=%s AND edge.data->>'predecessor_run_id'=r.id::text)))"
            )
            params.extend([related_to_run_id] * 4)
        if deployment_id is not None:
            clauses.append("r.deployment_id=%s")
            params.append(deployment_id)
        if project_id is not None:
            clauses.append("d.project_id=%s")
            params.append(project_id)
        if status is not None:
            clauses.append("r.status=%s")
            params.append(status.value)
        if from_time is not None:
            clauses.append("r.created_at >= %s")
            params.append(from_time)
        if to_time is not None:
            clauses.append("r.created_at <= %s")
            params.append(to_time)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        joins = (
            "FROM geonemo_agents.runs r JOIN geonemo_agents.deployments d ON d.id=r.deployment_id"
        )
        with self._connect() as connection:
            total = connection.execute(
                f"SELECT count(*) AS total {joins} {where}", tuple(params)
            ).fetchone()["total"]
            rows = connection.execute(
                f"SELECT {_RUN_COLUMNS} FROM geonemo_agents.runs "
                f"WHERE id IN (SELECT r.id {joins} {where}) "
                "ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
                (*params, limit, offset),
            ).fetchall()
        return [self._run(row) for row in rows], int(total)

    def bind_trace_context(self, run_id: str, context: AgentTraceContext) -> Run:
        run = self.get_run(run_id)
        deployment = self.get_deployment(run.deployment_id)
        instance = self.instance_for_deployment(run.deployment_id)
        if (
            context.run_id,
            context.conversation_id,
            context.deployment_id,
            context.agent_id,
            context.release_id,
            context.project_id,
            context.agent_instance_id,
        ) != (
            run.id,
            run.conversation_id,
            deployment.id,
            deployment.agent_id,
            deployment.release_id,
            deployment.project_id,
            instance.id if instance else None,
        ):
            raise AgentConflictError("run trace identity does not match durable scope")
        if (
            deployment.trace_environment and context.environment != deployment.trace_environment
        ) or (
            deployment.trace_phoenix_project
            and context.phoenix_project != deployment.trace_phoenix_project
        ):
            raise AgentConflictError(
                "run trace identity does not match durable deployment trace scope"
            )
        with self._connect() as connection:
            row = connection.execute(
                f"UPDATE geonemo_agents.runs SET trace_context=%s WHERE id=%s "
                f"AND (trace_context IS NULL OR trace_context=%s) RETURNING {_RUN_COLUMNS}",
                (
                    Jsonb(context.model_dump(mode="json")),
                    run_id,
                    Jsonb(context.model_dump(mode="json")),
                ),
            ).fetchone()
            if row is None:
                raise AgentConflictError("run trace identity is immutable")
            return self._run(row)

    def record_run_trace(
        self, run_id: str, trace_id: str, *, root_span_id: str | None = None
    ) -> None:
        with self._connect() as connection:
            row = connection.execute(
                "UPDATE geonemo_agents.runs SET trace_id=%s, "
                "trace_root_span_id=COALESCE(trace_root_span_id,%s) WHERE id=%s "
                "AND (trace_id IS NULL OR trace_id=%s) "
                "AND (trace_root_span_id IS NULL OR %s::text IS NULL OR trace_root_span_id=%s) "
                "RETURNING id",
                (trace_id, root_span_id, run_id, trace_id, root_span_id, root_span_id),
            ).fetchone()
            if row is None:
                raise AgentConflictError("run trace receipt is immutable")

    @staticmethod
    def _insert_trace_relations(connection, run_id, relations):
        import hashlib
        import json

        for relation in relations:
            data = relation.model_dump(mode="json", exclude_none=True)
            key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            connection.execute(
                "INSERT INTO geonemo_agents.trace_relations "
                "(run_id, relation_key, workflow_execution_id, data) "
                "VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (run_id, key, relation.workflow_execution_id, Jsonb(data)),
            )

    def add_trace_relations(self, run_id: str, relations: list[AgentTraceRelation]) -> None:
        self.get_run(run_id)
        with self._connect() as connection:
            self._insert_trace_relations(connection, run_id, relations)

    def run_trace_relations(self, run_id: str) -> list[AgentTraceRelation]:
        self.get_run(run_id)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT data FROM geonemo_agents.trace_relations "
                "WHERE run_id=%s ORDER BY relation_key",
                (run_id,),
            ).fetchall()
        return [AgentTraceRelation.model_validate(row["data"]) for row in rows]

    def runs_trace_relations(self, run_ids: list[str]) -> dict[str, list[AgentTraceRelation]]:
        relations: dict[str, list[AgentTraceRelation]] = {run_id: [] for run_id in run_ids}
        identities = []
        for run_id in run_ids:
            try:
                identities.append(str(uuid.UUID(run_id)))
            except ValueError:
                continue
        if not identities:
            return relations
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT run_id::text AS run_id, data FROM geonemo_agents.trace_relations "
                "WHERE run_id = ANY(%s::uuid[]) ORDER BY run_id, relation_key",
                (identities,),
            ).fetchall()
        for row in rows:
            relations.setdefault(row["run_id"], []).append(
                AgentTraceRelation.model_validate(row["data"])
            )
        return relations

    def run_events(self, run_id: str, *, after_sequence: int = 0) -> list[RunEvent]:
        self.get_run(run_id)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT run_id::text, sequence, event, data, created_at "
                "FROM geonemo_agents.run_events "
                "WHERE run_id=%s AND sequence>%s ORDER BY sequence",
                (run_id, after_sequence),
            ).fetchall()
        return [RunEvent.model_validate(row) for row in rows]

    def append_run_event(self, run_id: str, event: str, data: dict[str, Any]) -> RunEvent:
        self.verify_schema()
        with self._connect() as connection:
            locked = connection.execute(
                "SELECT id FROM geonemo_agents.runs WHERE id=%s FOR UPDATE", (run_id,)
            ).fetchone()
            if locked is None:
                raise AgentNotFoundError("run was not found")
            row = connection.execute(
                """
                INSERT INTO geonemo_agents.run_events (run_id, sequence, event, data)
                SELECT %s, COALESCE(max(sequence), 0) + 1, %s, %s
                  FROM geonemo_agents.run_events WHERE run_id=%s
                RETURNING run_id::text, sequence, event, data, created_at
                """,
                (run_id, event, Jsonb(data), run_id),
            ).fetchone()
        return RunEvent.model_validate(row)

    def request_run_cancel(self, run_id: str) -> Run:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"""
                UPDATE geonemo_agents.runs SET
                    cancel_requested=true,
                    status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END,
                    completed_at=CASE WHEN status='queued' THEN now() ELSE completed_at END
                WHERE id=%s RETURNING {_RUN_COLUMNS}
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("run was not found")
        result = self._run(row)
        event = (
            "run.cancelled"
            if result.status == RunStatus.CANCELLED
            else "run.cancellation_requested"
        )
        if result.status == RunStatus.CANCELLED:
            if not any(event.event == "run.cancelled" for event in self.run_events(run_id)):
                self.append_run_event(run_id, event, {})
        elif result.status not in {RunStatus.SUCCEEDED, RunStatus.FAILED}:
            self.append_run_event(run_id, event, {})
        return result

    def set_run_platform_session(self, run_id: str, session_id: str) -> Run:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"UPDATE geonemo_agents.runs SET platform_session_id=%s "
                f"WHERE id=%s AND status='running' RETURNING {_RUN_COLUMNS}",
                (session_id, run_id),
            ).fetchone()
        if row is None:
            raise AgentNotFoundError("running run was not found")
        return self._run(row)

    def recover_interrupted_work(self, *, recover_deployments=True) -> dict[str, int]:
        """Terminalize ambiguous work before a replacement controller claims work."""

        self.verify_schema()
        now = _now()
        with self._connect() as connection:
            interrupted_runs = connection.execute(
                """
                UPDATE geonemo_agents.runs
                SET status='failed', error='worker_interrupted', completed_at=%s
                WHERE status='running'
                  AND pg_try_advisory_xact_lock(
                    hashtextextended('geonemo:agent-run:' || id::text, 0))
                RETURNING id::text
                """,
                (now,),
            ).fetchall()
            interrupted_deployments = (
                connection.execute(
                    """
                UPDATE geonemo_agents.deployments
                SET status='failed', error='worker_interrupted', updated_at=%s
                WHERE status='deploying'
                RETURNING id::text
                """,
                    (now,),
                ).fetchall()
                if recover_deployments
                else []
            )
        for row in interrupted_runs:
            self.append_run_event(row["id"], "run.failed", {"error": "worker_interrupted"})
        for row in interrupted_deployments:
            self.append_deployment_log(row["id"], "error", "worker_interrupted")
        return {
            "runs": len(interrupted_runs),
            "deployments": len(interrupted_deployments),
        }

    def claim_deployment(self) -> AgentDeployment | None:
        """Claim one desired deployment transition for a single controller."""

        self.verify_schema()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE geonemo_agents.deployments SET status='stopping', updated_at=now()
                WHERE expires_at<=now() AND status IN ('pending', 'deploying', 'healthy')
                """
            )
            row = connection.execute(
                """
                SELECT id, status FROM geonemo_agents.deployments
                WHERE status IN ('pending', 'stopping')
                ORDER BY updated_at FOR UPDATE SKIP LOCKED LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            if row["status"] == "pending":
                status = "deploying"
                row = connection.execute(
                    f"UPDATE geonemo_agents.deployments SET status=%s, updated_at=now() "
                    f"WHERE id=%s RETURNING {_DEPLOYMENT_COLUMNS}",
                    (status, row["id"]),
                ).fetchone()
            else:
                row = connection.execute(
                    f"SELECT {_DEPLOYMENT_COLUMNS} FROM geonemo_agents.deployments WHERE id=%s",
                    (row["id"],),
                ).fetchone()
        return self._deployment(row)

    def _claim_run(self, connection) -> Run | None:
        selected = connection.execute(
            """
            SELECT r.id FROM geonemo_agents.runs r
            JOIN geonemo_agents.deployments d ON d.id=r.deployment_id
            WHERE r.status='queued' AND r.cancel_requested=false AND d.status='healthy'
            AND (d.expires_at IS NULL OR d.expires_at>now())
            AND NOT EXISTS (SELECT 1 FROM geonemo_agents.runs busy
                WHERE busy.deployment_id=r.deployment_id AND busy.status='running')
            AND NOT EXISTS (SELECT 1 FROM geonemo_agents.runs earlier
                WHERE earlier.deployment_id=r.deployment_id AND earlier.status='queued'
                AND (earlier.created_at,earlier.id)<(r.created_at,r.id))
            ORDER BY r.created_at,r.id FOR UPDATE OF r,d SKIP LOCKED LIMIT 1
            """
        ).fetchone()
        if selected is None:
            return None
        row = connection.execute(
            f"UPDATE geonemo_agents.runs SET status='running', started_at=now() "
            f"WHERE id=%s RETURNING {_RUN_COLUMNS}",
            (selected["id"],),
        ).fetchone()
        return self._run(row)

    def claim_run(self) -> Run | None:
        self.verify_schema()
        with self._connect() as connection:
            run = self._claim_run(connection)
        if run is not None:
            self.append_run_event(run.id, "run.started", {})
        return run

    @contextmanager
    def owned_run(self):
        """Acquire execution ownership before making the running state visible."""
        self.verify_schema()
        with self._connect() as connection:
            run = self._claim_run(connection)
            if run is not None:
                key = "geonemo:agent-run:" + run.id
                connection.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (key,))
            connection.commit()
            connection.autocommit = True
            try:
                if run is not None:
                    self.append_run_event(run.id, "run.started", {})
                yield run
            finally:
                if run is not None:
                    connection.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))

    def complete_run(
        self,
        run_id: str,
        *,
        content: str,
        platform_session_id: str,
        trace_id: str | None,
        trace_url: str | None,
    ) -> Run:
        self.verify_schema()
        with self._connect() as connection:
            run = connection.execute(
                "SELECT * FROM geonemo_agents.runs WHERE id=%s FOR UPDATE", (run_id,)
            ).fetchone()
            if run is None:
                raise AgentNotFoundError("run was not found")
            if run["status"] != "running":
                raise AgentConflictError("run execution ownership is no longer active")
            # Queued follow-ups can append user messages while this task finishes.
            # Share the admission lock before allocating the assistant sequence.
            connection.execute(
                "SELECT id FROM geonemo_agents.conversations WHERE id=%s FOR UPDATE",
                (run["conversation_id"],),
            )
            sequence = connection.execute(
                "SELECT COALESCE(max(sequence), 0) + 1 AS sequence "
                "FROM geonemo_agents.conversation_messages WHERE conversation_id=%s",
                (run["conversation_id"],),
            ).fetchone()["sequence"]
            output_id = _id()
            connection.execute(
                """
                INSERT INTO geonemo_agents.conversation_messages (
                    id, conversation_id, run_id, sequence, role, content
                ) VALUES (%s, %s, %s, %s, 'assistant', %s)
                """,
                (output_id, run["conversation_id"], run_id, sequence, content),
            )
            row = connection.execute(
                f"""
                UPDATE geonemo_agents.runs SET
                    status='succeeded', output_message_id=%s, platform_session_id=%s,
                    trace_id=COALESCE(trace_id,%s), trace_url=COALESCE(trace_url,%s),
                    completed_at=now()
                WHERE id=%s RETURNING {_RUN_COLUMNS}
                """,
                (output_id, platform_session_id, trace_id, trace_url, run_id),
            ).fetchone()
            connection.execute(
                "UPDATE geonemo_agents.conversations SET updated_at=now() WHERE id=%s",
                (run["conversation_id"],),
            )
            connection.execute(
                "UPDATE geonemo_agents.deployments SET canary_succeeded_at=now(), "
                "updated_at=now() WHERE id=%s AND canary_succeeded_at IS NULL",
                (run["deployment_id"],),
            )
        self.append_run_event(
            run_id,
            "run.succeeded",
            {"message_id": output_id, "trace_id": trace_id, "trace_url": trace_url},
        )
        return self._run(row)

    def fail_run(
        self,
        run_id: str,
        error: str,
        *,
        trace_id: str | None = None,
        trace_url: str | None = None,
    ) -> Run:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"UPDATE geonemo_agents.runs SET status='failed', error=%s, "
                f"trace_id=COALESCE(trace_id,%s), "
                f"trace_url=COALESCE(trace_url,%s), completed_at=now() "
                f"WHERE id=%s AND status IN ('queued','running') RETURNING {_RUN_COLUMNS}",
                (error[:16_384], trace_id, trace_url, run_id),
            ).fetchone()
        if row is None:
            return self.get_run(run_id)
        self.append_run_event(
            run_id,
            "run.failed",
            {"error": error[:2_048], "trace_id": trace_id, "trace_url": trace_url},
        )
        return self._run(row)

    def cancel_running_run(self, run_id: str) -> Run:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                f"UPDATE geonemo_agents.runs SET status='cancelled', "
                f"cancel_requested=true, completed_at=now() WHERE id=%s "
                f"AND status='running' "
                f"RETURNING {_RUN_COLUMNS}",
                (run_id,),
            ).fetchone()
        if row is None:
            return self.get_run(run_id)
        self.append_run_event(run_id, "run.cancelled", {})
        return self._run(row)
