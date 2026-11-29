# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic persistence of independently specialized agent instances."""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from psycopg.types.json import Jsonb

from .models import AgentInstance, DeploymentStatus

COORDINATOR_LOCK = 734_063_074
TERMINAL = {DeploymentStatus.FAILED, DeploymentStatus.STOPPED, DeploymentStatus.EXPIRED}


def _record(
    base,
    admitted,
    deployment,
    *,
    name,
    specialization,
    initial_prompt,
    swarm_name,
    ttl_seconds,
    request_digest,
    idempotency_key,
    execution_contract=None,
    run_immediately=True,
    work_mode="interactive",
    publication_requested=False,
    regional_criteria=None,
):
    now = datetime.now(UTC)
    effective = base.model_copy(
        deep=True,
        update={
            "config": admitted.config,
            "definition_digest": admitted.definition_digest,
            "skill_paths": list(admitted.skill_paths),
            "allowed_tools": list(admitted.allowed_tools),
            "files": list(admitted.files),
            "skills_revision": admitted.skills_revision,
        },
    )
    return AgentInstance(
        id=str(uuid.uuid4()),
        name=name,
        agent_id=base.agent_id,
        release_id=base.id,
        deployment_id=deployment.id,
        initial_prompt=initial_prompt,
        execution_contract=execution_contract,
        run_immediately=run_immediately,
        work_mode=work_mode,
        publication_requested=publication_requested,
        regional_criteria=regional_criteria,
        project_id=deployment.project_id,
        collections=list(deployment.collections),
        datasets=list(deployment.datasets),
        swarm_name=swarm_name,
        ttl_seconds=ttl_seconds,
        definition_digest=admitted.definition_digest,
        specialization=specialization,
        effective_release=effective,
        request_digest=request_digest,
        idempotency_key=idempotency_key,
        created_at=now,
        updated_at=now,
    )


def _check_retry(row, digest):
    from .store import AgentConflictError

    if row.request_digest != digest:
        raise AgentConflictError("launch idempotency key was used with a different request")
    return row


class MemoryInstanceStore:
    @contextmanager
    def coordinator(self):
        from .store import AgentConflictError

        with self._lock:
            if getattr(self, "_coordinator_owned", False):
                raise AgentConflictError("an agent controller already owns this store")
            self._coordinator_owned = True
        try:
            yield
        finally:
            self._coordinator_owned = False

    def find_instance_launch(self, key):
        with self._lock:
            return next(
                (
                    self._copy(i)
                    for i in getattr(self, "instances", {}).values()
                    if i.idempotency_key == key
                ),
                None,
            )

    def create_instance(
        self,
        *,
        base,
        admitted,
        name,
        specialization,
        initial_prompt,
        project_id,
        collections,
        swarm_name,
        ttl_seconds,
        request_digest,
        idempotency_key,
        execution_contract=None,
        run_immediately=True,
        work_mode="interactive",
        publication_requested=False,
        owner_id=None,
        inference_binding=None,
        regional_criteria=None,
        datasets=None,
    ):
        with self._lock:
            existing = self.find_instance_launch(idempotency_key)
            if existing:
                return _check_retry(existing, request_digest)
            deployment = self.create_deployment(
                agent_id=base.agent_id,
                release_id=base.id,
                channel="instance",
                owner_id=owner_id,
                inference_binding=inference_binding or {},
                project_id=project_id,
                collections=collections,
                datasets=list(datasets or []),
                ttl_seconds=ttl_seconds,
            )
            row = _record(
                base,
                admitted,
                deployment,
                name=name,
                specialization=specialization,
                initial_prompt=initial_prompt,
                swarm_name=swarm_name,
                ttl_seconds=ttl_seconds,
                request_digest=request_digest,
                idempotency_key=idempotency_key,
                execution_contract=execution_contract,
                run_immediately=run_immediately,
                work_mode=work_mode,
                publication_requested=publication_requested,
                regional_criteria=regional_criteria,
            )
            if not hasattr(self, "instances"):
                self.instances, self.instance_archives = {}, {}
            self.instances[row.id] = row
            self.instance_archives[row.id] = admitted.archive
            return self._copy(row)

    def get_instance(self, instance_id):
        from .store import AgentNotFoundError

        with self._lock:
            row = getattr(self, "instances", {}).get(instance_id)
            if row is None:
                raise AgentNotFoundError("agent instance was not found")
            return self._copy(row)

    def instance_for_deployment(self, deployment_id):
        with self._lock:
            return next(
                (
                    self._copy(i)
                    for i in getattr(self, "instances", {}).values()
                    if i.deployment_id == deployment_id
                ),
                None,
            )

    def list_instances(self, *, agent_id=None, live_only=False, search="", limit=100, offset=0):
        with self._lock:
            rows = [
                i
                for i in getattr(self, "instances", {}).values()
                if (agent_id is None or i.agent_id == agent_id)
                and (not live_only or self.deployments[i.deployment_id].status not in TERMINAL)
            ]
            if search:
                needle = search.casefold()
                rows = [
                    i
                    for i in rows
                    if needle
                    in " ".join(
                        [
                            i.name,
                            self.get_agent(i.agent_id).name,
                            i.swarm_name or "",
                            *i.collections,
                        ]
                    ).casefold()
                ]
            rows.sort(key=lambda i: (i.created_at, i.id), reverse=True)
            return [self._copy(i) for i in rows[offset : offset + limit]], len(rows)

    def instance_archive(self, instance_id):
        self.get_instance(instance_id)
        return self.instance_archives[instance_id]

    def update_instance(self, instance_id, **updates):
        with self._lock:
            row = self.get_instance(instance_id)
            row = row.model_copy(update={**updates, "updated_at": datetime.now(UTC)}, deep=True)
            self.instances[row.id] = row
            return self._copy(row)

    def prepare_instance_conversation(self, instance_id):
        with self._lock:
            row = self.get_instance(instance_id)
            if row.conversation_id:
                return self.get_conversation(row.conversation_id)
            conversation = self.create_conversation(
                agent_id=row.agent_id,
                deployment_id=row.deployment_id,
                project_id=row.project_id,
                title=row.name,
            )
            self.update_instance(row.id, conversation_id=conversation.id)
            return conversation

    def instance_runs(self, instance_id, *, limit=100, offset=0):
        row = self.get_instance(instance_id)
        with self._lock:
            rows = [r for r in self.runs.values() if r.deployment_id == row.deployment_id]
            rows.sort(key=lambda r: (r.created_at, r.id), reverse=True)
            return [self._copy(r) for r in rows[offset : offset + limit]], len(rows)

    def pending_instance_launches(self):
        with self._lock:
            return [
                self._copy(i)
                for i in getattr(self, "instances", {}).values()
                if i.initial_prompt
                and i.work_mode == "interactive"
                and not i.initial_run_id
                and not i.error
                and self.deployments[i.deployment_id].status == DeploymentStatus.HEALTHY
            ][:100]

    def instance_active_run(self, instance_id, *, status):
        instance = self.get_instance(instance_id)
        with self._lock:
            rows = [
                r
                for r in self.runs.values()
                if r.deployment_id == instance.deployment_id and r.status == status
            ]
            return self._copy(min(rows, key=lambda r: (r.created_at, r.id))) if rows else None

    def cancel_deployment_runs(self, deployment_id):
        with self._lock:
            for run in list(self.runs.values()):
                if run.deployment_id == deployment_id:
                    self.request_run_cancel(run.id)

    def deployment_running(self, deployment_id):
        with self._lock:
            return any(
                r.deployment_id == deployment_id and r.status.value == "running"
                for r in self.runs.values()
            )

    def deployment_conversations(self, deployment_id):
        with self._lock:
            return [
                self._copy(c)
                for c in self.conversations.values()
                if c.deployment_id == deployment_id
            ]


class PostgresInstanceStore:
    @contextmanager
    def coordinator(self):
        from .store import AgentConflictError

        with self._connect() as connection:
            # This session-scoped lock must not keep a transaction open for the
            # controller lifetime or be released by an idle-transaction timeout.
            connection.autocommit = True
            owned = connection.execute(
                "SELECT pg_try_advisory_lock(%s) AS owned", (COORDINATOR_LOCK,)
            ).fetchone()["owned"]
            if not owned:
                raise AgentConflictError("an agent controller already owns this database")
            try:
                yield
            finally:
                connection.execute("SELECT pg_advisory_unlock(%s)", (COORDINATOR_LOCK,))

    @staticmethod
    def _instance(row):
        from .store import AgentNotFoundError

        if row is None:
            raise AgentNotFoundError("agent instance was not found")
        return AgentInstance.model_validate(row["record"])

    def find_instance_launch(self, key):
        self.verify_schema()
        with self._connect() as c:
            row = c.execute(
                "SELECT record FROM geonemo_agents.instances WHERE idempotency_key=%s", (key,)
            ).fetchone()
        return self._instance(row) if row else None

    def create_instance(
        self,
        *,
        base,
        admitted,
        name,
        specialization,
        initial_prompt,
        project_id,
        collections,
        swarm_name,
        ttl_seconds,
        request_digest,
        idempotency_key,
        execution_contract=None,
        run_immediately=True,
        work_mode="interactive",
        publication_requested=False,
        owner_id=None,
        inference_binding=None,
        regional_criteria=None,
        datasets=None,
    ):
        from .models import AgentDeployment

        self.verify_schema()
        with self._connect() as c:
            # Serialize only equal launch keys, including concurrent HTTP retries.
            c.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (idempotency_key,))
            existing = c.execute(
                "SELECT record FROM geonemo_agents.instances WHERE idempotency_key=%s",
                (idempotency_key,),
            ).fetchone()
            if existing:
                return _check_retry(self._instance(existing), request_digest)
            now = datetime.now(UTC)
            deployment = AgentDeployment(
                trace_environment=self.trace_environment,
                trace_phoenix_project=self.trace_project,
                id=str(uuid.uuid4()),
                agent_id=base.agent_id,
                release_id=base.id,
                channel="instance",
                owner_id=owner_id,
                inference_binding=inference_binding or {},
                project_id=project_id,
                collections=collections,
                datasets=list(datasets or []),
                status=DeploymentStatus.PENDING,
                expires_at=now + timedelta(seconds=ttl_seconds) if ttl_seconds else None,
                created_at=now,
                updated_at=now,
            )
            row = _record(
                base,
                admitted,
                deployment,
                name=name,
                specialization=specialization,
                initial_prompt=initial_prompt,
                swarm_name=swarm_name,
                ttl_seconds=ttl_seconds,
                request_digest=request_digest,
                idempotency_key=idempotency_key,
                execution_contract=execution_contract,
                run_immediately=run_immediately,
                work_mode=work_mode,
                publication_requested=publication_requested,
                regional_criteria=regional_criteria,
            )
            c.execute(
                """INSERT INTO geonemo_agents.deployments
                (id, agent_id, release_id, channel, project_id, collections, datasets, status,
                 expires_at, owner_id, inference_binding, trace_environment, trace_phoenix_project)
                VALUES (%s,%s,%s,'instance',%s,%s,%s,'pending',%s,%s,%s,%s,%s)""",
                (
                    deployment.id,
                    base.agent_id,
                    base.id,
                    project_id,
                    Jsonb(collections),
                    Jsonb(datasets or []),
                    deployment.expires_at,
                    owner_id,
                    Jsonb(inference_binding or {}),
                    self.trace_environment,
                    self.trace_project,
                ),
            )
            c.execute(
                """INSERT INTO geonemo_agents.instances
                (id, agent_id, deployment_id, idempotency_key, record, agent_root)
                VALUES (%s,%s,%s,%s,%s,%s)""",
                (
                    row.id,
                    row.agent_id,
                    row.deployment_id,
                    idempotency_key,
                    Jsonb(row.model_dump(mode="json")),
                    admitted.archive,
                ),
            )
        return row

    def get_instance(self, instance_id):
        self.verify_schema()
        with self._connect() as c:
            return self._instance(
                c.execute(
                    "SELECT record FROM geonemo_agents.instances WHERE id=%s", (instance_id,)
                ).fetchone()
            )

    def instance_for_deployment(self, deployment_id):
        self.verify_schema()
        with self._connect() as c:
            row = c.execute(
                "SELECT record FROM geonemo_agents.instances WHERE deployment_id=%s",
                (deployment_id,),
            ).fetchone()
        return self._instance(row) if row else None

    def list_instances(self, *, agent_id=None, live_only=False, search="", limit=100, offset=0):
        self.verify_schema()
        where, params = [], []
        if agent_id is not None:
            where.append("i.agent_id=%s")
            params.append(agent_id)
        if live_only:
            where.append("d.status NOT IN ('failed','stopped','expired')")
        if search:
            where.append(
                "(i.record->>'name' ILIKE %s OR i.record->>'swarm_name' ILIKE %s "
                "OR i.record->>'collections' ILIKE %s OR EXISTS "
                "(SELECT 1 FROM geonemo_agents.agents a WHERE a.id=i.agent_id "
                "AND a.name ILIKE %s))"
            )
            escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            params.extend([f"%{escaped}%"] * 4)
        clause = "WHERE " + " AND ".join(where) if where else ""
        with self._connect() as c:
            total = c.execute(
                f"SELECT count(*) AS total FROM geonemo_agents.instances i "
                f"JOIN geonemo_agents.deployments d ON d.id=i.deployment_id {clause}",
                params,
            ).fetchone()["total"]
            rows = c.execute(
                f"SELECT i.record FROM geonemo_agents.instances i JOIN "
                f"geonemo_agents.deployments d ON d.id=i.deployment_id {clause} "
                "ORDER BY i.created_at DESC,i.id DESC LIMIT %s OFFSET %s",
                (*params, limit, offset),
            ).fetchall()
        return [self._instance(r) for r in rows], total

    def instance_archive(self, instance_id):
        self.get_instance(instance_id)
        with self._connect() as c:
            return bytes(
                c.execute(
                    "SELECT agent_root FROM geonemo_agents.instances WHERE id=%s", (instance_id,)
                ).fetchone()["agent_root"]
            )

    def update_instance(self, instance_id, **updates):
        self.verify_schema()
        with self._connect() as c:
            row = self._instance(
                c.execute(
                    "SELECT record FROM geonemo_agents.instances WHERE id=%s FOR UPDATE",
                    (instance_id,),
                ).fetchone()
            )
            row = row.model_copy(update={**updates, "updated_at": datetime.now(UTC)}, deep=True)
            c.execute(
                "UPDATE geonemo_agents.instances SET record=%s WHERE id=%s",
                (Jsonb(row.model_dump(mode="json")), instance_id),
            )
        return row

    def prepare_instance_conversation(self, instance_id):
        self.verify_schema()
        with self._connect() as c:
            row = self._instance(
                c.execute(
                    "SELECT record FROM geonemo_agents.instances WHERE id=%s FOR UPDATE",
                    (instance_id,),
                ).fetchone()
            )
            if row.conversation_id:
                conversation_id = row.conversation_id
            else:
                conversation_id = str(uuid.uuid4())
                c.execute(
                    """INSERT INTO geonemo_agents.conversations
                    (id, agent_id, deployment_id, release_id, project_id, collections, title)
                    VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                    (
                        conversation_id,
                        row.agent_id,
                        row.deployment_id,
                        row.release_id,
                        row.project_id,
                        Jsonb(row.collections),
                        row.name,
                    ),
                )
                row.conversation_id = conversation_id
                row.updated_at = datetime.now(UTC)
                c.execute(
                    "UPDATE geonemo_agents.instances SET record=%s WHERE id=%s",
                    (Jsonb(row.model_dump(mode="json")), row.id),
                )
        return self.get_conversation(conversation_id)

    def instance_runs(self, instance_id, *, limit=100, offset=0):
        from .postgres_store import _RUN_COLUMNS

        instance = self.get_instance(instance_id)
        with self._connect() as c:
            total = c.execute(
                "SELECT count(*) AS total FROM geonemo_agents.runs WHERE deployment_id=%s",
                (instance.deployment_id,),
            ).fetchone()["total"]
            rows = c.execute(
                f"SELECT {_RUN_COLUMNS} FROM geonemo_agents.runs "
                "WHERE deployment_id=%s ORDER BY created_at DESC,id DESC "
                "LIMIT %s OFFSET %s",
                (instance.deployment_id, limit, offset),
            ).fetchall()
        return [self._run(r) for r in rows], total

    def pending_instance_launches(self):
        self.verify_schema()
        with self._connect() as c:
            rows = c.execute("""SELECT i.record FROM geonemo_agents.instances i JOIN
                geonemo_agents.deployments d ON d.id=i.deployment_id
                WHERE d.status='healthy' AND i.record->>'initial_run_id' IS NULL
                AND i.record->>'error' IS NULL AND i.record->>'initial_prompt' <> ''
                AND COALESCE(i.record->>'work_mode','interactive')='interactive'
                ORDER BY i.created_at LIMIT 100""").fetchall()
        return [self._instance(r) for r in rows]

    def instance_active_run(self, instance_id, *, status):
        from .postgres_store import _RUN_COLUMNS

        instance = self.get_instance(instance_id)
        with self._connect() as c:
            row = c.execute(
                f"SELECT {_RUN_COLUMNS} FROM geonemo_agents.runs "
                "WHERE deployment_id=%s AND status=%s "
                "ORDER BY created_at,id LIMIT 1",
                (instance.deployment_id, status.value),
            ).fetchone()
        return self._run(row) if row else None

    def cancel_deployment_runs(self, deployment_id):
        with self._connect() as c:
            rows = c.execute(
                "SELECT id FROM geonemo_agents.runs WHERE deployment_id=%s "
                "AND status IN ('queued','running')",
                (deployment_id,),
            ).fetchall()
        for row in rows:
            self.request_run_cancel(str(row["id"]))

    def deployment_running(self, deployment_id):
        with self._connect() as c:
            return (
                c.execute(
                    "SELECT 1 FROM geonemo_agents.runs "
                    "WHERE deployment_id=%s AND status='running' LIMIT 1",
                    (deployment_id,),
                ).fetchone()
                is not None
            )

    def deployment_conversations(self, deployment_id):
        from .postgres_store import _CONVERSATION_COLUMNS

        with self._connect() as c:
            rows = c.execute(
                f"SELECT {_CONVERSATION_COLUMNS} FROM geonemo_agents.conversations "
                "WHERE deployment_id=%s ORDER BY created_at",
                (deployment_id,),
            ).fetchall()
        return [self._conversation(r) for r in rows]
