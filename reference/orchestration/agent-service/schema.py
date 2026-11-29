# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Idempotent PostgreSQL schema for product-facing agent state."""

from __future__ import annotations


def _apply_legacy_schema(connection) -> None:
    """Create or advance the independently owned ``geonemo_agents`` schema."""

    connection.execute("CREATE SCHEMA IF NOT EXISTS geonemo_agents")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS geonemo_agents.access_records (
            kind text NOT NULL, key text NOT NULL, record jsonb NOT NULL,
            PRIMARY KEY(kind, key)
        )
    """)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.schema_migrations (
            version integer PRIMARY KEY,
            applied_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.agents (
            id uuid PRIMARY KEY,
            name text NOT NULL UNIQUE,
            description text NOT NULL,
            skill_paths jsonb NOT NULL DEFAULT '[]'::jsonb,
            allowed_tools jsonb NOT NULL DEFAULT '[]'::jsonb,
            lifecycle text NOT NULL DEFAULT 'active' CHECK (
                lifecycle IN ('active', 'deprecated', 'archived')
            ),
            interaction_modes jsonb NOT NULL DEFAULT '["chat"]'::jsonb,
            source_revision text,
            source_synchronized_at timestamptz,
            latest_release_id uuid,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.agent_imports (
            id uuid PRIMARY KEY,
            status text NOT NULL CHECK (
                status IN ('ready', 'registering', 'registration_failed', 'committed')
            ),
            agent_name text NOT NULL,
            description text NOT NULL,
            definition_digest text NOT NULL,
            image_ref text NOT NULL,
            image_digest text NOT NULL,
            source_repository text,
            source_revision text,
            ci_provenance jsonb NOT NULL DEFAULT '{}'::jsonb,
            config jsonb NOT NULL,
            skills_revision text NOT NULL,
            skill_paths jsonb NOT NULL,
            allowed_tools jsonb NOT NULL,
            files jsonb NOT NULL,
            agent_root bytea NOT NULL,
            committed_release_id uuid,
            registration_error text,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (definition_digest, image_digest)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.agent_releases (
            id uuid PRIMARY KEY,
            agent_id uuid NOT NULL REFERENCES geonemo_agents.agents(id),
            sequence integer NOT NULL CHECK (sequence > 0),
            definition_digest text NOT NULL,
            image_ref text NOT NULL,
            image_digest text NOT NULL,
            source_repository text,
            source_revision text,
            ci_provenance jsonb NOT NULL DEFAULT '{}'::jsonb,
            config jsonb NOT NULL,
            skills_revision text NOT NULL,
            skill_paths jsonb NOT NULL,
            allowed_tools jsonb NOT NULL,
            files jsonb NOT NULL,
            agent_root bytea NOT NULL,
            platform_workspace text,
            platform_agent_id text,
            platform_agent_name text,
            platform_fileset_name text,
            platform_config_digest text,
            platform_registration_status text NOT NULL DEFAULT 'registering' CHECK (
                platform_registration_status IN ('registering', 'registered', 'failed')
            ),
            platform_registration_error text,
            platform_registered_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (agent_id, sequence),
            UNIQUE (definition_digest, image_digest)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.agent_channels (
            agent_id uuid NOT NULL REFERENCES geonemo_agents.agents(id),
            channel text NOT NULL,
            release_id uuid NOT NULL REFERENCES geonemo_agents.agent_releases(id),
            updated_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (agent_id, channel)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.deployments (
            id uuid PRIMARY KEY,
            agent_id uuid NOT NULL REFERENCES geonemo_agents.agents(id),
            release_id uuid NOT NULL REFERENCES geonemo_agents.agent_releases(id),
            channel text NOT NULL,
            project_id text NOT NULL,
            owner_id text,
            inference_binding jsonb NOT NULL DEFAULT '{}'::jsonb,
            collections jsonb NOT NULL,
            status text NOT NULL CHECK (
                status IN (
                    'pending', 'deploying', 'healthy', 'failed',
                    'stopping', 'stopped', 'expired'
                )
            ),
            expires_at timestamptz,
            platform_deployment_id text,
            platform_deployment_name text,
            error text,
            canary_succeeded_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.deployment_logs (
            deployment_id uuid NOT NULL REFERENCES geonemo_agents.deployments(id),
            sequence bigint NOT NULL CHECK (sequence > 0),
            timestamp timestamptz NOT NULL DEFAULT now(),
            level text NOT NULL CHECK (level IN ('debug', 'info', 'warning', 'error')),
            message text NOT NULL,
            PRIMARY KEY (deployment_id, sequence)
        )
        """
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.agent_imports ADD COLUMN IF NOT EXISTS registration_error text"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.agent_imports "
        "DROP CONSTRAINT IF EXISTS agent_imports_status_check"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.agent_imports ADD CONSTRAINT agent_imports_status_check "
        "CHECK (status IN ('ready', 'registering', 'registration_failed', 'committed'))"
    )
    for statement in (
        "ADD COLUMN IF NOT EXISTS platform_workspace text",
        "ADD COLUMN IF NOT EXISTS platform_agent_id text",
        "ADD COLUMN IF NOT EXISTS platform_agent_name text",
        "ADD COLUMN IF NOT EXISTS platform_fileset_name text",
        "ADD COLUMN IF NOT EXISTS platform_config_digest text",
        "ADD COLUMN IF NOT EXISTS platform_registration_status text NOT NULL DEFAULT 'registering'",
        "ADD COLUMN IF NOT EXISTS platform_registration_error text",
        "ADD COLUMN IF NOT EXISTS platform_registered_at timestamptz",
    ):
        connection.execute(f"ALTER TABLE geonemo_agents.agent_releases {statement}")
    connection.execute(
        "ALTER TABLE geonemo_agents.agent_releases "
        "DROP CONSTRAINT IF EXISTS agent_releases_platform_registration_status_check"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.agent_releases "
        "ADD CONSTRAINT agent_releases_platform_registration_status_check "
        "CHECK (platform_registration_status IN ('registering', 'registered', 'failed'))"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.deployments "
        "ADD COLUMN IF NOT EXISTS platform_deployment_name text"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.deployments "
        "ADD COLUMN IF NOT EXISTS canary_succeeded_at timestamptz"
    )
    for statement in (
        "ADD COLUMN IF NOT EXISTS lifecycle text NOT NULL DEFAULT 'active'",
        "ADD COLUMN IF NOT EXISTS interaction_modes jsonb NOT NULL DEFAULT '[\"chat\"]'::jsonb",
        "ADD COLUMN IF NOT EXISTS source_revision text",
        "ADD COLUMN IF NOT EXISTS source_synchronized_at timestamptz",
    ):
        connection.execute(f"ALTER TABLE geonemo_agents.agents {statement}")
    connection.execute(
        "ALTER TABLE geonemo_agents.agents DROP CONSTRAINT IF EXISTS agents_lifecycle_check"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.agents ADD CONSTRAINT agents_lifecycle_check "
        "CHECK (lifecycle IN ('active', 'deprecated', 'archived'))"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.conversations (
            id uuid PRIMARY KEY,
            agent_id uuid NOT NULL REFERENCES geonemo_agents.agents(id),
            deployment_id uuid NOT NULL REFERENCES geonemo_agents.deployments(id),
            release_id uuid NOT NULL REFERENCES geonemo_agents.agent_releases(id),
            project_id text NOT NULL,
            collections jsonb NOT NULL DEFAULT '[]'::jsonb,
            title text,
            platform_session_id text,
            platform_session_name text,
            session_status text NOT NULL DEFAULT 'pending' CHECK (
                session_status IN ('pending', 'ready', 'closing', 'closed', 'failed')
            ),
            session_error text,
            session_created_at timestamptz,
            close_requested_at timestamptz,
            closed_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.runs (
            id uuid PRIMARY KEY,
            conversation_id uuid NOT NULL REFERENCES geonemo_agents.conversations(id),
            deployment_id uuid NOT NULL REFERENCES geonemo_agents.deployments(id),
            status text NOT NULL CHECK (
                status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')
            ),
            input_message_id uuid NOT NULL,
            input_sequence bigint NOT NULL CHECK (input_sequence > 0),
            idempotency_key text,
            output_message_id uuid,
            platform_session_id text,
            trace_id text,
            trace_url text,
            error text,
            cancel_requested boolean NOT NULL DEFAULT false,
            created_at timestamptz NOT NULL DEFAULT now(),
            started_at timestamptz,
            completed_at timestamptz
        )
        """
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.conversations ADD COLUMN IF NOT EXISTS release_id uuid"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.conversations "
        "ADD COLUMN IF NOT EXISTS collections jsonb NOT NULL DEFAULT '[]'::jsonb"
    )
    for statement in (
        "ADD COLUMN IF NOT EXISTS platform_session_id text",
        "ADD COLUMN IF NOT EXISTS platform_session_name text",
        "ADD COLUMN IF NOT EXISTS session_status text NOT NULL DEFAULT 'pending'",
        "ADD COLUMN IF NOT EXISTS session_error text",
        "ADD COLUMN IF NOT EXISTS session_created_at timestamptz",
        "ADD COLUMN IF NOT EXISTS close_requested_at timestamptz",
        "ADD COLUMN IF NOT EXISTS closed_at timestamptz",
    ):
        connection.execute(f"ALTER TABLE geonemo_agents.conversations {statement}")
    connection.execute(
        "ALTER TABLE geonemo_agents.conversations "
        "DROP CONSTRAINT IF EXISTS conversations_session_status_check"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.conversations "
        "ADD CONSTRAINT conversations_session_status_check "
        "CHECK (session_status IN ('pending', 'ready', 'closing', 'closed', 'failed'))"
    )
    connection.execute(
        "UPDATE geonemo_agents.conversations c SET release_id=d.release_id, "
        "collections=d.collections FROM geonemo_agents.deployments d "
        "WHERE c.deployment_id=d.id AND c.release_id IS NULL"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.conversations ALTER COLUMN deployment_id SET NOT NULL"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.conversations ALTER COLUMN release_id SET NOT NULL"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.conversation_messages (
            id uuid PRIMARY KEY,
            conversation_id uuid NOT NULL REFERENCES geonemo_agents.conversations(id),
            run_id uuid REFERENCES geonemo_agents.runs(id),
            sequence bigint NOT NULL CHECK (sequence > 0),
            role text NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
            content text NOT NULL,
            reference_data jsonb NOT NULL DEFAULT '[]'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (conversation_id, sequence)
        )
        """
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.runs ADD COLUMN IF NOT EXISTS input_sequence bigint"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.conversation_messages "
        "ADD COLUMN IF NOT EXISTS reference_data jsonb NOT NULL DEFAULT '[]'::jsonb"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.runs ADD COLUMN IF NOT EXISTS idempotency_key text"
    )
    connection.execute(
        "UPDATE geonemo_agents.runs r SET input_sequence=m.sequence "
        "FROM geonemo_agents.conversation_messages m "
        "WHERE r.input_message_id=m.id AND r.input_sequence IS NULL"
    )
    connection.execute("ALTER TABLE geonemo_agents.runs ALTER COLUMN input_sequence SET NOT NULL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_agents.run_events (
            run_id uuid NOT NULL REFERENCES geonemo_agents.runs(id),
            sequence bigint NOT NULL CHECK (sequence > 0),
            event text NOT NULL,
            data jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (run_id, sequence)
        )
        """
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_runs_one_active_per_conversation
        ON geonemo_agents.runs (conversation_id)
        WHERE status IN ('queued', 'running')
        """
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_runs_idempotency
        ON geonemo_agents.runs (conversation_id, idempotency_key)
        WHERE idempotency_key IS NOT NULL
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_deployments_controller
        ON geonemo_agents.deployments (status, updated_at)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_runs_controller
        ON geonemo_agents.runs (status, created_at)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_conversations_project
        ON geonemo_agents.conversations (project_id, updated_at DESC)
        """
    )
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES (1) "
        "ON CONFLICT (version) DO NOTHING"
    )
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES (2) "
        "ON CONFLICT (version) DO NOTHING"
    )
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES (3) "
        "ON CONFLICT (version) DO NOTHING"
    )
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES (4) "
        "ON CONFLICT (version) DO NOTHING"
    )


def apply_instance_schema(connection) -> None:
    """Host-local upgrade; refuse a live controller or ambiguous legacy work."""
    connection.execute("""
        DO $$ BEGIN
            IF NOT pg_try_advisory_xact_lock(734063074) THEN
                RAISE EXCEPTION 'Stop the agent controller before migrating instances';
            END IF;
            IF EXISTS (SELECT 1 FROM geonemo_agents.runs WHERE status='running')
               OR EXISTS (SELECT 1 FROM geonemo_agents.deployments WHERE status='deploying') THEN
                RAISE EXCEPTION 'Resolve interrupted work before migrating; no work was discarded';
            END IF;
            IF EXISTS (SELECT deployment_id FROM geonemo_agents.runs
                       WHERE status IN ('queued','running')
                       GROUP BY deployment_id HAVING count(*)>1)
               AND NOT EXISTS (SELECT 1 FROM geonemo_agents.schema_migrations WHERE version=5) THEN
                RAISE EXCEPTION 'Ambiguous active legacy conversations; resolve before migration';
            END IF;
        END $$
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS geonemo_agents.instances (
            id uuid PRIMARY KEY,
            agent_id uuid NOT NULL REFERENCES geonemo_agents.agents(id),
            deployment_id uuid NOT NULL UNIQUE REFERENCES geonemo_agents.deployments(id),
            idempotency_key text NOT NULL UNIQUE,
            record jsonb NOT NULL,
            agent_root bytea NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    connection.execute("""
        INSERT INTO geonemo_agents.instances
            (id,agent_id,deployment_id,idempotency_key,record,agent_root,created_at)
        SELECT d.id,d.agent_id,d.id,'legacy:'||d.id::text,
            jsonb_build_object(
                'id',d.id,'name',a.name||' · '||left(d.id::text,8),
                'agent_id',d.agent_id,'release_id',d.release_id,'deployment_id',d.id,
                'conversation_id',(SELECT c.id FROM geonemo_agents.conversations c
                    WHERE c.deployment_id=d.id AND c.session_status NOT IN ('closing','closed')
                    AND c.close_requested_at IS NULL ORDER BY c.updated_at DESC,c.id DESC LIMIT 1),
                'initial_run_id',NULL,'initial_prompt','','project_id',d.project_id,
                'collections',d.collections,'swarm_name',NULL,
                'ttl_seconds',CASE WHEN d.expires_at IS NULL THEN NULL ELSE
                    greatest(1,extract(epoch FROM d.expires_at-d.created_at)::integer) END,
                'definition_digest',r.definition_digest,
                'specialization',jsonb_build_object(
                    'description',coalesce(r.config->>'description',a.description),
                    'system_instructions',coalesce(r.config#>>'{instructions,system,content}',''),
                    'task_instructions',coalesce(r.config#>>'{instructions,task,content}',''),
                    'model_id',coalesce(r.config#>>'{models,default,model}',''),
                    'temperature',coalesce(r.config#>'{models,default,temperature}','0'::jsonb),
                    'skills',r.skill_paths,'allowed_tools',r.allowed_tools,
                    'timeout_seconds',coalesce(r.config#>'{runtime,timeout_seconds}','300'::jsonb),
                    'max_turns',coalesce(r.config#>'{runtime,max_turns}','24'::jsonb),
                    'lifecycle',a.lifecycle,'interaction_modes',a.interaction_modes,
                    'expected_definition_digest',r.definition_digest),
                'effective_release',to_jsonb(r)-'agent_root',
                'request_digest','','idempotency_key','legacy:'||d.id::text,
                'error',NULL,'created_at',d.created_at,'updated_at',d.updated_at),
            r.agent_root,d.created_at
        FROM geonemo_agents.deployments d
        JOIN geonemo_agents.agents a ON a.id=d.agent_id
        JOIN geonemo_agents.agent_releases r ON r.id=d.release_id
        ON CONFLICT (deployment_id) DO NOTHING
    """)
    connection.execute(
        "ALTER TABLE geonemo_agents.runs ADD COLUMN IF NOT EXISTS "
        "instance_id uuid REFERENCES geonemo_agents.instances(id)"
    )
    connection.execute(
        "UPDATE geonemo_agents.runs r SET instance_id=i.id "
        "FROM geonemo_agents.instances i WHERE i.deployment_id=r.deployment_id "
        "AND r.instance_id IS NULL"
    )
    connection.execute(
        "DROP INDEX IF EXISTS geonemo_agents.idx_agent_runs_one_active_per_conversation"
    )
    connection.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_runs_one_active_per_conversation
        ON geonemo_agents.runs(conversation_id)
        WHERE status IN ('queued','running') AND instance_id IS NULL""")
    connection.execute("""CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_runs_one_running_per_instance
        ON geonemo_agents.runs(instance_id) WHERE status='running' AND instance_id IS NOT NULL""")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_runs_deployment_history "
        "ON geonemo_agents.runs(deployment_id,created_at DESC,id DESC)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_runs_deployment_active "
        "ON geonemo_agents.runs(deployment_id,status,created_at,id) "
        "WHERE status IN ('queued','running')"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_conversations_deployment "
        "ON geonemo_agents.conversations(deployment_id,created_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_instances_definition "
        "ON geonemo_agents.instances(agent_id,created_at DESC)"
    )
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES (5) "
        "ON CONFLICT(version) DO NOTHING"
    )


def _apply_binding_schema(connection):
    connection.execute(
        "ALTER TABLE geonemo_agents.deployments ADD COLUMN IF NOT EXISTS owner_id text"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.deployments ADD COLUMN IF NOT EXISTS "
        "inference_binding jsonb NOT NULL DEFAULT '{}'::jsonb"
    )
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES (7) "
        "ON CONFLICT(version) DO NOTHING"
    )


def _apply_trace_schema(connection) -> None:
    """Version 11 adds trace identity after the generic execution baseline."""
    connection.execute(
        "ALTER TABLE geonemo_agents.deployments ADD COLUMN IF NOT EXISTS trace_environment text"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.deployments ADD COLUMN IF NOT EXISTS trace_phoenix_project text"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.runs ADD COLUMN IF NOT EXISTS trace_context jsonb"
    )
    connection.execute(
        "ALTER TABLE geonemo_agents.runs ADD COLUMN IF NOT EXISTS trace_root_span_id text"
    )
    connection.execute("""
        CREATE TABLE IF NOT EXISTS geonemo_agents.trace_relations (
            run_id uuid NOT NULL REFERENCES geonemo_agents.runs(id),
            relation_key text NOT NULL,
            workflow_execution_id text,
            data jsonb NOT NULL,
            PRIMARY KEY (run_id, relation_key)
        )
    """)
    connection.execute(
        "ALTER TABLE geonemo_agents.trace_relations ALTER COLUMN "
        "workflow_execution_id DROP NOT NULL"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS trace_relations_predecessor_idx ON "
        "geonemo_agents.trace_relations((data->>'predecessor_run_id'), run_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS trace_relations_execution_idx ON "
        "geonemo_agents.trace_relations(workflow_execution_id, run_id)"
    )
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES (11) "
        "ON CONFLICT(version) DO NOTHING"
    )


def apply_execution_schema(connection):
    """Add durable tasks without rewriting any legacy instance or receipt."""
    connection.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM geonemo_agents.instances i
                       JOIN geonemo_agents.deployments d ON d.id=i.deployment_id
                       WHERE i.record->>'work_mode'='collection_vessel_reports'
                         AND d.status NOT IN ('stopped','expired','failed')) THEN
                RAISE EXCEPTION 'Stop specialized instances before upgrading; '
                                'relaunch with run conditions';
            END IF;
        END $$;
        CREATE TABLE IF NOT EXISTS geonemo_agents.execution_tasks (
            id uuid PRIMARY KEY,
            instance_id uuid NOT NULL REFERENCES geonemo_agents.instances(id),
            record jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS execution_tasks_instance
            ON geonemo_agents.execution_tasks(instance_id,created_at,id);
        CREATE TABLE IF NOT EXISTS geonemo_agents.execution_controls (
            instance_id uuid PRIMARY KEY REFERENCES geonemo_agents.instances(id),
            record jsonb NOT NULL
        );
        CREATE TABLE IF NOT EXISTS geonemo_agents.execution_operations (
            id text PRIMARY KEY, record jsonb NOT NULL
        );
        INSERT INTO geonemo_agents.schema_migrations(version) VALUES(10) ON CONFLICT DO NOTHING;
    """)


def apply_agent_schema(connection, *, online: bool = False) -> None:
    """Apply pending versions only; installed instance schemas never quiesce again."""
    connection.execute("SET LOCAL lock_timeout = '2s'")
    connection.execute("SELECT pg_advisory_xact_lock(734063075)")
    relation = connection.execute(
        "SELECT to_regclass('geonemo_agents.schema_migrations') AS relation"
    ).fetchone()["relation"]
    installed = set()
    if relation:
        installed = {
            row["version"]
            for row in connection.execute(
                "SELECT version FROM geonemo_agents.schema_migrations"
            ).fetchall()
        }
    if online and (
        not {1, 2, 3, 4, 5, 6, 7} <= installed
        or installed - {1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13}
    ):
        raise RuntimeError(
            "online deployment requires the installed agents baseline (versions 1-7); "
            "perform the legacy upgrade through host-local administration"
        )
    if not {1, 2, 3, 4} <= installed:
        _apply_legacy_schema(connection)
    if 5 not in installed:
        apply_instance_schema(connection)
    if 6 not in installed:
        _record_retired_workflow_version(connection)
    if 7 not in installed:
        _apply_binding_schema(connection)

    # Version 9 adds independently owned journal tables; it is compatible with
    # existing turns and does not alter their records or execution indexes.
    if 9 not in installed:
        from geonemo.reference.orchestration.agent_service.events.store import apply_event_schema

        apply_event_schema(connection)
    if 10 not in installed:
        if online:
            raise RuntimeError(
                "generic execution requires host-local database migrate and relaunch preflight"
            )
        apply_execution_schema(connection)

    if 11 not in installed:
        # Migration 10 formerly held tracing on the unmerged branch. Verify the
        # generic baseline exists rather than guessing from that version alone.
        execution = connection.execute(
            "SELECT to_regclass('geonemo_agents.execution_tasks') AS relation"
        ).fetchone()["relation"]
        if not execution:
            if online:
                raise RuntimeError(
                    "generic execution requires host-local database migrate and relaunch preflight"
                )
            apply_execution_schema(connection)
        _apply_trace_schema(connection)

    if 12 not in installed:
        _apply_dataset_schema(connection)
    # Version 13 adds the wake consumer's feed positions. It is additive, so it also
    # applies online. The wake journal's own program (events/store.py) is unchanged.
    if 13 not in installed:
        _apply_event_cursor_schema(connection)


def _record_retired_workflow_version(connection) -> None:
    """Version 6 created the retired collection-workflow tables (#91, decision P112).

    New databases record the version without the tables, so the online baseline (versions
    1 to 7) still holds. Databases that have the tables keep them until an operator runs
    ``geonemo-services agents purge-legacy-workflows``.
    """
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES(6) "
        "ON CONFLICT(version) DO NOTHING"
    )


def _apply_event_cursor_schema(connection):
    """Where the wake consumer stands in each event feed it reads (decision P93)."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS geonemo_agents.event_cursors (
            feed text NOT NULL,
            key text NOT NULL,
            position bigint NOT NULL,
            updated_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (feed, key)
        )
    """)
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES(13) ON CONFLICT DO NOTHING"
    )


def _apply_dataset_schema(connection):
    connection.execute(
        "ALTER TABLE geonemo_agents.deployments ADD COLUMN IF NOT EXISTS "
        "datasets jsonb NOT NULL DEFAULT '[]'::jsonb"
    )
    connection.execute(
        "INSERT INTO geonemo_agents.schema_migrations(version) VALUES(12) ON CONFLICT DO NOTHING"
    )
