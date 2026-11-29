# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Idempotent PostgreSQL schema for Services-owned tool runs."""

from __future__ import annotations


def apply_vessel_detection_schema(connection) -> None:
    connection.execute("CREATE SCHEMA IF NOT EXISTS geonemo_tools")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_tools.schema_migrations (
            version integer PRIMARY KEY,
            applied_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_tools.vessel_runs (
            id uuid PRIMARY KEY,
            project_id text NOT NULL,
            sensor text NOT NULL CHECK (sensor IN ('sentinel-1', 'sentinel-2')),
            collection text NOT NULL,
            record_id text NOT NULL,
            idempotency_key text NOT NULL,
            request_fingerprint text NOT NULL CHECK (length(request_fingerprint) = 64),
            status text NOT NULL CHECK (
                status IN ('queued', 'validating', 'running', 'succeeded', 'failed', 'cancelled')
            ),
            phase text NOT NULL CHECK (
                phase IN (
                    'queued', 'source_validation', 'preprocessing', 'inference',
                    'postprocessing', 'persisting', 'complete'
                )
            ),
            cancel_requested boolean NOT NULL DEFAULT false,
            result jsonb,
            error jsonb,
            lease_owner text,
            lease_expires_at timestamptz,
            attempt integer NOT NULL DEFAULT 0 CHECK (attempt >= 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            started_at timestamptz,
            completed_at timestamptz,
            UNIQUE (project_id, idempotency_key)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_tools.vessel_run_events (
            run_id uuid NOT NULL REFERENCES geonemo_tools.vessel_runs(id) ON DELETE CASCADE,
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
        CREATE TABLE IF NOT EXISTS geonemo_tools.vessel_detections (
            run_id uuid NOT NULL REFERENCES geonemo_tools.vessel_runs(id) ON DELETE CASCADE,
            ordinal integer NOT NULL CHECK (ordinal >= 0),
            detection jsonb NOT NULL,
            PRIMARY KEY (run_id, ordinal)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS geonemo_tools.vessel_artifacts (
            id uuid PRIMARY KEY,
            run_id uuid NOT NULL REFERENCES geonemo_tools.vessel_runs(id) ON DELETE CASCADE,
            media_type text NOT NULL,
            byte_size bigint NOT NULL CHECK (byte_size >= 0),
            sha256 text NOT NULL CHECK (length(sha256) = 64),
            storage_key text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL,
            UNIQUE (run_id, storage_key)
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_vessel_runs_claim
        ON geonemo_tools.vessel_runs (status, created_at)
        WHERE status IN ('queued', 'validating', 'running')
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_vessel_runs_lease
        ON geonemo_tools.vessel_runs (lease_expires_at)
        WHERE status IN ('validating', 'running')
        """
    )
    connection.execute(
        "INSERT INTO geonemo_tools.schema_migrations(version) VALUES (1) "
        "ON CONFLICT (version) DO NOTHING"
    )
    # Version 2 adds private Platform Jobs reconciliation state. ALTERs are
    # deliberately idempotent because production migrations may be retried.
    connection.execute(
        "ALTER TABLE geonemo_tools.vessel_runs "
        "ADD COLUMN IF NOT EXISTS platform_job_name text"
    )
    connection.execute(
        "ALTER TABLE geonemo_tools.vessel_runs "
        "ADD COLUMN IF NOT EXISTS platform_input_sha256 text "
        "CHECK (platform_input_sha256 IS NULL OR length(platform_input_sha256) = 64)"
    )
    connection.execute(
        "ALTER TABLE geonemo_tools.vessel_runs "
        "ADD COLUMN IF NOT EXISTS platform_status text"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_vessel_runs_platform_job "
        "ON geonemo_tools.vessel_runs(platform_job_name) "
        "WHERE platform_job_name IS NOT NULL"
    )
    connection.execute(
        "INSERT INTO geonemo_tools.schema_migrations(version) VALUES (2) "
        "ON CONFLICT (version) DO NOTHING"
    )


__all__ = ["apply_vessel_detection_schema"]
