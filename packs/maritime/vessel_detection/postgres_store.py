# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PostgreSQL persistence for vessel detector run lifecycle."""

from __future__ import annotations

import uuid
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionResult,
    VesselDetectionRun,
    VesselRunError,
    VesselRunPhase,
    VesselRunStatus,
    VesselSensor,
)

from .memory import paginate_result, request_fingerprint
from .models import LeasedVesselRun
from .store import (
    VesselDetectionConflictError,
    VesselDetectionNotFoundError,
    VesselDetectionResultNotReadyError,
)

_RUN_COLUMNS = """
    id::text, project_id, sensor, collection, record_id, status, phase,
    cancel_requested, result, error, created_at, started_at, completed_at
"""
_LEASE_COLUMNS = (
    _RUN_COLUMNS
    + """,
    project_id AS private_project_id, attempt, lease_owner, lease_expires_at,
    platform_job_name, platform_input_sha256, platform_status
"""
)


class PostgresVesselDetectionStore:
    """Least-privilege PostgreSQL adapter usable by API and worker processes."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._schema_ready = False

    def _connect(self):
        import psycopg

        return psycopg.connect(self.dsn, row_factory=dict_row)

    def ensure_schema(self) -> None:
        from .schema import apply_vessel_detection_schema

        with self._connect() as connection:
            apply_vessel_detection_schema(connection)
        self._schema_ready = True

    def verify_schema(self) -> None:
        if self._schema_ready:
            return
        with self._connect() as connection:
            row = connection.execute(
                "SELECT to_regclass('geonemo_tools.vessel_runs')::text AS runs"
            ).fetchone()
        if not row or not row["runs"]:
            raise ConnectionError(
                "tools schema is unavailable; run 'geonemo-services database migrate'"
            )
        self._schema_ready = True

    @staticmethod
    def _run(row: dict[str, Any]) -> VesselDetectionRun:
        return VesselDetectionRun(
            id=row["id"],
            sensor=row["sensor"],
            source=CollectionRecordRef(collection=row["collection"], record_id=row["record_id"]),
            status=row["status"],
            phase=row["phase"],
            cancel_requested=row["cancel_requested"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            result_available=row["status"] == VesselRunStatus.SUCCEEDED,
            # Retry diagnostics remain private while a run is nonterminal. The
            # public contract permits an error only on a failed run.
            error=(
                VesselRunError.model_validate(row["error"])
                if row["status"] == VesselRunStatus.FAILED and row["error"]
                else None
            ),
        )

    @classmethod
    def _lease(cls, row: dict[str, Any]) -> LeasedVesselRun:
        return LeasedVesselRun(
            run=cls._run(row),
            project_id=row["private_project_id"],
            attempt=row["attempt"],
            lease_owner=row["lease_owner"],
            lease_expires_at=row["lease_expires_at"],
            platform_job_name=row["platform_job_name"],
            platform_input_sha256=row["platform_input_sha256"],
            platform_status=row["platform_status"],
        )

    @staticmethod
    def _append_event(connection, run_id: str, event: str, data: dict[str, Any]) -> None:
        connection.execute(
            """
            INSERT INTO geonemo_tools.vessel_run_events (run_id, sequence, event, data)
            SELECT %s, COALESCE(max(sequence), 0) + 1, %s, %s
            FROM geonemo_tools.vessel_run_events WHERE run_id=%s
            """,
            (run_id, event, Jsonb(data), run_id),
        )

    def create_run(
        self,
        *,
        project_id: str,
        sensor: VesselSensor,
        source: CollectionRecordRef,
        idempotency_key: str,
    ) -> VesselDetectionRun:
        self.verify_schema()
        fingerprint = request_fingerprint(sensor, source)
        with self._connect() as connection:
            run_id = str(uuid.uuid4())
            row = connection.execute(
                """
                INSERT INTO geonemo_tools.vessel_runs (
                    id, project_id, sensor, collection, record_id, idempotency_key,
                    request_fingerprint, status, phase
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'queued', 'queued')
                ON CONFLICT (project_id, idempotency_key) DO NOTHING
                RETURNING """
                + _RUN_COLUMNS,
                (
                    run_id,
                    project_id,
                    sensor.value,
                    source.collection,
                    source.record_id,
                    idempotency_key,
                    fingerprint,
                ),
            ).fetchone()
            if row is None:
                existing = connection.execute(
                    "SELECT request_fingerprint, "
                    + _RUN_COLUMNS
                    + " FROM geonemo_tools.vessel_runs "
                    "WHERE project_id=%s AND idempotency_key=%s FOR UPDATE",
                    (project_id, idempotency_key),
                ).fetchone()
                if existing["request_fingerprint"] != fingerprint:
                    raise VesselDetectionConflictError(
                        "idempotency key was already used for a different request"
                    )
                return self._run(existing)
            self._append_event(connection, run_id, "run.queued", {})
        return self._run(row)

    def get_run(self, run_id: str, *, project_id: str) -> VesselDetectionRun:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT " + _RUN_COLUMNS + " FROM geonemo_tools.vessel_runs "
                "WHERE id=%s AND project_id=%s",
                (run_id, project_id),
            ).fetchone()
        if row is None:
            raise VesselDetectionNotFoundError("vessel detection run was not found")
        return self._run(row)

    def set_phase(
        self, run_id: str, *, phase: VesselRunPhase, project_id: str
    ) -> VesselDetectionRun:
        self.verify_schema()
        status = (
            VesselRunStatus.VALIDATING
            if phase is VesselRunPhase.SOURCE_VALIDATION
            else VesselRunStatus.RUNNING
        )
        with self._connect() as connection:
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET status=%s, phase=%s, "
                "started_at=COALESCE(started_at, now()) "
                "WHERE id=%s AND project_id=%s "
                "AND status IN ('queued', 'validating', 'running') RETURNING " + _RUN_COLUMNS,
                (status.value, phase.value, run_id, project_id),
            ).fetchone()
            if row is not None:
                self._append_event(connection, run_id, f"run.{phase.value}", {})
        if row is None:
            return self.get_run(run_id, project_id=project_id)
        return self._run(row)

    def complete_run(
        self, run_id: str, result: VesselDetectionResult, *, project_id: str
    ) -> VesselDetectionRun:
        self.verify_schema()
        payload = result.model_dump(mode="json")
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT " + _RUN_COLUMNS + " FROM geonemo_tools.vessel_runs "
                "WHERE id=%s AND project_id=%s FOR UPDATE",
                (run_id, project_id),
            ).fetchone()
            if existing is None:
                raise VesselDetectionNotFoundError("vessel detection run was not found")
            if existing["status"] in {"succeeded", "failed", "cancelled"}:
                return self._run(existing)
            if existing["cancel_requested"]:
                row = connection.execute(
                    "UPDATE geonemo_tools.vessel_runs SET status='cancelled', phase='complete', "
                    "completed_at=now() WHERE id=%s RETURNING " + _RUN_COLUMNS,
                    (run_id,),
                ).fetchone()
                self._append_event(connection, run_id, "run.cancelled", {})
                return self._run(row)
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET status='succeeded', phase='complete', "
                "result=%s, completed_at=%s, lease_owner=NULL, lease_expires_at=NULL "
                "WHERE id=%s RETURNING " + _RUN_COLUMNS,
                (Jsonb(payload), result.completed_at, run_id),
            ).fetchone()
            connection.execute(
                "DELETE FROM geonemo_tools.vessel_detections WHERE run_id=%s", (run_id,)
            )
            for ordinal, detection in enumerate(result.detections):
                connection.execute(
                    "INSERT INTO geonemo_tools.vessel_detections "
                    "(run_id, ordinal, detection) VALUES (%s, %s, %s)",
                    (run_id, ordinal, Jsonb(detection.model_dump(mode="json"))),
                )
            self._append_event(
                connection, run_id, "run.succeeded", {"detections": len(result.detections)}
            )
        return self._run(row)

    def fail_run(
        self, run_id: str, error: VesselRunError, *, project_id: str
    ) -> VesselDetectionRun:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET status='failed', phase='complete', "
                "error=%s, completed_at=now(), lease_owner=NULL, lease_expires_at=NULL "
                "WHERE id=%s AND project_id=%s "
                "AND status NOT IN ('succeeded', 'cancelled') RETURNING " + _RUN_COLUMNS,
                (Jsonb(error.model_dump(mode="json")), run_id, project_id),
            ).fetchone()
            if row is not None:
                self._append_event(connection, run_id, "run.failed", {"code": error.code})
        if row is None:
            return self.get_run(run_id, project_id=project_id)
        return self._run(row)

    def cancel_run(self, run_id: str, *, project_id: str) -> VesselDetectionRun:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE geonemo_tools.vessel_runs SET
                    cancel_requested=CASE
                        WHEN status IN ('succeeded', 'failed') THEN cancel_requested ELSE true END,
                    status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END,
                    phase=CASE WHEN status='queued' THEN 'complete' ELSE phase END,
                    completed_at=CASE WHEN status='queued' THEN now() ELSE completed_at END
                WHERE id=%s AND project_id=%s RETURNING """
                + _RUN_COLUMNS,
                (run_id, project_id),
            ).fetchone()
            if row is not None and row["cancel_requested"]:
                self._append_event(connection, run_id, "run.cancellation_requested", {})
        if row is None:
            raise VesselDetectionNotFoundError("vessel detection run was not found")
        return self._run(row)

    def compatible_runs(self, *, project_id, sensor, source, inventory, tree):
        with self._connect() as c:
            rows = c.execute(
                f"SELECT {_RUN_COLUMNS} FROM geonemo_tools.vessel_runs "
                "WHERE project_id=%s AND sensor=%s AND collection=%s AND record_id=%s "
                "AND status='succeeded' AND result->'source'->>'inventory_sha256'=%s "
                "AND result->'source'->>'tree_sha256'=%s ORDER BY created_at,id LIMIT 100",
                (project_id, sensor.value, source.collection, source.record_id, inventory, tree),
            ).fetchall()
        return [self._run(row) for row in rows]

    def get_result(
        self,
        run_id: str,
        *,
        project_id: str,
        limit: int = 200,
        cursor: str | None = None,
    ) -> VesselDetectionResult:
        self.verify_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status, result FROM geonemo_tools.vessel_runs "
                "WHERE id=%s AND project_id=%s",
                (run_id, project_id),
            ).fetchone()
        if row is None:
            raise VesselDetectionNotFoundError("vessel detection run was not found")
        if row["status"] != "succeeded" or row["result"] is None:
            raise VesselDetectionResultNotReadyError("vessel detection result is not ready")
        result = VesselDetectionResult.model_validate(row["result"])
        return paginate_result(result, limit=limit, cursor=cursor)

    def claim_run(
        self,
        *,
        worker_id: str,
        enabled_sensors: tuple[VesselSensor, ...],
        lease_seconds: int = 300,
        max_attempts: int = 3,
    ) -> LeasedVesselRun | None:
        """Lease queued work or recover one expired in-flight lease."""

        self.verify_schema()
        if not enabled_sensors:
            return None
        sensor_values = [sensor.value for sensor in enabled_sensors]
        with self._connect() as connection:
            selected = connection.execute(
                "SELECT id, project_id FROM geonemo_tools.vessel_runs "
                "WHERE sensor = ANY(%s) AND ((cancel_requested=false AND ("
                "(status='queued' AND (lease_expires_at IS NULL OR lease_expires_at <= now())) "
                "OR (status IN ('validating', 'running') "
                "AND lease_expires_at <= now())) AND (attempt < %s OR "
                "platform_job_name IS NOT NULL)) OR (cancel_requested=true AND "
                "status IN ('validating', 'running') AND lease_expires_at <= now() "
                "AND platform_job_name IS NOT NULL)) "
                "ORDER BY (status='queued') DESC, created_at "
                "FOR UPDATE SKIP LOCKED LIMIT 1",
                (sensor_values, max_attempts),
            ).fetchone()
            if selected is None:
                return None
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET status=CASE "
                "WHEN platform_job_name IS NULL THEN 'validating' ELSE 'running' END, "
                "phase=CASE WHEN platform_job_name IS NULL THEN 'source_validation' "
                "ELSE 'inference' END, started_at=COALESCE(started_at, now()), "
                "lease_owner=%s, lease_expires_at=now() + (%s * interval '1 second'), "
                "attempt=CASE WHEN platform_job_name IS NULL THEN attempt+1 ELSE attempt END "
                "WHERE id=%s RETURNING " + _LEASE_COLUMNS,
                (worker_id, lease_seconds, selected["id"]),
            ).fetchone()
            self._append_event(connection, selected["id"], "run.claimed", {})
        return self._lease(row)

    def _owned_lease(self, connection, run_id: str, worker_id: str) -> dict[str, Any]:
        row = connection.execute(
            "SELECT " + _LEASE_COLUMNS + " FROM geonemo_tools.vessel_runs "
            "WHERE id=%s AND lease_owner=%s AND lease_expires_at >= now() FOR UPDATE",
            (run_id, worker_id),
        ).fetchone()
        if row is None:
            raise VesselDetectionConflictError("vessel run lease is not owned by this controller")
        return row

    def renew_lease(self, run_id: str, *, worker_id: str, lease_seconds: int) -> LeasedVesselRun:
        self.verify_schema()
        with self._connect() as connection:
            self._owned_lease(connection, run_id, worker_id)
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET lease_expires_at="
                "now() + (%s * interval '1 second') WHERE id=%s RETURNING " + _LEASE_COLUMNS,
                (lease_seconds, run_id),
            ).fetchone()
        return self._lease(row)

    def yield_lease(self, run_id: str, *, worker_id: str) -> VesselDetectionRun:
        """Make an in-flight run eligible for later reconciliation without retrying it."""

        self.verify_schema()
        with self._connect() as connection:
            self._owned_lease(connection, run_id, worker_id)
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET lease_owner=NULL, "
                "lease_expires_at=now() WHERE id=%s RETURNING " + _RUN_COLUMNS,
                (run_id,),
            ).fetchone()
        return self._run(row)

    def attach_platform_job(
        self,
        run_id: str,
        *,
        worker_id: str,
        job_name: str,
        input_sha256: str,
    ) -> LeasedVesselRun:
        self.verify_schema()
        with self._connect() as connection:
            existing = self._owned_lease(connection, run_id, worker_id)
            if existing["platform_job_name"] not in {None, job_name}:
                raise VesselDetectionConflictError("vessel run is attached to a different job")
            if existing["platform_input_sha256"] not in {None, input_sha256}:
                raise VesselDetectionConflictError("vessel run job input changed")
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET platform_job_name=%s, "
                "platform_input_sha256=%s, platform_status='created', status='running', "
                "phase='inference' WHERE id=%s RETURNING " + _LEASE_COLUMNS,
                (job_name, input_sha256, run_id),
            ).fetchone()
            self._append_event(connection, run_id, "run.job_attached", {"job": job_name})
        return self._lease(row)

    def defer_run(self, run_id: str, *, worker_id: str) -> VesselDetectionRun:
        """Release unsubmitted backpressure without spending a model retry attempt."""
        self.verify_schema()
        with self._connect() as connection:
            existing = self._owned_lease(connection, run_id, worker_id)
            if existing["platform_job_name"] is not None:
                raise VesselDetectionConflictError("an attached vessel attempt cannot be deferred")
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET "
                "status=CASE WHEN cancel_requested THEN 'cancelled' ELSE 'queued' END, "
                "phase=CASE WHEN cancel_requested THEN 'complete' ELSE 'queued' END, "
                "completed_at=CASE WHEN cancel_requested THEN now() ELSE completed_at END, "
                "attempt=GREATEST(attempt-1, 0), lease_owner=NULL, "
                "lease_expires_at=now() + interval '2 seconds' WHERE id=%s RETURNING "
                + _RUN_COLUMNS,
                (run_id,),
            ).fetchone()
            event = "run.cancelled" if existing["cancel_requested"] else "run.admission_deferred"
            self._append_event(connection, run_id, event, {})
        return self._run(row)

    def set_platform_status(self, run_id: str, *, worker_id: str, status: str) -> LeasedVesselRun:
        self.verify_schema()
        with self._connect() as connection:
            self._owned_lease(connection, run_id, worker_id)
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET platform_status=%s "
                "WHERE id=%s RETURNING " + _LEASE_COLUMNS,
                (status, run_id),
            ).fetchone()
        return self._lease(row)

    def retry_run(
        self, run_id: str, error: VesselRunError, *, worker_id: str
    ) -> VesselDetectionRun:
        self.verify_schema()
        with self._connect() as connection:
            self._owned_lease(connection, run_id, worker_id)
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET status='queued', phase='queued', "
                "error=%s, platform_job_name=NULL, platform_input_sha256=NULL, "
                "platform_status=NULL, lease_owner=NULL, lease_expires_at=NULL "
                "WHERE id=%s RETURNING " + _RUN_COLUMNS,
                (Jsonb(error.model_dump(mode="json")), run_id),
            ).fetchone()
            self._append_event(connection, run_id, "run.retry_queued", {"code": error.code})
        return self._run(row)

    def finalize_cancel(self, run_id: str, *, worker_id: str) -> VesselDetectionRun:
        self.verify_schema()
        with self._connect() as connection:
            self._owned_lease(connection, run_id, worker_id)
            row = connection.execute(
                "UPDATE geonemo_tools.vessel_runs SET status='cancelled', phase='complete', "
                "completed_at=now(), lease_owner=NULL, lease_expires_at=NULL "
                "WHERE id=%s RETURNING " + _RUN_COLUMNS,
                (run_id,),
            ).fetchone()
            self._append_event(connection, run_id, "run.cancelled", {})
        return self._run(row)

    def ping(self) -> bool:
        self.verify_schema()
        with self._connect() as connection:
            return connection.execute("SELECT 1 AS value").fetchone()["value"] == 1

    def close(self) -> None:
        return None


__all__ = ["PostgresVesselDetectionStore"]
