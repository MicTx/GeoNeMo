# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thread-safe in-memory vessel run store for tests and hosted development."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import uuid
from datetime import UTC, datetime

from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionResult,
    VesselDetectionRun,
    VesselRunError,
    VesselRunPhase,
    VesselRunStatus,
    VesselSensor,
)

from .models import StoredVesselRun
from .store import (
    VesselDetectionConflictError,
    VesselDetectionNotFoundError,
    VesselDetectionResultNotReadyError,
)


def paginate_result(
    result: VesselDetectionResult, *, limit: int, cursor: str | None
) -> VesselDetectionResult:
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    offset = 0
    if cursor is not None:
        try:
            padding = "=" * (-len(cursor) % 4)
            payload = json.loads(base64.urlsafe_b64decode(cursor + padding))
            if payload.get("run_id") != result.run_id:
                raise ValueError
            offset = int(payload["offset"])
            if isinstance(payload["offset"], bool) or not 0 <= offset < len(result.detections):
                raise ValueError
        except Exception as exc:  # noqa: BLE001 - cursor is untrusted input
            raise ValueError("invalid vessel detection result cursor") from exc
    complete = result.detections
    page = complete[offset : offset + limit]
    next_offset = offset + len(page)
    next_cursor = None
    if next_offset < len(complete):
        encoded = json.dumps(
            {"run_id": result.run_id, "offset": next_offset}, separators=(",", ":")
        ).encode()
        next_cursor = base64.urlsafe_b64encode(encoded).decode().rstrip("=")
    return result.model_copy(
        update={"detections": page, "total": len(complete), "next_cursor": next_cursor}
    )


def request_fingerprint(sensor: VesselSensor, source: CollectionRecordRef) -> str:
    encoded = json.dumps(
        {"sensor": sensor.value, "source": source.model_dump(mode="json")},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


class MemoryVesselDetectionStore:
    """Process-local implementation retaining production state invariants."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._runs: dict[str, StoredVesselRun] = {}
        self._idempotency: dict[tuple[str, str], str] = {}

    def create_run(
        self,
        *,
        project_id: str,
        sensor: VesselSensor,
        source: CollectionRecordRef,
        idempotency_key: str,
    ) -> VesselDetectionRun:
        fingerprint = request_fingerprint(sensor, source)
        with self._lock:
            existing_id = self._idempotency.get((project_id, idempotency_key))
            if existing_id is not None:
                existing = self._runs[existing_id]
                if existing.request_fingerprint != fingerprint:
                    raise VesselDetectionConflictError(
                        "idempotency key was already used for a different request"
                    )
                return existing.run
            run_id = uuid.uuid4().hex
            run = VesselDetectionRun(
                id=run_id,
                sensor=sensor,
                source=source,
                status=VesselRunStatus.QUEUED,
                phase=VesselRunPhase.QUEUED,
                created_at=datetime.now(UTC),
            )
            self._runs[run_id] = StoredVesselRun(
                project_id=project_id,
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                run=run,
            )
            self._idempotency[(project_id, idempotency_key)] = run_id
            return run

    def _stored(self, run_id: str, project_id: str) -> StoredVesselRun:
        stored = self._runs.get(run_id)
        if stored is None or stored.project_id != project_id:
            raise VesselDetectionNotFoundError("vessel detection run was not found")
        return stored

    def get_run(self, run_id: str, *, project_id: str) -> VesselDetectionRun:
        with self._lock:
            return self._stored(run_id, project_id).run

    def set_phase(
        self, run_id: str, *, phase: VesselRunPhase, project_id: str
    ) -> VesselDetectionRun:
        with self._lock:
            stored = self._stored(run_id, project_id)
            if stored.run.status in {
                VesselRunStatus.SUCCEEDED,
                VesselRunStatus.FAILED,
                VesselRunStatus.CANCELLED,
            }:
                return stored.run
            started_at = stored.run.started_at or datetime.now(UTC)
            status = (
                VesselRunStatus.VALIDATING
                if phase is VesselRunPhase.SOURCE_VALIDATION
                else VesselRunStatus.RUNNING
            )
            stored.run = stored.run.model_copy(
                update={"status": status, "phase": phase, "started_at": started_at}
            )
            return stored.run

    def complete_run(
        self, run_id: str, result: VesselDetectionResult, *, project_id: str
    ) -> VesselDetectionRun:
        with self._lock:
            stored = self._stored(run_id, project_id)
            if stored.run.cancel_requested:
                return self.cancel_run(run_id, project_id=project_id)
            if stored.run.status in {VesselRunStatus.FAILED, VesselRunStatus.CANCELLED}:
                return stored.run
            stored.result = result
            stored.run = stored.run.model_copy(
                update={
                    "status": VesselRunStatus.SUCCEEDED,
                    "phase": VesselRunPhase.COMPLETE,
                    "completed_at": result.completed_at,
                    "result_available": True,
                }
            )
            return stored.run

    def fail_run(
        self, run_id: str, error: VesselRunError, *, project_id: str
    ) -> VesselDetectionRun:
        with self._lock:
            stored = self._stored(run_id, project_id)
            if stored.run.status in {VesselRunStatus.SUCCEEDED, VesselRunStatus.CANCELLED}:
                return stored.run
            stored.run = stored.run.model_copy(
                update={
                    "status": VesselRunStatus.FAILED,
                    "phase": VesselRunPhase.COMPLETE,
                    "completed_at": datetime.now(UTC),
                    "error": error,
                }
            )
            return stored.run

    def cancel_run(self, run_id: str, *, project_id: str) -> VesselDetectionRun:
        with self._lock:
            stored = self._stored(run_id, project_id)
            if stored.run.status in {VesselRunStatus.SUCCEEDED, VesselRunStatus.FAILED}:
                return stored.run
            if stored.run.status is VesselRunStatus.CANCELLED:
                return stored.run
            stored.run = stored.run.model_copy(
                update={
                    "status": VesselRunStatus.CANCELLED,
                    "phase": VesselRunPhase.COMPLETE,
                    "cancel_requested": True,
                    "completed_at": datetime.now(UTC),
                }
            )
            return stored.run

    def compatible_runs(self, *, project_id, sensor, source, inventory, tree):
        with self._lock:
            return [
                stored.run.model_copy(deep=True)
                for stored in self._runs.values()
                if stored.project_id == project_id
                and stored.run.sensor == sensor
                and stored.run.source == source
                and stored.result is not None
                and stored.run.status == VesselRunStatus.SUCCEEDED
                and stored.result.source.inventory_sha256 == inventory
                and stored.result.source.tree_sha256 == tree
            ]

    def get_result(
        self,
        run_id: str,
        *,
        project_id: str,
        limit: int = 200,
        cursor: str | None = None,
    ) -> VesselDetectionResult:
        with self._lock:
            stored = self._stored(run_id, project_id)
            if stored.result is None or stored.run.status is not VesselRunStatus.SUCCEEDED:
                raise VesselDetectionResultNotReadyError("vessel detection result is not ready")
            return paginate_result(stored.result, limit=limit, cursor=cursor)


__all__ = ["MemoryVesselDetectionStore", "paginate_result", "request_fingerprint"]
