# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistence contract and safe domain failures for vessel detection runs."""

from __future__ import annotations

from typing import Protocol

from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionResult,
    VesselDetectionRun,
    VesselRunError,
    VesselRunPhase,
    VesselSensor,
)

from .models import LeasedVesselRun


class VesselDetectionNotFoundError(LookupError):
    pass


class VesselDetectionConflictError(RuntimeError):
    pass


class VesselDetectionResultNotReadyError(RuntimeError):
    pass


class VesselDetectionStore(Protocol):
    def create_run(
        self,
        *,
        project_id: str,
        sensor: VesselSensor,
        source: CollectionRecordRef,
        idempotency_key: str,
    ) -> VesselDetectionRun: ...

    def get_run(self, run_id: str, *, project_id: str) -> VesselDetectionRun: ...

    def set_phase(
        self, run_id: str, *, phase: VesselRunPhase, project_id: str
    ) -> VesselDetectionRun: ...

    def complete_run(
        self, run_id: str, result: VesselDetectionResult, *, project_id: str
    ) -> VesselDetectionRun: ...

    def fail_run(
        self, run_id: str, error: VesselRunError, *, project_id: str
    ) -> VesselDetectionRun: ...

    def cancel_run(self, run_id: str, *, project_id: str) -> VesselDetectionRun: ...

    def get_result(
        self,
        run_id: str,
        *,
        project_id: str,
        limit: int = 200,
        cursor: str | None = None,
    ) -> VesselDetectionResult: ...

    def claim_run(
        self,
        *,
        worker_id: str,
        enabled_sensors: tuple[VesselSensor, ...],
        lease_seconds: int,
        max_attempts: int,
    ) -> LeasedVesselRun | None: ...

    def renew_lease(
        self, run_id: str, *, worker_id: str, lease_seconds: int
    ) -> LeasedVesselRun: ...

    def yield_lease(self, run_id: str, *, worker_id: str) -> VesselDetectionRun: ...

    def defer_run(self, run_id: str, *, worker_id: str) -> VesselDetectionRun: ...

    def attach_platform_job(
        self,
        run_id: str,
        *,
        worker_id: str,
        job_name: str,
        input_sha256: str,
    ) -> LeasedVesselRun: ...

    def set_platform_status(
        self, run_id: str, *, worker_id: str, status: str
    ) -> LeasedVesselRun: ...

    def retry_run(
        self, run_id: str, error: VesselRunError, *, worker_id: str
    ) -> VesselDetectionRun: ...

    def finalize_cancel(self, run_id: str, *, worker_id: str) -> VesselDetectionRun: ...


__all__ = [
    "VesselDetectionConflictError",
    "VesselDetectionNotFoundError",
    "VesselDetectionResultNotReadyError",
    "VesselDetectionStore",
]
