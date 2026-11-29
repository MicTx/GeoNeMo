# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport-neutral vessel detection run controller."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor

from geonemo.packs.maritime.client.vessel_detection import (
    VesselDetectionResult,
    VesselRunError,
    VesselRunPhase,
    VesselRunStatus,
    VesselSensor,
)
from geonemo.packs.sentinel.resolver import CollectionProductResolver, CollectionResolutionError
from geonemo.tools.runs.controller import RunController, RunLeaseHeartbeatError

from .input_cleanup import InputCleanupIntent
from .jobs import (
    VesselExpectedProfile,
    VesselJobsClient,
    VesselJobsError,
)
from .models import LeasedVesselRun, WorkerManifest
from .store import VesselDetectionStore
from .worker import VesselWorker

logger = logging.getLogger(__name__)


class VesselLeaseHeartbeatError(RunLeaseHeartbeatError):
    """The controller can no longer prove ownership of its claimed run."""


class VesselDetectionController:
    def __init__(
        self,
        store: VesselDetectionStore,
        resolver: CollectionProductResolver,
        worker: VesselWorker,
        *,
        asynchronous: bool = False,
    ) -> None:
        self.store = store
        self.resolver = resolver
        self.worker = worker
        self._executor = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="vessel-detection-dev")
            if asynchronous
            else None
        )
        self._futures: set[Future[None]] = set()

    def submit(self, run_id: str, *, project_id: str) -> None:
        """Schedule development work without blocking the submission response."""

        if self._executor is None:
            return
        future = self._executor.submit(self.process_run, run_id, project_id=project_id)
        self._futures.add(future)
        future.add_done_callback(self._futures.discard)

    def process_run(self, run_id: str, *, project_id: str) -> None:
        run = self.store.get_run(run_id, project_id=project_id)
        if run.status is not VesselRunStatus.QUEUED:
            return
        try:
            run = self.store.set_phase(
                run_id,
                phase=VesselRunPhase.SOURCE_VALIDATION,
                project_id=project_id,
            )
            if run.cancel_requested:
                self.store.cancel_run(run_id, project_id=project_id)
                return
            manifest = self.resolver.resolve(run.sensor, run.source)
            for phase in (
                VesselRunPhase.PREPROCESSING,
                VesselRunPhase.INFERENCE,
            ):
                run = self.store.set_phase(run_id, phase=phase, project_id=project_id)
                if run.cancel_requested:
                    self.store.cancel_run(run_id, project_id=project_id)
                    return
            result = self.worker.infer(run_id, manifest)
            for phase in (VesselRunPhase.POSTPROCESSING, VesselRunPhase.PERSISTING):
                self.store.set_phase(run_id, phase=phase, project_id=project_id)
            self.store.complete_run(run_id, result, project_id=project_id)
        except CollectionResolutionError as exc:
            self.store.fail_run(
                run_id,
                VesselRunError(code=exc.code, message=exc.message, retryable=exc.retryable),
                project_id=project_id,
            )
        except Exception:  # noqa: BLE001 - controller is the sanitized failure boundary
            self.store.fail_run(
                run_id,
                VesselRunError(
                    code="INTERNAL_ERROR",
                    message="vessel detection failed",
                    retryable=False,
                ),
                project_id=project_id,
            )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)


class ProductionVesselController(RunController):
    """Lease and reconcile private GPU jobs without blocking the public API.

    The vessel tool family on the tool-run engine (``tools/runs/controller.py``).
    """

    label = "vessel"
    component = "vessel-detection"
    heartbeat_error = VesselLeaseHeartbeatError
    resolution_errors = (CollectionResolutionError,)
    persisting_phase = VesselRunPhase.PERSISTING

    def __init__(
        self,
        store: VesselDetectionStore,
        resolver: CollectionProductResolver,
        jobs: VesselJobsClient,
        *,
        worker_id: str,
        enabled_sensors: tuple[VesselSensor, ...],
        lease_seconds: int = 300,
        max_attempts: int = 3,
        error_reporter=None,
    ) -> None:
        super().__init__(
            store,
            jobs,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            max_attempts=max_attempts,
            error_reporter=error_reporter,
        )
        self.resolver = resolver
        self.enabled_sensors = enabled_sensors

    def claim_scope(self):
        return {"enabled_sensors": self.enabled_sensors}

    def resolve(self, lease: LeasedVesselRun) -> WorkerManifest:
        return self.resolver.resolve(lease.run.sensor, lease.run.source)

    def check_submission(self, lease: LeasedVesselRun) -> None:
        self.jobs.validate_job_profile(
            lease.platform_job_name,
            lease.run.sensor,
            lease.run.id,
            lease.platform_input_sha256,
        )

    def validate_result(
        self,
        lease: LeasedVesselRun,
        result: VesselDetectionResult,
        manifest: WorkerManifest,
    ) -> None:
        expected: VesselExpectedProfile = self.jobs.expected_profile(lease.run.sensor)
        if result.run_id != lease.run.id or result.sensor is not lease.run.sensor:
            raise VesselJobsError(
                "worker result identity does not match the leased run", retryable=False
            )
        if (
            result.source.collection != lease.run.source.collection
            or result.source.record_id != lease.run.source.record_id
        ):
            raise VesselJobsError(
                "worker result source does not match the leased run", retryable=False
            )
        authoritative_source = (
            manifest.source.collection,
            manifest.source.record_id,
            manifest.product_type,
            manifest.canonical_product_name,
            manifest.inventory_sha256,
            manifest.tree_sha256,
        )
        result_source = (
            result.source.collection,
            result.source.record_id,
            result.source.product_type,
            result.source.canonical_product_name,
            result.source.inventory_sha256,
            result.source.tree_sha256,
        )
        if result_source != authoritative_source:
            raise VesselJobsError(
                "worker result source provenance does not match the authoritative product",
                retryable=False,
            )
        result_profile = (
            result.provenance.preprocessing_profile,
            result.provenance.model,
            result.provenance.model_revision,
            result.provenance.checkpoint_sha256,
            result.provenance.worker_image,
        )
        expected_profile = (
            expected.preprocessing_profile,
            expected.model,
            expected.model_revision,
            expected.checkpoint_sha256,
            expected.worker_image,
        )
        if result_profile != expected_profile:
            fields = (
                "preprocessing_profile",
                "model",
                "model_revision",
                "checkpoint_sha256",
                "worker_image",
            )
            mismatched = ", ".join(
                field
                for field, actual, wanted in zip(
                    fields, result_profile, expected_profile, strict=True
                )
                if actual != wanted
            )
            raise VesselJobsError(
                "worker result provenance does not match the configured worker profile: "
                + mismatched,
                retryable=False,
            )
        if result.total != len(result.detections):
            raise VesselJobsError("worker result total is inconsistent", retryable=False)
        ids = [candidate.id for candidate in result.detections]
        if len(ids) != len(set(ids)):
            raise VesselJobsError("worker result contains duplicate candidate IDs", retryable=False)

    def error(self, code: str, message: str, *, retryable: bool) -> VesselRunError:
        return VesselRunError(code=code, message=message, retryable=retryable)

    def resolution_failure(self, exc: CollectionResolutionError) -> tuple[str, str, bool]:
        return exc.code, exc.message, exc.retryable

    def cleanup_intent(self, lease: LeasedVesselRun) -> InputCleanupIntent:
        return InputCleanupIntent(
            run_id=lease.run.id,
            project_id=lease.project_id,
            job_name=lease.platform_job_name,
            input_sha256=lease.platform_input_sha256,
        )

    def runtime_failure(self) -> Exception:
        return VesselJobsError("vessel model runtime failed", retryable=True)


__all__ = [
    "ProductionVesselController",
    "VesselDetectionController",
    "VesselLeaseHeartbeatError",
]
