# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lease durable tool runs and reconcile their private GPU jobs (the generic engine).

A tool family subclasses ``RunController`` and supplies its hooks: how to resolve a run's
input, check a finished job's submission and result, and describe a run error. Runs carry
``id``, ``status``, ``cancel_requested`` and ``result_available``; the family's store keeps
them and its GPU jobs client runs them (``geonemo_services.gpu_jobs``).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar, Protocol

from geonemo.tools.gpu_jobs import GpuJobBusyError, GpuJobError, GpuJobProfileChangedError

logger = logging.getLogger(__name__)

TERMINAL_JOB_STATUSES = frozenset({"cancelled", "error", "failed", "completed"})


@dataclass(frozen=True)
class LeasedRun:
    """Private controller view of one durable run lease."""

    run: Any
    project_id: str
    attempt: int
    lease_owner: str
    lease_expires_at: datetime
    platform_job_name: str | None = None
    platform_input_sha256: str | None = None
    platform_status: str | None = None


class RunLeaseHeartbeatError(RuntimeError):
    """The controller can no longer prove ownership of its claimed run."""


class RunStore(Protocol):
    """The lease operations the engine needs from a family's run store."""

    def get_run(self, run_id: str, *, project_id: str) -> Any: ...

    def claim_run(self, *, worker_id: str, lease_seconds: int, max_attempts: int, **scope): ...

    def renew_lease(self, run_id: str, *, worker_id: str, lease_seconds: int) -> LeasedRun: ...

    def yield_lease(self, run_id: str, *, worker_id: str) -> Any: ...

    def defer_run(self, run_id: str, *, worker_id: str) -> Any: ...

    def attach_platform_job(
        self, run_id: str, *, worker_id: str, job_name: str, input_sha256: str
    ) -> LeasedRun: ...

    def set_platform_status(self, run_id: str, *, worker_id: str, status: str) -> LeasedRun: ...

    def retry_run(self, run_id: str, error: Any, *, worker_id: str) -> Any: ...

    def finalize_cancel(self, run_id: str, *, worker_id: str) -> Any: ...

    def set_phase(self, run_id: str, *, phase: Any, project_id: str) -> Any: ...

    def complete_run(self, run_id: str, result: Any, *, project_id: str) -> Any: ...

    def fail_run(self, run_id: str, error: Any, *, project_id: str) -> Any: ...


class RunController:
    """Lease and reconcile private GPU jobs without blocking the public API."""

    # The family's words in messages, thread names and error reports.
    label: ClassVar[str] = "tool"
    component: ClassVar[str] = "tool-runs"
    heartbeat_error: ClassVar[type[RunLeaseHeartbeatError]] = RunLeaseHeartbeatError
    # Exceptions that mean the run's input could not be resolved; see resolution_failure.
    resolution_errors: ClassVar[tuple[type[Exception], ...]] = ()
    # The phase a completed run enters while its result is persisted.
    persisting_phase: ClassVar[Any] = "persisting"

    def __init__(
        self,
        store: RunStore,
        jobs: Any,
        *,
        worker_id: str,
        lease_seconds: int = 300,
        max_attempts: int = 3,
        error_reporter=None,
    ) -> None:
        self.store = store
        self.jobs = jobs
        self.worker_id = worker_id
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.error_reporter = error_reporter

    # Family hooks.

    def claim_scope(self) -> dict[str, Any]:
        """Extra ``claim_run`` arguments, such as the run variants this worker serves."""
        return {}

    def resolve(self, lease: LeasedRun) -> Any:
        """The run's authoritative input, for submission and result checks."""
        raise NotImplementedError

    def check_submission(self, lease: LeasedRun) -> None:
        """Raise a GpuJobError unless the finished job ran what was submitted."""
        raise NotImplementedError

    def validate_result(self, lease: LeasedRun, result: Any, resolved: Any) -> None:
        """Raise a non-retryable GpuJobError unless ``result`` belongs to the run."""
        raise NotImplementedError

    def error(self, code: str, message: str, *, retryable: bool) -> Any:
        """The family's run error record."""
        raise NotImplementedError

    def resolution_failure(self, exc: Exception) -> tuple[str, str, bool]:
        """The code, message and retryability of an input resolution error."""
        raise NotImplementedError

    def cleanup_intent(self, lease: LeasedRun) -> Any:
        """The staged-input cleanup record for a completed run, if the jobs client keeps one."""
        return None

    # The engine.

    def _renew_lease(
        self,
        run_id: str,
        stop: threading.Event,
        errors: list[Exception],
    ) -> None:
        """Keep one claimed run fenced while external work is in progress."""

        while not stop.wait(max(0.05, self.lease_seconds / 3)):
            try:
                self.store.renew_lease(
                    run_id,
                    worker_id=self.worker_id,
                    lease_seconds=self.lease_seconds,
                )
            except Exception as exc:  # noqa: BLE001 - surfaced at the lease boundary
                errors.append(exc)
                return

    def _raise_heartbeat_error(self, errors: list[Exception]) -> None:
        if errors:
            raise self.heartbeat_error(
                f"{self.label} run lease heartbeat failed: {errors[-1]}"
            ) from errors[-1]

    def _stop_heartbeat(
        self,
        stop: threading.Event,
        heartbeat: threading.Thread,
        errors: list[Exception],
    ) -> None:
        """Fence terminal/yield writes behind a stopped, healthy renewer."""

        stop.set()
        heartbeat.join(timeout=2)
        if heartbeat.is_alive():
            raise self.heartbeat_error(f"{self.label} run lease heartbeat did not stop")
        self._raise_heartbeat_error(errors)

    def _error(self, code: str, message: str, *, retryable: bool):
        return self.error(code, message[:1000], retryable=retryable)

    def _cleanup_completed_inputs(self):
        pending = getattr(self.jobs, "pending_input_cleanups", None)
        if pending is None:
            return
        try:
            intents = pending()
        except Exception:
            logger.exception("Could not read staged input cleanup intents")
            return
        for intent in intents:
            try:
                run = self.store.get_run(str(intent.run_id), project_id=intent.project_id)
                if run.status == "succeeded" and run.result_available:
                    self.jobs.cleanup_input(intent)
            except Exception:
                # A cleanup error cannot turn an already committed success into
                # a failed inference. The durable intent remains for retry.
                logger.exception("Could not clean staged input for job %s", intent.job_name)

    def _prepare_input_cleanup(self, lease):
        prepare = getattr(self.jobs, "prepare_input_cleanup", None)
        if prepare is None:
            return
        try:
            prepare(self.cleanup_intent(lease))
        except Exception:
            logger.exception("Could not prepare staged input cleanup for %s", lease.run.id)

    def process_once(self) -> dict[str, int]:
        self._cleanup_completed_inputs()
        counts = {
            "claimed": 0,
            "submitted": 0,
            "completed": 0,
            "retried": 0,
            "failed": 0,
            "cancelled": 0,
        }
        maintain = getattr(self.jobs, "maintain", None)
        if maintain is not None:
            try:
                if not maintain():
                    return counts
            except GpuJobError as exc:
                if not exc.retryable:
                    raise
                # Readiness/outages are outside claimed run attempts. Existing
                # durable identities remain available for reconciliation later.
                return counts
        lease = self.store.claim_run(
            worker_id=self.worker_id,
            **self.claim_scope(),
            lease_seconds=self.lease_seconds,
            max_attempts=self.max_attempts,
        )
        if lease is None:
            return counts
        counts["claimed"] = 1
        stop_heartbeat = threading.Event()
        heartbeat_errors: list[Exception] = []
        heartbeat = threading.Thread(
            target=self._renew_lease,
            args=(lease.run.id, stop_heartbeat, heartbeat_errors),
            name=f"{self.label}-lease-{lease.run.id}",
            daemon=True,
        )
        heartbeat.start()
        try:
            if lease.run.cancel_requested:
                if lease.platform_job_name:
                    status = self.jobs.cancel(lease.platform_job_name)
                    self._raise_heartbeat_error(heartbeat_errors)
                    if status not in TERMINAL_JOB_STATUSES:
                        self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
                        self.store.yield_lease(lease.run.id, worker_id=self.worker_id)
                        return counts
                self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
                self.store.finalize_cancel(lease.run.id, worker_id=self.worker_id)
                counts["cancelled"] = 1
                return counts

            if lease.platform_job_name is None:
                manifest = self.resolve(lease)
                self._raise_heartbeat_error(heartbeat_errors)
                job = self.jobs.submit(lease.run.id, lease.attempt, manifest)
                self._raise_heartbeat_error(heartbeat_errors)
                lease = self.store.attach_platform_job(
                    lease.run.id,
                    worker_id=self.worker_id,
                    job_name=job.name,
                    input_sha256=job.input_sha256,
                )
                counts["submitted"] = 1

            status = self.jobs.get_status(lease.platform_job_name)
            self._raise_heartbeat_error(heartbeat_errors)
            lease = self.store.set_platform_status(
                lease.run.id, worker_id=self.worker_id, status=status
            )
            if status not in TERMINAL_JOB_STATUSES:
                self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
                self.store.yield_lease(lease.run.id, worker_id=self.worker_id)
                return counts
            if status == "completed":
                self.check_submission(lease)
                self._raise_heartbeat_error(heartbeat_errors)
                result = self.jobs.download_result(lease.platform_job_name)
                self._raise_heartbeat_error(heartbeat_errors)
                authoritative = self.resolve(lease)
                self._raise_heartbeat_error(heartbeat_errors)
                self.validate_result(lease, result, authoritative)
                self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
                self._prepare_input_cleanup(lease)
                self.store.set_phase(
                    lease.run.id, phase=self.persisting_phase, project_id=lease.project_id
                )
                self.store.complete_run(lease.run.id, result, project_id=lease.project_id)
                counts["completed"] = 1
                self._cleanup_completed_inputs()
                return counts
            if status == "cancelled":
                self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
                self.store.finalize_cancel(lease.run.id, worker_id=self.worker_id)
                counts["cancelled"] = 1
                return counts
            failure = getattr(self.jobs, "failure", None)
            if failure is not None:
                raise failure(lease.platform_job_name)
            raise self.runtime_failure()
        except GpuJobBusyError:
            self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
            self.store.defer_run(lease.run.id, worker_id=self.worker_id)
        except self.resolution_errors as exc:
            self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
            code, message, retryable = self.resolution_failure(exc)
            self.store.fail_run(
                lease.run.id,
                self._error(code, message, retryable=retryable),
                project_id=lease.project_id,
            )
            counts["failed"] = 1
        except GpuJobError as exc:
            self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
            error = self._error(
                "WORKER_PROFILE_CHANGED"
                if isinstance(exc, GpuJobProfileChangedError)
                else "MODEL_RUNTIME_FAILED"
                if exc.retryable
                else "RESULT_VALIDATION_FAILED",
                str(exc),
                retryable=exc.retryable,
            )
            if exc.retryable and lease.attempt < self.max_attempts:
                self.store.retry_run(lease.run.id, error, worker_id=self.worker_id)
                counts["retried"] = 1
            else:
                self.store.fail_run(lease.run.id, error, project_id=lease.project_id)
                counts["failed"] = 1
        except RunLeaseHeartbeatError:
            raise
        except Exception as exc:  # noqa: BLE001 - sanitized durable controller boundary
            if self.error_reporter is not None:
                self.error_reporter.capture(
                    exc, component=self.component, operation="controller:advance"
                )
            self._stop_heartbeat(stop_heartbeat, heartbeat, heartbeat_errors)
            self.store.fail_run(
                lease.run.id,
                self._error("INTERNAL_ERROR", f"{self.label} controller failed", retryable=False),
                project_id=lease.project_id,
            )
            counts["failed"] = 1
        finally:
            stop_heartbeat.set()
            heartbeat.join(timeout=2)
        return counts

    def runtime_failure(self) -> Exception:
        """The error for a job that failed without a family-specific explanation."""
        return GpuJobError(f"{self.label} model runtime failed", retryable=True)

    def run_forever(self, *, poll_seconds: float) -> None:
        import time

        while True:
            self.process_once()
            time.sleep(poll_seconds)


__all__ = [
    "LeasedRun",
    "RunController",
    "RunLeaseHeartbeatError",
    "RunStore",
    "TERMINAL_JOB_STATUSES",
]
