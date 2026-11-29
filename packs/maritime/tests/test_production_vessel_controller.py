# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections import deque
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionResult,
    VesselDetectionRun,
    VesselRunError,
    VesselRunPhase,
    VesselRunStatus,
    VesselSensor,
)
from geonemo.packs.maritime.vessel_detection.controller import (
    ProductionVesselController,
    VesselLeaseHeartbeatError,
)
from geonemo.packs.maritime.vessel_detection.input_cleanup import InputCleanupQueue
from geonemo.packs.maritime.vessel_detection.jobs import (
    VesselExpectedProfile,
    VesselJob,
    VesselJobProfileChangedError,
    VesselJobsBusyError,
    VesselJobsError,
)
from geonemo.packs.maritime.vessel_detection.models import LeasedVesselRun
from geonemo.packs.maritime.vessel_detection.postgres_store import PostgresVesselDetectionStore
from geonemo.packs.maritime.vessel_detection.worker import DeterministicVesselWorker
from geonemo.packs.sentinel.resolver import StaticCollectionResolver

RUN_ID = "12345678-1234-1234-1234-123456789abc"
PROJECT_ID = "test-project"
WORKER_ID = "vessel-controller-test"
NOW = datetime(2026, 9, 15, tzinfo=UTC)


class FakeResolver:
    def __init__(self, *, delay_seconds: float = 0) -> None:
        self.calls = 0
        self.delay_seconds = delay_seconds
        self._resolver = StaticCollectionResolver()

    def resolve(self, sensor, source):
        self.calls += 1
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        return self._resolver.resolve(sensor, source)


class FakeJobs:
    def __init__(self, submission_statuses: list[list[str]] | None = None) -> None:
        self.submission_statuses = deque(submission_statuses or [])
        self.statuses: dict[str, deque[str]] = {}
        self.results: dict[str, VesselDetectionResult] = {}
        self.submissions: list[tuple[str, int]] = []
        self.status_checks: list[str] = []
        self.downloads: list[str] = []
        self.cancellations: list[str] = []
        self.expected_profiles: dict[VesselSensor, VesselExpectedProfile] = {}
        self.submitted_profiles: dict[str, VesselExpectedProfile] = {}

    @staticmethod
    def _expected(result: VesselDetectionResult) -> VesselExpectedProfile:
        provenance = result.provenance
        return VesselExpectedProfile(
            preprocessing_profile=provenance.preprocessing_profile,
            model=provenance.model,
            model_revision=provenance.model_revision,
            checkpoint_sha256=provenance.checkpoint_sha256,
            worker_image=provenance.worker_image,
        )

    def expected_profile(self, sensor):
        return self.expected_profiles[sensor]

    def validate_job_profile(self, name, sensor, run_id, input_sha256):
        if self.submitted_profiles[name] != self.expected_profiles[sensor]:
            raise VesselJobProfileChangedError("submitted worker image was replaced by deployment")

    def submit(self, run_id, attempt, manifest):
        name = f"platform-vessel-job-{attempt}"
        self.submissions.append((run_id, attempt))
        self.statuses[name] = deque(self.submission_statuses.popleft())
        self.results[name] = DeterministicVesselWorker().infer(run_id, manifest)
        if manifest.sensor in self.expected_profiles:
            profile = self.expected_profiles[manifest.sensor]
            provenance = self.results[name].provenance.model_copy(
                update={
                    "preprocessing_profile": profile.preprocessing_profile,
                    "model": profile.model,
                    "model_revision": profile.model_revision,
                    "checkpoint_sha256": profile.checkpoint_sha256,
                    "worker_image": profile.worker_image,
                }
            )
            self.results[name] = self.results[name].model_copy(update={"provenance": provenance})
        self.expected_profiles[manifest.sensor] = self._expected(self.results[name])
        self.submitted_profiles[name] = self.expected_profiles[manifest.sensor]
        return VesselJob(name=name, status="created", input_sha256=str(attempt) * 64)

    def get_status(self, name):
        self.status_checks.append(name)
        statuses = self.statuses[name]
        status = statuses.popleft()
        if not statuses:
            statuses.append(status)
        return status

    def cancel(self, name):
        self.cancellations.append(name)
        return "cancelled"

    def download_result(self, name):
        self.downloads.append(name)
        return self.results[name]

    def register_existing(
        self, name: str, status: str, result: VesselDetectionResult | None = None
    ) -> None:
        self.statuses[name] = deque([status])
        if result is not None:
            self.results[name] = result
            self.expected_profiles[result.sensor] = self._expected(result)
            self.submitted_profiles[name] = self.expected_profiles[result.sensor]


class FakeStore:
    def __init__(
        self,
        *,
        platform_job_name: str | None = None,
        attempt: int = 0,
        cancel_requested: bool = False,
        renew_error: Exception | None = None,
    ) -> None:
        self.run = VesselDetectionRun(
            id=RUN_ID,
            sensor=VesselSensor.SENTINEL_2,
            source=CollectionRecordRef(collection="imagery", record_id="dev-s2-product"),
            status=(
                VesselRunStatus.RUNNING if platform_job_name is not None else VesselRunStatus.QUEUED
            ),
            phase=(
                VesselRunPhase.INFERENCE if platform_job_name is not None else VesselRunPhase.QUEUED
            ),
            cancel_requested=cancel_requested,
            created_at=NOW,
            started_at=NOW if platform_job_name is not None else None,
        )
        self.attempt = attempt
        self.platform_job_name = platform_job_name
        self.platform_input_sha256 = "a" * 64 if platform_job_name else None
        self.platform_status = "active" if platform_job_name else None
        self.lease_available = True
        self.events: list[str] = []
        self.completed_result: VesselDetectionResult | None = None
        self.renew_error = renew_error
        self.renewals = 0

    def _lease(self) -> LeasedVesselRun:
        return LeasedVesselRun(
            run=self.run,
            project_id=PROJECT_ID,
            attempt=self.attempt,
            lease_owner=WORKER_ID,
            lease_expires_at=NOW + timedelta(minutes=5),
            platform_job_name=self.platform_job_name,
            platform_input_sha256=self.platform_input_sha256,
            platform_status=self.platform_status,
        )

    def claim_run(self, **kwargs):
        assert kwargs["worker_id"] == WORKER_ID
        if not self.lease_available or self.run.status in {
            VesselRunStatus.SUCCEEDED,
            VesselRunStatus.FAILED,
            VesselRunStatus.CANCELLED,
        }:
            return None
        self.lease_available = False
        if self.platform_job_name is None:
            self.attempt += 1
        self.run = self.run.model_copy(
            update={
                "status": VesselRunStatus.VALIDATING,
                "phase": VesselRunPhase.SOURCE_VALIDATION,
                "started_at": self.run.started_at or NOW,
            }
        )
        self.events.append("claimed")
        return self._lease()

    def attach_platform_job(self, run_id, *, worker_id, job_name, input_sha256):
        assert run_id == RUN_ID and worker_id == WORKER_ID
        self.platform_job_name = job_name
        self.platform_input_sha256 = input_sha256
        self.platform_status = "created"
        self.run = self.run.model_copy(
            update={
                "status": VesselRunStatus.RUNNING,
                "phase": VesselRunPhase.INFERENCE,
            }
        )
        self.events.append("attached")
        return self._lease()

    def renew_lease(self, run_id, *, worker_id, lease_seconds):
        assert run_id == RUN_ID and worker_id == WORKER_ID
        assert lease_seconds > 0
        self.renewals += 1
        self.events.append("renewed")
        if self.renew_error is not None:
            raise self.renew_error
        return self._lease()

    def set_platform_status(self, run_id, *, worker_id, status):
        assert run_id == RUN_ID and worker_id == WORKER_ID
        self.platform_status = status
        self.events.append(f"status:{status}")
        return self._lease()

    def yield_lease(self, run_id, *, worker_id):
        assert run_id == RUN_ID and worker_id == WORKER_ID
        self.lease_available = True
        self.events.append("yielded")
        return self.run

    def defer_run(self, run_id, *, worker_id):
        assert run_id == RUN_ID and worker_id == WORKER_ID
        assert self.platform_job_name is None
        self.attempt -= 1
        self.lease_available = True
        self.run = self.run.model_copy(
            update={
                "status": VesselRunStatus.QUEUED,
                "phase": VesselRunPhase.QUEUED,
            }
        )
        self.events.append("deferred")
        return self.run

    def set_phase(self, run_id, *, phase, project_id):
        assert run_id == RUN_ID and project_id == PROJECT_ID
        self.run = self.run.model_copy(update={"phase": phase})
        self.events.append(f"phase:{phase.value}")
        return self.run

    def complete_run(self, run_id, result, *, project_id):
        assert run_id == RUN_ID and project_id == PROJECT_ID
        self.completed_result = result
        self.run = self.run.model_copy(
            update={
                "status": VesselRunStatus.SUCCEEDED,
                "phase": VesselRunPhase.COMPLETE,
                "completed_at": result.completed_at,
                "result_available": True,
            }
        )
        self.events.append("completed")
        return self.run

    def retry_run(self, run_id, error, *, worker_id):
        assert run_id == RUN_ID and worker_id == WORKER_ID
        self.platform_job_name = None
        self.platform_input_sha256 = None
        self.platform_status = None
        self.lease_available = True
        self.run = self.run.model_copy(
            update={
                "status": VesselRunStatus.QUEUED,
                "phase": VesselRunPhase.QUEUED,
                "error": error,
            }
        )
        self.events.append("retried")
        return self.run

    def fail_run(self, run_id, error, *, project_id):
        assert run_id == RUN_ID and project_id == PROJECT_ID
        self.run = self.run.model_copy(
            update={
                "status": VesselRunStatus.FAILED,
                "phase": VesselRunPhase.COMPLETE,
                "completed_at": NOW,
                "error": error,
            }
        )
        self.events.append("failed")
        return self.run

    def finalize_cancel(self, run_id, *, worker_id):
        assert run_id == RUN_ID and worker_id == WORKER_ID
        self.run = self.run.model_copy(
            update={
                "status": VesselRunStatus.CANCELLED,
                "phase": VesselRunPhase.COMPLETE,
                "completed_at": NOW,
            }
        )
        self.events.append("cancelled")
        return self.run


def controller(store: FakeStore, resolver: FakeResolver, jobs: FakeJobs, **kwargs):
    return ProductionVesselController(
        store,
        resolver,
        jobs,
        worker_id=WORKER_ID,
        enabled_sensors=(VesselSensor.SENTINEL_2,),
        lease_seconds=30,
        **kwargs,
    )


def test_submit_then_yield_and_reconcile_without_duplicate_job() -> None:
    store = FakeStore()
    resolver = FakeResolver()
    jobs = FakeJobs([["active", "active"]])
    subject = controller(store, resolver, jobs)

    first = subject.process_once()
    second = subject.process_once()

    assert first == {
        "claimed": 1,
        "submitted": 1,
        "completed": 0,
        "retried": 0,
        "failed": 0,
        "cancelled": 0,
    }
    assert second["claimed"] == 1 and second["submitted"] == 0
    assert jobs.submissions == [(RUN_ID, 1)]
    assert resolver.calls == 1
    assert store.events.count("yielded") == 2


def test_warm_worker_not_ready_does_not_claim_or_spend_a_model_attempt():
    store = FakeStore()
    jobs = FakeJobs()
    jobs.maintain = lambda: False
    counts = controller(store, FakeResolver(), jobs).process_once()
    assert counts["claimed"] == 0
    assert store.attempt == 0 and store.events == []


def test_warm_platform_transient_outage_preserves_queued_run():
    store = FakeStore()
    jobs = FakeJobs()

    def unavailable():
        raise VesselJobsError("temporary Platform outage")

    jobs.maintain = unavailable
    assert controller(store, FakeResolver(), jobs).process_once()["claimed"] == 0
    assert store.attempt == 0 and store.events == []


def test_queue_backpressure_defers_without_burning_model_retries():
    store = FakeStore()
    jobs = FakeJobs()

    def full(*args):
        raise VesselJobsBusyError("queue is full")

    jobs.submit = full
    subject = controller(store, FakeResolver(), jobs)
    for _ in range(5):
        counts = subject.process_once()
        assert counts["failed"] == counts["retried"] == counts["submitted"] == 0
        assert store.attempt == 0
        assert store.run.status is VesselRunStatus.QUEUED
    assert store.events.count("deferred") == 5


def test_nonretryable_worker_input_failure_is_not_retried():
    store = FakeStore()
    jobs = FakeJobs([["error"]])
    jobs.failure = lambda _: VesselJobsError("invalid source input", retryable=False)
    counts = controller(store, FakeResolver(), jobs).process_once()
    assert counts["failed"] == 1 and counts["retried"] == 0
    assert store.run.error.retryable is False


def test_completed_job_result_is_validated_and_persisted() -> None:
    store = FakeStore()
    resolver = FakeResolver()
    jobs = FakeJobs([["completed"]])

    counts = controller(store, resolver, jobs).process_once()

    assert counts["completed"] == 1
    assert store.run.status is VesselRunStatus.SUCCEEDED
    assert store.run.result_available is True
    assert store.completed_result is jobs.results["platform-vessel-job-1"]
    assert store.events[-2:] == ["phase:persisting", "completed"]
    assert jobs.downloads == ["platform-vessel-job-1"]


def cleanup_subject(tmp_path):
    name = "geonemo-vsl-s2-" + RUN_ID.replace("-", "") + "-1"
    store = FakeStore(platform_job_name=name, attempt=1)
    jobs = FakeJobs()
    resolver = FakeResolver()
    result = DeterministicVesselWorker().infer(
        RUN_ID, resolver.resolve(store.run.sensor, store.run.source)
    )
    jobs.register_existing(name, "completed", result)
    queue = InputCleanupQueue(tmp_path)
    jobs.prepare_input_cleanup = queue.prepare
    jobs.pending_input_cleanups = queue.pending
    cleaned = []

    def get_run(run_id, *, project_id):
        assert run_id == RUN_ID and project_id == PROJECT_ID
        return store.run

    def cleanup(intent):
        assert store.run.status is VesselRunStatus.SUCCEEDED
        assert store.completed_result == result
        cleaned.append(intent.job_name)
        queue.acknowledge(intent)

    store.get_run = get_run
    jobs.cleanup_input = cleanup
    return controller(store, resolver, jobs), store, jobs, queue, cleaned


def test_input_cleanup_is_prepared_before_commit_and_runs_after_it(tmp_path):
    subject, store, jobs, queue, cleaned = cleanup_subject(tmp_path)
    commit = store.complete_run

    def checked_commit(*args, **kwargs):
        assert len(queue.pending()) == 1
        assert cleaned == []
        assert store.run.status is not VesselRunStatus.SUCCEEDED
        return commit(*args, **kwargs)

    store.complete_run = checked_commit
    assert subject.process_once()["completed"] == 1
    assert cleaned == [store.platform_job_name]
    assert queue.pending() == []


@pytest.mark.parametrize("max_attempts, outcome", [(3, "retried"), (1, "failed")])
def test_replaced_worker_never_prepares_input_cleanup(tmp_path, max_attempts, outcome):
    subject, store, jobs, queue, cleaned = cleanup_subject(tmp_path)
    subject.max_attempts = max_attempts
    jobs.expected_profiles[VesselSensor.SENTINEL_2] = replace(
        jobs.expected_profiles[VesselSensor.SENTINEL_2],
        worker_image="registry.invalid/current@sha256:" + "a" * 64,
    )

    assert subject.process_once()[outcome] == 1
    assert store.completed_result is None
    assert store.run.error.code == "WORKER_PROFILE_CHANGED"
    assert jobs.downloads == []
    assert queue.pending() == []
    assert cleaned == []


def test_cleanup_failure_is_retried_after_restart_without_failing_inference(tmp_path):
    subject, store, jobs, queue, cleaned = cleanup_subject(tmp_path)
    cleanup = jobs.cleanup_input

    def unavailable(intent):
        raise PermissionError("temporarily unavailable")

    jobs.cleanup_input = unavailable
    counts = subject.process_once()
    assert counts["completed"] == 1 and counts["failed"] == 0
    assert store.run.status is VesselRunStatus.SUCCEEDED
    assert cleaned == []
    assert len(InputCleanupQueue(tmp_path).pending()) == 1
    jobs.cleanup_input = cleanup
    jobs.pending_input_cleanups = InputCleanupQueue(tmp_path).pending
    restarted = controller(store, FakeResolver(), jobs)
    jobs.maintain = lambda: False  # Cleanup works even while the GPU worker restarts.
    assert restarted.process_once()["claimed"] == 0
    assert cleaned == [store.platform_job_name]
    assert queue.pending() == []


def test_crash_before_result_commit_retains_inputs_until_success_is_verified(tmp_path):
    subject, store, jobs, queue, cleaned = cleanup_subject(tmp_path)
    commit = store.complete_run

    def crash(*args, **kwargs):
        raise KeyboardInterrupt("controller crashed before commit")

    store.complete_run = crash
    with pytest.raises(KeyboardInterrupt):
        subject.process_once()
    assert len(queue.pending()) == 1
    assert cleaned == []
    restarted = controller(store, FakeResolver(), jobs)
    assert restarted.process_once()["claimed"] == 0
    assert cleaned == []
    commit(RUN_ID, jobs.results[store.platform_job_name], project_id=PROJECT_ID)
    restarted.process_once()
    assert cleaned == [store.platform_job_name]


def test_result_validation_failure_never_prepares_input_cleanup(tmp_path):
    subject, store, jobs, queue, cleaned = cleanup_subject(tmp_path)
    name = store.platform_job_name
    jobs.results[name] = jobs.results[name].model_copy(update={"run_id": "wrong-run"})
    assert subject.process_once()["failed"] == 1
    assert cleaned == []
    assert queue.pending() == []


def test_cleanup_intent_write_failure_preserves_success_and_reports_error(tmp_path, caplog):
    subject, store, jobs, queue, cleaned = cleanup_subject(tmp_path)

    def unavailable(intent):
        raise OSError("cleanup intent storage unavailable")

    jobs.prepare_input_cleanup = unavailable
    counts = subject.process_once()
    assert counts["completed"] == 1 and counts["failed"] == 0
    assert store.run.status is VesselRunStatus.SUCCEEDED
    assert cleaned == [] and queue.pending() == []
    assert "Could not prepare staged input cleanup" in caplog.text


def test_completed_job_with_mismatched_result_identity_fails_closed() -> None:
    store = FakeStore()
    resolver = FakeResolver()
    jobs = FakeJobs([["active", "completed"]])
    subject = controller(store, resolver, jobs)

    assert subject.process_once()["submitted"] == 1
    name = "platform-vessel-job-1"
    jobs.results[name] = jobs.results[name].model_copy(update={"run_id": "wrong-run"})
    counts = subject.process_once()

    assert counts["failed"] == 1 and counts["completed"] == 0
    assert store.completed_result is None
    assert store.run.status is VesselRunStatus.FAILED
    assert store.run.error is not None
    assert store.run.error.code == "RESULT_VALIDATION_FAILED"
    assert store.run.error.retryable is False


def test_retryable_job_failure_retries_then_exhausts_attempts() -> None:
    store = FakeStore()
    resolver = FakeResolver()
    jobs = FakeJobs([["failed"], ["failed"]])
    subject = controller(store, resolver, jobs, max_attempts=2)

    first = subject.process_once()
    second = subject.process_once()

    assert first["retried"] == 1 and first["failed"] == 0
    assert second["retried"] == 0 and second["failed"] == 1
    assert jobs.submissions == [(RUN_ID, 1), (RUN_ID, 2)]
    assert store.run.status is VesselRunStatus.FAILED
    assert store.run.error == VesselRunError(
        code="MODEL_RUNTIME_FAILED",
        message="vessel model runtime failed",
        retryable=True,
    )


def test_cancel_requested_run_cancels_existing_platform_job() -> None:
    name = "existing-platform-job"
    store = FakeStore(platform_job_name=name, attempt=1, cancel_requested=True)
    resolver = FakeResolver()
    jobs = FakeJobs()

    counts = controller(store, resolver, jobs).process_once()

    assert counts["cancelled"] == 1
    assert store.run.status is VesselRunStatus.CANCELLED
    assert jobs.cancellations == [name]
    assert jobs.submissions == []
    assert resolver.calls == 0


def test_recovered_existing_platform_job_is_reconciled_not_resubmitted() -> None:
    name = "existing-platform-job"
    store = FakeStore(platform_job_name=name, attempt=1)
    resolver = FakeResolver()
    jobs = FakeJobs()
    manifest = StaticCollectionResolver().resolve(store.run.sensor, store.run.source)
    result = DeterministicVesselWorker().infer(store.run.id, manifest)
    jobs.register_existing(name, "completed", result)

    counts = controller(store, resolver, jobs).process_once()

    assert counts["completed"] == 1
    assert jobs.status_checks == [name]
    assert jobs.downloads == [name]
    assert jobs.submissions == []
    assert resolver.calls == 1
    assert store.completed_result is result


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("canonical_product_name", "tampered-product"),
        ("product_type", "tampered-type"),
        ("inventory_sha256", "b" * 64),
        ("tree_sha256", "b" * 64),
    ],
)
def test_completed_job_rejects_tampered_authoritative_source_provenance(
    field: str, value: str
) -> None:
    store = FakeStore()
    jobs = FakeJobs([["active", "completed"]])
    subject = controller(store, FakeResolver(), jobs)

    assert subject.process_once()["submitted"] == 1
    name = "platform-vessel-job-1"
    source = jobs.results[name].source.model_copy(update={field: value})
    jobs.results[name] = jobs.results[name].model_copy(update={"source": source})

    counts = subject.process_once()

    assert counts["failed"] == 1
    assert store.completed_result is None
    assert store.run.error is not None
    assert store.run.error.code == "RESULT_VALIDATION_FAILED"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("preprocessing_profile", "tampered-preprocessing"),
        ("model", "tampered-model"),
        ("model_revision", "tampered-revision"),
        ("checkpoint_sha256", "b" * 64),
        ("worker_image", "registry.invalid/tampered@sha256:" + "b" * 64),
    ],
)
def test_completed_job_rejects_tampered_runtime_provenance(field: str, value: str) -> None:
    store = FakeStore()
    jobs = FakeJobs([["active", "completed"]])
    subject = controller(store, FakeResolver(), jobs)

    assert subject.process_once()["submitted"] == 1
    name = "platform-vessel-job-1"
    provenance = jobs.results[name].provenance.model_copy(update={field: value})
    jobs.results[name] = jobs.results[name].model_copy(update={"provenance": provenance})

    counts = subject.process_once()

    assert counts["failed"] == 1
    assert store.completed_result is None
    assert store.run.error is not None
    assert store.run.error.code == "RESULT_VALIDATION_FAILED"
    assert store.run.error.retryable is False
    assert store.run.error.message.endswith(": " + field)


def test_deployment_handover_retries_existing_job_without_publishing_old_result():
    store = FakeStore()
    jobs = FakeJobs([["active", "completed"], ["completed"]])
    first = controller(store, FakeResolver(), jobs)
    assert first.process_once()["submitted"] == 1
    old_result = jobs.results["platform-vessel-job-1"]
    jobs.expected_profiles[VesselSensor.SENTINEL_2] = replace(
        jobs.expected_profiles[VesselSensor.SENTINEL_2],
        worker_image="registry.invalid/current@sha256:" + "a" * 64,
    )
    replacement = controller(store, FakeResolver(), jobs)
    assert replacement.process_once()["retried"] == 1
    assert store.completed_result is None
    assert jobs.downloads == []
    assert store.run.error.code == "WORKER_PROFILE_CHANGED"
    assert store.run.error.retryable is True
    assert replacement.process_once()["completed"] == 1
    assert jobs.submissions == [(RUN_ID, 1), (RUN_ID, 2)]
    assert store.completed_result is not old_result
    assert store.completed_result.provenance.worker_image == (
        "registry.invalid/current@sha256:" + "a" * 64
    )


def test_repeated_deployment_handover_respects_attempt_limit():
    store = FakeStore()
    jobs = FakeJobs([["completed"]])

    def changed(*args):
        raise VesselJobProfileChangedError("submitted worker image was replaced by deployment")

    jobs.validate_job_profile = changed
    assert controller(store, FakeResolver(), jobs, max_attempts=1).process_once()["failed"] == 1
    assert store.completed_result is None
    assert store.run.error.code == "WORKER_PROFILE_CHANGED"


def test_lease_is_renewed_during_resolution_and_stopped_before_yield() -> None:
    store = FakeStore()
    resolver = FakeResolver(delay_seconds=0.12)
    jobs = FakeJobs([["active"]])
    subject = ProductionVesselController(
        store,
        resolver,
        jobs,
        worker_id=WORKER_ID,
        enabled_sensors=(VesselSensor.SENTINEL_2,),
        lease_seconds=0.15,
    )

    counts = subject.process_once()
    renewals_at_return = store.renewals
    time.sleep(0.08)

    assert counts["submitted"] == 1
    assert renewals_at_return >= 1
    assert store.renewals == renewals_at_return
    assert store.events.index("renewed") < store.events.index("yielded")


def test_lease_renewal_failure_aborts_before_submission_or_durable_mutation() -> None:
    store = FakeStore(renew_error=RuntimeError("lease ownership lost"))
    resolver = FakeResolver(delay_seconds=0.12)
    jobs = FakeJobs([["active"]])
    subject = ProductionVesselController(
        store,
        resolver,
        jobs,
        worker_id=WORKER_ID,
        enabled_sensors=(VesselSensor.SENTINEL_2,),
        lease_seconds=0.15,
    )

    with pytest.raises(VesselLeaseHeartbeatError, match="lease ownership lost"):
        subject.process_once()

    assert store.renewals == 1
    assert jobs.submissions == []
    assert store.events == ["claimed", "renewed"]


class FakeQueryResult:
    def __init__(self, row: dict[str, Any] | None) -> None:
        self.row = row

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, lease_row: dict[str, Any]) -> None:
        self.lease_row = lease_row
        self.calls: list[tuple[str, Any]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def execute(self, query, parameters=None):
        self.calls.append((query, parameters))
        if "SELECT id, project_id" in query:
            return FakeQueryResult({"id": RUN_ID, "project_id": PROJECT_ID})
        if "UPDATE geonemo_tools.vessel_runs SET status=" in query:
            return FakeQueryResult(self.lease_row)
        return FakeQueryResult(None)


def test_postgres_claim_query_recovers_cancel_requested_inflight_job() -> None:
    lease_row = {
        "id": RUN_ID,
        "project_id": PROJECT_ID,
        "private_project_id": PROJECT_ID,
        "sensor": "sentinel-2",
        "collection": "imagery",
        "record_id": "S2_TEST",
        "status": "validating",
        "phase": "source_validation",
        "cancel_requested": True,
        "result": None,
        "error": None,
        "created_at": NOW,
        "started_at": NOW,
        "completed_at": None,
        "attempt": 1,
        "lease_owner": WORKER_ID,
        "lease_expires_at": NOW + timedelta(seconds=30),
        "platform_job_name": "existing-platform-job",
        "platform_input_sha256": "a" * 64,
        "platform_status": "active",
    }
    connection = FakeConnection(lease_row)
    store = PostgresVesselDetectionStore("postgresql://unused")
    store._schema_ready = True
    store._connect = lambda: connection  # type: ignore[method-assign]

    lease = store.claim_run(
        worker_id=WORKER_ID,
        enabled_sensors=(VesselSensor.SENTINEL_2,),
        lease_seconds=30,
        max_attempts=3,
    )

    selection = next(query for query, _ in connection.calls if "SELECT id, project_id" in query)
    normalized = " ".join(selection.split())
    assert "cancel_requested=true" in normalized
    assert "platform_job_name IS NOT NULL" in normalized
    assert "status IN ('validating', 'running')" in normalized
    assert "status IN ('succeeded', 'failed', 'cancelled')" not in normalized
    assert lease is not None and lease.run.cancel_requested is True


def test_invalid_warm_worker_protocol_stops_controller_before_claiming():
    store = FakeStore()
    jobs = FakeJobs()

    def invalid():
        raise VesselJobsError("worker provenance changed", retryable=False)

    jobs.maintain = invalid
    with pytest.raises(VesselJobsError, match="provenance changed"):
        controller(store, FakeResolver(), jobs).process_once()
    assert store.attempt == 0 and store.events == []
