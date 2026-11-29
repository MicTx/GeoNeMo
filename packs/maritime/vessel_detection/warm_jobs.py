# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocate one S2 GPU job at controller startup and queue bounded durable attempts."""

from __future__ import annotations

import fcntl
import hashlib
import shutil
import time
import uuid
from contextlib import contextmanager
from functools import wraps

from pydantic import ValidationError

from geonemo.packs.maritime.client.vessel_detection import VesselDetectionResult, VesselSensor
from geonemo.tools.gpu_jobs import GpuJobError, GpuJobReconcileError, GpuJobUnavailableError

from .input_cleanup import remove_staged_product
from .jobs import (
    SdkNeMoPlatformVesselJobsClient,
    VesselJob,
    VesselJobProfileChangedError,
    VesselJobsBusyError,
    VesselJobsError,
)
from .runtime_contract import RuntimeContractError
from .runtime_s2_queue import (
    HEARTBEAT_MAX_AGE,
    QUEUE_CAPACITY,
    TERMINAL_STATUSES,
    S2ControllerPulse,
    S2PoolConfig,
    S2PoolReady,
    S2QueuedRequest,
    S2RequestStatus,
    atomic_model,
    read_model,
    safe_child,
)


def _queue_boundary(method):
    """Keep private protocol/storage failures inside the typed Jobs boundary."""

    @wraps(method)
    def guarded(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except (RuntimeContractError, ValidationError) as exc:
            raise VesselJobsError(
                "initialized S2 queue record is invalid", retryable=False
            ) from exc
        except OSError as exc:
            raise VesselJobsError("initialized S2 queue storage is unavailable") from exc

    return guarded


class InitializedS2JobsClient:
    """S1 uses ordinary jobs; S2 attempts share a private initialized GPU job."""

    def __init__(self, base: SdkNeMoPlatformVesselJobsClient, *, startup_seconds=300):
        self.base = base
        self.profile = base.profiles[VesselSensor.SENTINEL_2]
        self.startup_seconds = startup_seconds
        self.registry = base.staging_root / "warm-s2"
        self.registry.mkdir(parents=True, exist_ok=True)

    def expected_profile(self, sensor):
        return self.base.expected_profile(sensor)

    def prepare_input_cleanup(self, intent):
        self.base.prepare_input_cleanup(intent)

    def pending_input_cleanups(self):
        return self.base.pending_input_cleanups()

    @_queue_boundary
    def cleanup_input(self, intent):
        with self._locked():
            request = self._reference(intent.job_name)
            if request is None:
                return self.base.cleanup_input(intent)
            record = self._status(request)
            if (
                record is None
                or record.status != "completed"
                or request.input_sha256 != intent.input_sha256
            ):
                raise VesselJobsError("input cleanup requires the exact completed S2 request")
            remove_staged_product(
                self.base.staging_root,
                ("jobs", self.base.workspace, request.pool.job_name, "requests", request.job_name),
                input_sha256=intent.input_sha256,
            )
            self.base.input_cleanup.acknowledge(intent)

    @_queue_boundary
    def validate_job_profile(self, name, sensor, run_id, input_sha256):
        request = self._reference(name)
        if request is None:
            return self.base.validate_job_profile(name, sensor, run_id, input_sha256)
        if (
            sensor is not VesselSensor.SENTINEL_2
            or not name.startswith(f"geonemo-vsl-s2-{uuid.UUID(run_id).hex}-")
            or request.input_sha256 != input_sha256
        ):
            raise VesselJobsError("S2 submitted request identity changed", retryable=False)
        if request.pool.worker_image != self.profile.image:
            raise VesselJobProfileChangedError(
                "submitted worker image was replaced by deployment; retry on the current profile"
            )

    @contextmanager
    def _locked(self):
        path = safe_child(self.registry, "controller.lock")
        with path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _pool_root(self, pool):
        return self.base.staging_root / "jobs" / self.base.workspace / pool.job_name

    def _platform_status(self, pool):
        try:
            record = self.base.jobs.get(pool.job_name)
        except GpuJobUnavailableError as exc:
            raise VesselJobsError(str(exc)) from exc
        except GpuJobError as exc:
            raise VesselJobsError("initialized S2 worker status is unavailable") from exc
        if record is None:
            return "missing"
        status = record.status
        if status not in {"created", "pending", "active", "cancelling"} | TERMINAL_STATUSES:
            raise VesselJobsError("initialized S2 worker returned an invalid Platform status")
        return status

    def _launch(self, pool):
        root = self._pool_root(pool)
        root.mkdir(parents=True, exist_ok=True)
        root.chmod(0o777)
        for name in ("queue", "requests"):
            folder = safe_child(root, name)
            folder.mkdir(exist_ok=True)
            folder.chmod(0o777)
        atomic_model(
            safe_child(root, "controller.json"),
            S2ControllerPulse(pool=pool, heartbeat_at=time.time()),
        )
        job = self.base.job_spec(
            pool.job_name,
            identity=pool.model_dump(mode="json"),
            step="initialized-s2",
            image=pool.worker_image,
            entrypoint=["python3", "-m", "geonemo_services.tools.vessel_detection.runtime_s2_pool"],
            config=pool.model_dump(mode="json"),
            profile=self.profile,
            # This is a resident executor, not a run with one model timeout. Worker
            # heartbeat, controller pulse and per-request watchdog enforce its lifetime
            # without resetting initialization.
            staleness_timeout_seconds=0,
        )
        try:
            record = self.base.jobs.submit(job)
        except GpuJobReconcileError as exc:
            # The existing job could not be read back: an outage, not a different input.
            raise VesselJobsError("initialized S2 GPU job could not be reconciled") from exc
        except GpuJobUnavailableError as exc:
            raise VesselJobsError(str(exc)) from exc
        except GpuJobError as exc:
            raise VesselJobsError("initialized S2 GPU job could not be submitted") from exc
        if not record.created and record.identity != dict(job.identity):
            raise VesselJobsError(
                "S2 pool job identity belongs to different input", retryable=False
            )

    def _ready(self, pool):
        root = self._pool_root(pool)
        if not root.exists():
            return False
        path = safe_child(root, "ready.json")
        if not path.exists():
            return False
        ready = read_model(path, S2PoolReady)
        if ready.pool != pool:
            raise VesselJobsError("S2 worker readiness generation changed", retryable=False)
        return -5 <= time.time() - ready.heartbeat_at <= HEARTBEAT_MAX_AGE

    def _ensure_pool(self):
        current = safe_child(self.registry, "current.json")
        pool = read_model(current, S2PoolConfig) if current.exists() else None
        if pool is not None:
            status = self._platform_status(pool)
            matches = (
                pool.worker_image == self.profile.image
                and pool.request_timeout_seconds == self.profile.timeout_seconds
            )
            if status not in TERMINAL_STATUSES | {"missing"}:
                root = self._pool_root(pool)
                if not root.exists():
                    if status != "cancelling":
                        self.base.cancel(pool.job_name)
                    return pool, False
                atomic_model(
                    safe_child(root, "controller.json"),
                    S2ControllerPulse(pool=pool, heartbeat_at=time.time()),
                )
                ready_path = safe_child(root, "ready.json")
                expired = (ready_path.exists() and not self._ready(pool)) or (
                    not ready_path.exists() and time.time() - pool.created_at > self.startup_seconds
                )
                if (not matches or expired) and status != "cancelling":
                    self.base.cancel(pool.job_name)
                return pool, matches and not expired and status != "cancelling" and self._ready(
                    pool
                )
            root = self._pool_root(pool)
            has_ready = root.exists() and safe_child(root, "ready.json").exists()
            if status == "missing" and not has_ready:
                # Reconcile a lost POST response/crash using the same immutable
                # job name. Never allocate another generation on an HTTP timeout.
                if matches and time.time() - pool.created_at <= self.startup_seconds:
                    self._launch(pool)
                    return pool, False
        generation = uuid.uuid4().hex
        pool = S2PoolConfig(
            generation=generation,
            job_name=f"geonemo-vsl-s2-{generation}-1",
            worker_image=self.profile.image,
            request_timeout_seconds=self.profile.timeout_seconds,
            created_at=time.time(),
        )
        # Persist identity before POST so startup can reconcile uncertainty.
        atomic_model(current, pool)
        self._launch(pool)
        return pool, False

    @_queue_boundary
    def maintain(self):
        """Keep readiness outside run leases; transient outages don't burn attempts."""
        with self._locked():
            _, ready = self._ensure_pool()
            return ready

    def initialize(self):
        deadline = time.monotonic() + self.startup_seconds
        while time.monotonic() < deadline:
            if self.maintain():
                return
            time.sleep(0.2)
        raise VesselJobsError("initialized S2 GPU worker did not become ready")

    def _reference_path(self, name):
        self.base._require_name(name)
        root = self.base.staging_root / "jobs" / self.base.workspace / name
        if not root.exists():
            return None
        return safe_child(root, "warm-request.json")

    def _reference(self, name):
        path = self._reference_path(name)
        if path is None or not path.exists():
            return None
        request = read_model(path, S2QueuedRequest)
        if request.job_name != name:
            raise VesselJobsError("S2 request attempt identity changed", retryable=False)
        return request

    def _attempt_root(self, request):
        return safe_child(self._pool_root(request.pool), "requests", request.job_name)

    def _publish(self, request):
        atomic_model(
            safe_child(self._pool_root(request.pool), "queue", request.job_name + ".json"), request
        )

    @_queue_boundary
    def submit(self, run_id, attempt, manifest):
        if manifest.sensor is not VesselSensor.SENTINEL_2:
            return self.base.submit(run_id, attempt, manifest)
        name = self.base.job_name(run_id, manifest.sensor, attempt)
        fingerprint = self.base.request_digest(run_id, manifest, self.profile)
        with self._locked():
            existing = self._reference(name)
            if existing is not None:
                if existing.input_sha256 != fingerprint:
                    raise VesselJobsError("S2 attempt belongs to different input", retryable=False)
                root = self._attempt_root(existing)
                if not safe_child(root, "status.json").exists():
                    marker = safe_child(
                        self._pool_root(existing.pool), "queue", existing.job_name + ".json"
                    )
                    if (
                        not marker.exists()
                        and len(list(marker.parent.glob("*.json"))) >= QUEUE_CAPACITY
                    ):
                        raise VesselJobsBusyError("initialized S2 queue is full")
                    self._publish(existing)
                return VesselJob(name, "pending", fingerprint)
            pool, ready = self._ensure_pool()
            if not ready:
                raise VesselJobsBusyError("initialized S2 worker is starting")
            queue = safe_child(self._pool_root(pool), "queue")
            if len(list(queue.glob("*.json"))) >= QUEUE_CAPACITY:
                raise VesselJobsBusyError("initialized S2 queue is full")
            request = S2QueuedRequest(
                pool=pool, job_name=name, input_sha256=fingerprint, submitted_at=time.time()
            )
            root = self._attempt_root(request)
            root.mkdir(exist_ok=True)
            root.chmod(0o777)
            input_path = safe_child(root, "input", "request.json")
            complete = (
                input_path.is_file()
                and hashlib.sha256(input_path.read_bytes()).hexdigest() == fingerprint
            )
            if not complete:
                # No reference/queue was published for this identity yet, so an
                # interrupted staging copy can be safely resumed before admission.
                digest, _ = self.base._stage(name, run_id, manifest, self.profile, job_root=root)
                if digest != fingerprint:
                    raise VesselJobsError("S2 staged input fingerprint changed", retryable=False)
            output = safe_child(root, "output")
            output.mkdir(exist_ok=True)
            output.chmod(0o777)
            reference_root = self.base.staging_root / "jobs" / self.base.workspace / name
            reference_root.mkdir(parents=True, exist_ok=True)
            atomic_model(safe_child(reference_root, "warm-request.json"), request)
            self._publish(request)
        return VesselJob(name, "pending", fingerprint)

    def _status(self, request):
        path = safe_child(self._attempt_root(request), "status.json")
        if not path.exists():
            return None
        result = read_model(path, S2RequestStatus)
        if result.request != request:
            raise VesselJobsError("S2 result generation or input identity changed", retryable=False)
        return result

    @_queue_boundary
    def get_status(self, name):
        request = self._reference(name)
        if request is None:
            return self.base.get_status(name)
        record = self._status(request)
        if record is not None and record.status in TERMINAL_STATUSES:
            return record.status
        status = self._platform_status(request.pool)
        if status in TERMINAL_STATUSES | {"missing"}:
            if safe_child(self._pool_root(request.pool), "drained").exists():
                return self._move_drained_request(request)
            return "failed"
        if not self._ready(request.pool):
            if status != "cancelling":
                self.base.cancel(request.pool.job_name)
            return "failed"
        if record is not None and record.started_at is not None:
            if time.time() - record.started_at > request.pool.request_timeout_seconds:
                self.base.cancel(request.pool.job_name)
                return "failed"
        return record.status if record is not None else "pending"

    def _move_drained_request(self, request):
        """Move unstarted input to a new generation without consuming a run attempt."""
        with self._locked():
            current = self._reference(request.job_name)
            if current != request:
                return "pending"
            pool, ready = self._ensure_pool()
            if pool == request.pool or not ready:
                return "pending"
            moved = request.model_copy(update={"pool": pool})
            source = safe_child(self._attempt_root(request), "input")
            target = self._attempt_root(moved)
            target.mkdir(exist_ok=True)
            target.chmod(0o777)
            destination = safe_child(target, "input")
            if not destination.exists():
                shutil.move(str(source), str(destination))
            safe_child(target, "output").mkdir(exist_ok=True)
            atomic_model(self._reference_path(request.job_name), moved)
            self._publish(moved)
            return "pending"

    @_queue_boundary
    def cancel(self, name):
        request = self._reference(name)
        if request is None:
            return self.base.cancel(name)
        status = self.get_status(name)
        if status in TERMINAL_STATUSES:
            return status
        atomic_model(safe_child(self._attempt_root(request), "cancel.json"), request)
        return "cancelling"

    @_queue_boundary
    def failure(self, name):
        request = self._reference(name)
        if request is None:
            return VesselJobsError("vessel model runtime failed", retryable=True)
        record = self._status(request) if request else None
        retryable = record.retryable if record is not None else True
        return VesselJobsError("initialized S2 request failed", retryable=retryable)

    @_queue_boundary
    def download_result(self, name):
        request = self._reference(name)
        if request is None:
            return self.base.download_result(name)
        record = self._status(request)
        if record is None or record.status != "completed":
            raise VesselJobsError("S2 request has no completed result")
        path = safe_child(self._attempt_root(request), "output", "result.json")
        return read_model(path, VesselDetectionResult, max_bytes=64 * 1024 * 1024)

    def close(self):
        # A controller restart reconnects to the same healthy worker. Its pulse
        # expires if the model is disabled or no controller returns.
        self.base.close()
