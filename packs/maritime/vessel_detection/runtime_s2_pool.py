# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resident, serial S2 worker inside one NeMo-allocated GPU job volume."""

from __future__ import annotations

import fcntl
import hashlib
import os
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

from pydantic import ValidationError

from .runtime_contract import RuntimeContractError, VesselWorkerInput, verified_assets
from .runtime_entrypoint import GPU_TOOL, MAX_REQUEST_BYTES, _request_path
from .runtime_profiles import S2
from .runtime_result import build_result
from .runtime_s2_queue import (
    CONTROLLER_MAX_AGE,
    HEARTBEAT_SECONDS,
    QUEUE_CAPACITY,
    QUEUE_POLL_SECONDS,
    TERMINAL_STATUSES,
    S2ControllerPulse,
    S2PoolConfig,
    S2PoolReady,
    S2QueuedRequest,
    S2RequestCancelled,
    S2RequestStatus,
    atomic_bytes,
    atomic_model,
    read_model,
    safe_child,
)


class S2WarmWorker:
    """Publish readiness only after model/decoder initialization and graph warmup."""

    def __init__(
        self, root: Path, pool: S2PoolConfig, *, initialize=None, infer=None, terminate=os._exit
    ):
        self.root = root
        self.pool = pool
        self._initialize = initialize
        self._infer = infer
        self._terminate = terminate
        self._gate = threading.Lock()
        self._active: S2QueuedRequest | None = None
        self._deadline: float | None = None
        self._stopped = threading.Event()
        self._heartbeat = None
        self._initialization_seconds = None

    def _paths(self, request):
        if request.pool != self.pool:
            raise RuntimeContractError("S2 request belongs to a different worker generation")
        return safe_child(self.root, "requests", request.job_name)

    def _status(self, request, status, *, retryable=True, started_at=None):
        path = safe_child(self._paths(request), "status.json")
        if path.exists():
            previous = read_model(path, S2RequestStatus)
            if previous.request != request:
                raise RuntimeContractError("S2 persisted status belongs to different input")
            started_at = started_at or previous.started_at
        record = S2RequestStatus(
            request=request,
            status=status,
            updated_at=time.time(),
            started_at=started_at,
            retryable=retryable,
        )
        atomic_model(path, record)

    def _check_cancel(self, request):
        path = safe_child(self._paths(request), "cancel.json")
        if path.exists():
            cancel = read_model(path, S2QueuedRequest)
            if cancel != request:
                raise RuntimeContractError("S2 cancellation generation or input changed")
            raise S2RequestCancelled("S2 request was cancelled")
        if self._deadline is not None and time.monotonic() > self._deadline:
            raise TimeoutError("S2 request exceeded its reviewed timeout")

    def _queue(self):
        files = list(safe_child(self.root, "queue").glob("*.json"))
        if len(files) > QUEUE_CAPACITY:
            raise RuntimeContractError("S2 queue exceeds its admission bound")
        requests = []
        for path in files:
            request = read_model(path, S2QueuedRequest)
            if path.name != request.job_name + ".json" or request.pool != self.pool:
                raise RuntimeContractError("S2 queue identity or generation changed")
            requests.append(request)
        return sorted(requests, key=lambda item: (item.submitted_at, item.job_name))

    def _consume(self, request):
        safe_child(self.root, "queue", request.job_name + ".json").unlink(missing_ok=True)

    def _reconcile(self, request):
        """Recover terminal publication and interrupted attempts without recomputation."""
        path = safe_child(self._paths(request), "status.json")
        if not path.exists():
            return False
        record = read_model(path, S2RequestStatus)
        if record.request != request:
            raise RuntimeContractError("S2 persisted status belongs to different input")
        if record.status in TERMINAL_STATUSES:
            self._consume(request)
            return True
        if record.status == "active" and request != self._active:
            # A prior process died mid-call. Let the durable controller create a
            # fresh attempt rather than rerun an unfenced partially written one.
            self._status(request, "failed")
            self._consume(request)
            return True
        return False

    def _publish_ready(self):
        atomic_model(
            safe_child(self.root, "ready.json"),
            S2PoolReady(
                pool=self.pool,
                heartbeat_at=time.time(),
                initialization_seconds=self._initialization_seconds,
            ),
        )

    def _pulse_once(self):
        with self._gate:
            # A hard deadline also covers a hung native/CUDA call. This process
            # owns only one allocated model GPU; another generation starts only
            # after Platform reports this job terminal and releases its lease.
            if self._deadline is not None and time.monotonic() > self._deadline:
                self._terminate(75)
            self._publish_ready()
            for request in self._queue():
                if request == self._active:
                    continue
                if self._reconcile(request):
                    continue
                try:
                    self._check_cancel(request)
                except S2RequestCancelled:
                    self._status(request, "cancelled")
                    self._consume(request)

    def _heartbeat_loop(self):
        while not self._stopped.wait(HEARTBEAT_SECONDS):
            try:
                self._pulse_once()
            except Exception:
                # Lost filesystem ownership/invalid fencing poisons this worker.
                # Fail closed rather than publish stale readiness indefinitely.
                self._terminate(75)

    def controller_alive(self):
        path = safe_child(self.root, "controller.json")
        if not path.exists():
            return False
        pulse = read_model(path, S2ControllerPulse)
        if pulse.pool != self.pool:
            raise RuntimeContractError("S2 controller pulse belongs to another generation")
        return -5 <= time.time() - pulse.heartbeat_at <= CONTROLLER_MAX_AGE

    def initialize(self, *, start_heartbeat=True):
        if self._initialize is None:
            from .runtime_inference import _initialized_s2_model

            self._initialize = _initialized_s2_model
        if self._infer is None:
            from .runtime_inference import infer

            self._infer = infer
        started = time.monotonic()
        self._initialize()
        self._initialization_seconds = time.monotonic() - started
        with self._gate:
            for request in self._queue():
                self._reconcile(request)
            self._publish_ready()
        if start_heartbeat:
            self._heartbeat = threading.Thread(
                target=self._heartbeat_loop, name="s2-worker-heartbeat", daemon=True
            )
            self._heartbeat.start()

    def process_once(self):
        from geonemo.tools.gpu_control import GpuControlClient, worker_admission

        endpoint = os.environ.get("GEONEMO_GPU_ADMISSION_ENDPOINT")
        if endpoint:
            GpuControlClient(endpoint).request("POST", "/availability", {})

        admission = ExitStack()
        gpu_receipt = None
        with self._gate:
            for request in self._queue():
                if self._reconcile(request):
                    continue
                gpu_receipt = admission.enter_context(worker_admission(
                    request_id=request.job_name,
                    run_id=str(uuid.UUID(request.job_name.split("-")[3])), model=S2.name,
                    tool=GPU_TOOL,
                ))
                self._active = request
                self._deadline = time.monotonic() + self.pool.request_timeout_seconds
                self._status(request, "active", started_at=time.time())
                break
            else:
                return False
        fatal = None
        try:
            self._check_cancel(request)
            root = self._paths(request)
            path = safe_child(root, "input", "request.json")
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_REQUEST_BYTES:
                raise RuntimeContractError("S2 request file is unavailable or exceeds its bound")
            with path.open("rb") as source:
                encoded_request = source.read(MAX_REQUEST_BYTES + 1)
            if len(encoded_request) > MAX_REQUEST_BYTES:
                raise RuntimeContractError("S2 request file exceeds its bound")
            if hashlib.sha256(encoded_request).hexdigest() != request.input_sha256:
                raise RuntimeContractError("S2 queued request bytes changed")
            value = VesselWorkerInput.model_validate_json(encoded_request)
            try:
                compact = uuid.UUID(value.run_id).hex
            except ValueError as exc:
                raise RuntimeContractError("S2 queued run identity is invalid") from exc
            expected_name = f"geonemo-vsl-s2-{compact}-"
            if value.profile != S2.name or not request.job_name.startswith(expected_name):
                raise RuntimeContractError("S2 request run or model identity changed")
            assets = verified_assets(
                value,
                safe_child(root, "input", "product"),
                check_cancel=lambda: self._check_cancel(request),
            )
            with tempfile.TemporaryDirectory(prefix="geonemo-warm-s2-") as scratch:
                proposals, coordinates = self._infer(
                    value, assets, Path(scratch), check_cancel=lambda: self._check_cancel(request)
                )
            result = build_result(value, S2, proposals, coordinates)
            with self._gate:
                self._check_cancel(request)
                encoded = result.model_dump_json().encode()
                if len(encoded) > 64 * 1024 * 1024:
                    raise RuntimeContractError("S2 result exceeds its persistent bound")
                atomic_bytes(safe_child(root, "output", "result.json"), encoded)
                self._check_cancel(request)
                self._status(request, "completed")
        except S2RequestCancelled:
            self._status(request, "cancelled")
        except (RuntimeContractError, ValidationError):
            self._status(request, "error", retryable=False)
        except Exception as exc:
            self._status(request, "failed")
            fatal = exc
        finally:
            with self._gate:
                if gpu_receipt is not None:
                    record = read_model(
                        safe_child(self._paths(request), "status.json"), S2RequestStatus
                    )
                    gpu_receipt["outcome"] = record.status
                self._consume(request)
                self._active = None
                self._deadline = None
            admission.close()
        if fatal is not None:
            # CUDA errors can poison context/model state. The resident job must
            # terminate so the controller can initialize a new fenced generation.
            raise RuntimeError(
                "S2 worker inference failed; initialization must be replaced"
            ) from fatal
        return True

    def close(self):
        self._stopped.set()
        if self._heartbeat is not None:
            self._heartbeat.join(timeout=2)


def main():
    pool = read_model(_request_path(), S2PoolConfig)
    if (
        os.environ.get("GEONEMO_VESSEL_COMPILED_PROFILE") != S2.name
        or os.environ.get("GEONEMO_VESSEL_WORKER_IMAGE") != pool.worker_image
    ):
        raise RuntimeContractError("S2 resident worker image or compiled profile changed")
    root = Path(os.environ["NEMO_JOB_PERSISTENT_JOB_STORAGE_PATH"])
    # The Platform mount contains only this pool's own volume subpath. Never
    # derive paths to another job or accept paths in queued public requests.
    with safe_child(root, "worker.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeContractError("S2 pool already has an initialized owner") from exc
        worker = S2WarmWorker(root, pool)
        try:
            worker.initialize()
            while worker.controller_alive():
                from geonemo.tools.gpu_admission import GpuUnavailable

                try:
                    if not worker.process_once():
                        time.sleep(QUEUE_POLL_SECONDS)
                except GpuUnavailable:
                    atomic_bytes(safe_child(root, "drained"), b"GPU admission disabled\n")
                    break
        finally:
            worker.close()


if __name__ == "__main__":
    main()
