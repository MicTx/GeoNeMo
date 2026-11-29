# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline durable queue/lifecycle tests with real adapters and filesystem records."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef, VesselSensor
from geonemo.packs.maritime.vessel_detection.input_cleanup import InputCleanupIntent
from geonemo.packs.maritime.vessel_detection.jobs import (
    SdkNeMoPlatformVesselJobsClient,
    VesselJobProfile,
    VesselJobProfileChangedError,
    VesselJobsBusyError,
    VesselJobsError,
)
from geonemo.packs.maritime.vessel_detection.models import WorkerAsset, WorkerManifest
from geonemo.packs.maritime.vessel_detection.runtime_s2_pool import S2WarmWorker
from geonemo.packs.maritime.vessel_detection.runtime_s2_queue import (
    QUEUE_CAPACITY,
    S2ControllerPulse,
    S2PoolConfig,
    S2PoolReady,
    S2RequestCancelled,
    atomic_model,
    read_model,
)
from geonemo.packs.maritime.vessel_detection.warm_jobs import InitializedS2JobsClient

IMAGE = "registry.invalid/s2@sha256:" + "a" * 64


class Platform:
    def __init__(self):
        self.jobs = {}
        self.launches = []
        self.cancels = []
        self.unavailable = False
        self.lost_response = False

    def handle(self, request):
        if self.unavailable:
            raise httpx.ReadTimeout("transient", request=request)
        name = request.url.path.split("/")[-1]
        if request.method == "POST" and name == "jobs":
            body = json.loads(request.content)
            if body["name"] in self.jobs:
                return httpx.Response(409)
            self.jobs[body["name"]] = {"status": "active", "spec": body["spec"]}
            self.launches.append(body)
            if self.lost_response:
                self.lost_response = False
                raise httpx.ReadTimeout("POST accepted but response lost", request=request)
            return httpx.Response(201, json={"status": "active"})
        if request.method == "POST" and name == "cancel":
            target = request.url.path.split("/")[-2]
            self.cancels.append(target)
            self.jobs[target]["status"] = "cancelling"
            return httpx.Response(202)
        if name not in self.jobs:
            return httpx.Response(404)
        return httpx.Response(200, json=self.jobs[name])


@pytest.fixture
def subject(tmp_path, monkeypatch):
    monkeypatch.setenv("GEONEMO_VESSEL_WORKER_IMAGE", IMAGE)
    source = tmp_path / "source.jp2"
    source.write_bytes(b"immutable source bytes")
    manifest = WorkerManifest(
        sensor=VesselSensor.SENTINEL_2,
        source=CollectionRecordRef(collection="imagery", record_id="test-scene"),
        canonical_product_name="S2A_MSIL2A_20260807T065321_N0512_R020_T39RZH.SAFE",
        product_type="S2MSI2A",
        inventory_sha256="1" * 64,
        tree_sha256="2" * 64,
        assets=(
            WorkerAsset(
                id="b02",
                path=source,
                relative_path="GRANULE/B02.jp2",
                semantic_role="measurement",
                media_type="image/jp2",
                byte_size=source.stat().st_size,
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                spectral_band="B02",
                resolution_m=10,
            ),
        ),
    )
    platform = Platform()
    native = httpx.Client(transport=httpx.MockTransport(platform.handle))
    base = SdkNeMoPlatformVesselJobsClient(
        sdk=SimpleNamespace(),
        native_client=native,
        endpoint="http://platform.invalid",
        workspace="default",
        staging_root=tmp_path / "job-volume",
        profiles={
            VesselSensor.SENTINEL_2: VesselJobProfile(
                sensor=VesselSensor.SENTINEL_2, name="s2-allenai-nine-band-v1", image=IMAGE
            ),
        },
    )
    adapter = InitializedS2JobsClient(base)
    counts = {"initializations": 0, "calls": 0}

    def initialize():
        counts["initializations"] += 1

    def infer(request, assets, scratch, *, check_cancel):
        check_cancel()
        counts["calls"] += 1
        assert assets["b02"].read_bytes() == source.read_bytes()
        return [], []

    def ready():
        pool = read_model(adapter.registry / "current.json", S2PoolConfig)
        worker = S2WarmWorker(adapter._pool_root(pool), pool, initialize=initialize, infer=infer)
        worker.initialize(start_heartbeat=False)
        return worker

    value = SimpleNamespace(
        adapter=adapter, base=base, platform=platform, manifest=manifest, counts=counts, ready=ready
    )
    yield value
    native.close()


def start(subject):
    assert subject.adapter.maintain() is False
    worker = subject.ready()
    assert subject.adapter.maintain() is True
    return worker


def submit(subject, *, run_id=None, attempt=1):
    return subject.adapter.submit(run_id or str(uuid.uuid4()), attempt, subject.manifest)


def test_startup_allocates_one_pinned_gpu_before_accepting_calls(subject):
    with pytest.raises(VesselJobsBusyError):
        submit(subject)
    worker = subject.ready()
    subject.adapter.initialize()
    body = subject.platform.launches[0]
    step = body["platform_spec"]["steps"][0]
    assert step["executor"]["resources"]["num_gpus"] == 1
    assert step["executor"]["container"]["image"] == IMAGE
    assert step["executor"]["container"]["entrypoint"][-1].endswith("runtime_s2_pool")
    assert step["lifecycle"] == {"staleness_timeout_seconds": 0}
    assert worker.pool == read_model(subject.adapter.registry / "current.json", S2PoolConfig)
    assert subject.counts["initializations"] == 1


def test_two_durable_calls_share_initialization_and_return_distinct_runs(subject):
    worker = start(subject)
    jobs = [submit(subject), submit(subject)]
    for job in jobs:
        assert subject.adapter.get_status(job.name) == "pending"
        assert worker.process_once() is True
        assert subject.adapter.get_status(job.name) == "completed"
        status = subject.adapter._status(subject.adapter._reference(job.name))
        assert status.started_at is not None and status.updated_at >= status.started_at
        result = subject.adapter.download_result(job.name)
        assert uuid.UUID(result.run_id).hex in job.name
        assert result.provenance.worker_image == IMAGE
    assert subject.counts == {"initializations": 1, "calls": 2}
    assert len(subject.platform.launches) == 1
    assert worker.process_once() is False


def test_completed_input_cleanup_keeps_shared_worker_and_result_recovery(subject):
    worker = start(subject)
    first, second = submit(subject), submit(subject)
    request = subject.adapter._reference(first.name)
    root = subject.adapter._attempt_root(request)
    second_root = subject.adapter._attempt_root(subject.adapter._reference(second.name))
    intent = InputCleanupIntent(
        run_id=first.name.split("-")[-2],
        project_id="default",
        job_name=first.name,
        input_sha256=first.input_sha256,
    )
    subject.adapter.prepare_input_cleanup(intent)
    with pytest.raises(VesselJobsError, match="completed"):
        subject.adapter.cleanup_input(intent)
    assert (root / "input" / "product").is_dir()
    assert worker.process_once()
    result = subject.adapter.download_result(first.name)
    subject.adapter.cleanup_input(intent)
    subject.adapter.cleanup_input(intent)
    assert not (root / "input" / "product").exists()
    assert (root / "input" / "request.json").is_file()
    assert (second_root / "input" / "product").is_dir()
    restarted = InitializedS2JobsClient(subject.base)
    assert restarted.download_result(first.name) == result
    assert restarted.get_status(first.name) == "completed"
    assert (
        restarted.submit(str(uuid.UUID(hex=first.name.split("-")[-2])), 1, subject.manifest)
        == first
    )
    assert worker.process_once()
    assert subject.adapter.download_result(second.name).total == 0
    assert len(subject.platform.launches) == 1
    assert restarted.pending_input_cleanups() == []


def test_unflushed_removal_keeps_intent_for_idempotent_retry(subject, monkeypatch):
    worker = start(subject)
    job = submit(subject)
    assert worker.process_once()
    intent = InputCleanupIntent(
        run_id=job.name.split("-")[-2],
        project_id="default",
        job_name=job.name,
        input_sha256=job.input_sha256,
    )
    subject.adapter.prepare_input_cleanup(intent)
    fsync = os.fsync

    def unavailable(fd):
        raise OSError("directory flush failed")

    monkeypatch.setattr(os, "fsync", unavailable)
    with pytest.raises(VesselJobsError, match="storage is unavailable"):
        subject.adapter.cleanup_input(intent)
    assert subject.adapter.pending_input_cleanups() == [intent]
    assert subject.adapter.download_result(job.name).total == 0
    monkeypatch.setattr(os, "fsync", fsync)
    subject.adapter.cleanup_input(intent)
    assert subject.adapter.pending_input_cleanups() == []


def test_completed_warm_request_detects_worker_replacement(subject):
    worker = start(subject)
    job = submit(subject)
    worker.process_once()
    result = subject.adapter.download_result(job.name)
    subject.adapter.validate_job_profile(job.name, result.sensor, result.run_id, job.input_sha256)
    subject.adapter.profile = replace(
        subject.adapter.profile, image=IMAGE.replace("a" * 64, "b" * 64)
    )
    with pytest.raises(VesselJobProfileChangedError, match="replaced by deployment"):
        subject.adapter.validate_job_profile(
            job.name, result.sensor, result.run_id, job.input_sha256
        )
    with pytest.raises(VesselJobsError, match="identity changed") as wrong_input:
        subject.adapter.validate_job_profile(job.name, result.sensor, result.run_id, "c" * 64)
    assert wrong_input.value.retryable is False


def test_duplicate_submission_keeps_live_input_bytes_and_queue_identity(subject):
    worker = start(subject)
    run_id = str(uuid.uuid4())
    first = submit(subject, run_id=run_id)
    record = subject.adapter._reference(first.name)
    source = subject.adapter._attempt_root(record) / "input" / "product" / "GRANULE" / "B02.jp2"
    modified_at = source.stat().st_mtime_ns
    original = subject.base._stage
    subject.base._stage = lambda *a, **kw: pytest.fail("duplicate rewrote live input")
    assert submit(subject, run_id=run_id) == first
    assert source.stat().st_mtime_ns == modified_at
    assert worker.process_once()
    assert submit(subject, run_id=run_id) == first
    assert len(subject.platform.launches) == 1
    subject.base._stage = original


def test_duplicate_identity_rejects_different_source_manifest(subject):
    start(subject)
    run_id = str(uuid.uuid4())
    submit(subject, run_id=run_id)
    changed = subject.manifest.model_copy(update={"inventory_sha256": "b" * 64})
    with pytest.raises(VesselJobsError, match="different input") as caught:
        subject.adapter.submit(run_id, 1, changed)
    assert caught.value.retryable is False


def test_queue_backpressure_does_not_stage_an_extra_request(subject):
    worker = start(subject)
    jobs = [submit(subject) for _ in range(QUEUE_CAPACITY)]
    with pytest.raises(VesselJobsBusyError, match="queue is full"):
        submit(subject)
    assert len(subject.platform.launches) == 1
    assert worker.process_once()
    assert subject.adapter.get_status(jobs[0].name) == "completed"
    assert submit(subject).status == "pending"


def test_queued_cancel_does_not_cancel_shared_gpu_or_other_requests(subject):
    worker = start(subject)
    first, second = submit(subject), submit(subject)
    assert subject.adapter.cancel(first.name) == "cancelling"
    worker._pulse_once()
    assert subject.adapter.get_status(first.name) == "cancelled"
    assert subject.counts["calls"] == 0
    assert worker.process_once()
    assert subject.adapter.get_status(second.name) == "completed"
    assert subject.platform.cancels == []


def test_active_cancel_is_cooperative_and_worker_can_process_the_next_request(subject):
    worker = start(subject)
    first, second = submit(subject), submit(subject)

    def cancelling(request, assets, scratch, *, check_cancel):
        assert subject.adapter.cancel(first.name) == "cancelling"
        check_cancel()
        pytest.fail("cancelled inference continued")

    normal = worker._infer
    worker._infer = cancelling
    assert worker.process_once()
    assert subject.adapter.get_status(first.name) == "cancelled"
    worker._infer = normal
    assert worker.process_once()
    assert subject.adapter.get_status(second.name) == "completed"
    assert subject.counts["initializations"] == 1
    assert subject.platform.cancels == []


def test_controller_restart_reuses_platform_job_and_reconciles_completed_result(subject):
    worker = start(subject)
    job = submit(subject)
    fresh = InitializedS2JobsClient(subject.base)
    assert fresh.maintain() is True
    assert worker.process_once()
    assert fresh.get_status(job.name) == "completed"
    assert fresh.download_result(job.name).run_id in job.name or (
        uuid.UUID(fresh.download_result(job.name).run_id).hex in job.name
    )
    assert len(subject.platform.launches) == 1


def test_dead_worker_requires_new_generation_and_fresh_attempt(subject):
    worker = start(subject)
    run_id = str(uuid.uuid4())
    first = submit(subject, run_id=run_id)
    subject.platform.jobs[worker.pool.job_name]["status"] = "failed"
    assert subject.adapter.get_status(first.name) == "failed"
    assert subject.adapter.maintain() is False
    replacement = subject.ready()
    assert replacement.pool.generation != worker.pool.generation
    second = submit(subject, run_id=run_id, attempt=2)
    assert replacement.process_once()
    assert subject.adapter.get_status(second.name) == "completed"
    assert len(subject.platform.launches) == 2
    assert subject.counts["initializations"] == 2


def test_transient_platform_outage_never_creates_a_second_worker(subject):
    worker = start(subject)
    subject.platform.unavailable = True
    with pytest.raises(VesselJobsError, match="unavailable"):
        subject.adapter.maintain()
    assert len(subject.platform.launches) == 1
    subject.platform.unavailable = False
    assert subject.adapter.maintain() is True
    assert worker.pool == read_model(subject.adapter.registry / "current.json", S2PoolConfig)


def test_lost_post_response_is_reconciled_without_second_gpu_allocation(subject):
    subject.platform.lost_response = True
    with pytest.raises(VesselJobsError):
        subject.adapter.maintain()
    worker = subject.ready()
    assert subject.adapter.maintain() is True
    assert len(subject.platform.launches) == 1
    assert subject.platform.launches[0]["name"] == worker.pool.job_name


def test_stale_heartbeat_cancels_old_job_and_waits_for_terminal_before_replacing(subject):
    worker = start(subject)
    atomic_model(
        worker.root / "ready.json", S2PoolReady(pool=worker.pool, heartbeat_at=time.time() - 60)
    )
    assert subject.adapter.maintain() is False
    assert subject.platform.cancels == [worker.pool.job_name]
    assert subject.adapter.maintain() is False
    assert len(subject.platform.launches) == 1
    subject.platform.jobs[worker.pool.job_name]["status"] = "cancelled"
    assert subject.adapter.maintain() is False
    assert len(subject.platform.launches) == 2


def test_corrupt_staged_bytes_fail_request_without_poisoning_model_or_retrying(subject):
    worker = start(subject)
    first, second = submit(subject), submit(subject)
    record = subject.adapter._reference(first.name)
    source = subject.adapter._attempt_root(record) / "input" / "product" / "GRANULE" / "B02.jp2"
    source.write_bytes(b"tampered")
    assert worker.process_once()
    assert subject.adapter.get_status(first.name) == "error"
    assert subject.adapter.failure(first.name).retryable is False
    assert worker.process_once()
    assert subject.adapter.get_status(second.name) == "completed"
    assert subject.counts["initializations"] == 1


def test_cuda_failure_marks_attempt_failed_and_terminates_poisoned_worker(subject):
    worker = start(subject)
    job = submit(subject)

    def fail(*args, **kwargs):
        raise RuntimeError("CUDA context failed")

    worker._infer = fail
    with pytest.raises(RuntimeError, match="initialization must be replaced"):
        worker.process_once()
    assert subject.adapter.get_status(job.name) == "failed"
    assert subject.adapter.failure(job.name).retryable is True


def test_previous_process_active_attempt_is_failed_instead_of_recomputed(subject):
    worker = start(subject)
    job = submit(subject)
    request = subject.adapter._reference(job.name)
    worker._status(request, "active", started_at=time.time())
    fresh_worker = subject.ready()
    assert fresh_worker.process_once() is False
    assert subject.adapter.get_status(job.name) == "failed"
    assert subject.counts["calls"] == 0


def test_old_generation_status_or_cancellation_is_rejected(subject):
    worker = start(subject)
    job = submit(subject)
    request = subject.adapter._reference(job.name)
    other = request.model_copy(update={"submitted_at": request.submitted_at + 1})
    atomic_model(subject.adapter._attempt_root(request) / "cancel.json", other)
    assert worker.process_once()
    assert subject.adapter.get_status(job.name) == "error"
    assert subject.adapter.failure(job.name).retryable is False


def test_stopped_controller_expires_worker_ownership_pulse(subject):
    worker = start(subject)
    atomic_model(
        worker.root / "controller.json",
        S2ControllerPulse(pool=worker.pool, heartbeat_at=time.time() - 120),
    )
    assert worker.controller_alive() is False
    assert subject.adapter.maintain() is True
    assert worker.controller_alive() is True


def test_watchdog_deadline_terminates_a_hung_request(subject):
    worker = start(subject)
    worker._deadline = time.monotonic() - 1

    def stop(code):
        assert code == 75
        raise TimeoutError("watchdog terminated")

    worker._terminate = stop
    with pytest.raises(TimeoutError, match="watchdog"):
        worker._pulse_once()


def test_inference_cancellation_callback_raises_at_asset_checksum_boundary(subject):
    worker = start(subject)
    job = submit(subject)
    request = subject.adapter._reference(job.name)
    subject.adapter.cancel(job.name)
    with pytest.raises(S2RequestCancelled):
        worker._check_cancel(request)


def test_symlinked_result_path_is_rejected(subject, tmp_path):
    worker = start(subject)
    job = submit(subject)
    assert worker.process_once()
    record = subject.adapter._reference(job.name)
    result = subject.adapter._attempt_root(record) / "output" / "result.json"
    external = tmp_path / "other-result.json"
    external.write_bytes(result.read_bytes())
    result.unlink()
    result.symlink_to(external)
    with pytest.raises(VesselJobsError, match="record is invalid") as caught:
        subject.adapter.download_result(job.name)
    assert caught.value.retryable is False


def test_interrupted_publication_resumes_without_recopying_inputs(subject):
    worker = start(subject)
    run_id = str(uuid.uuid4())
    publish = subject.adapter._publish
    subject.adapter._publish = lambda _: (_ for _ in ()).throw(OSError("publication interrupted"))
    with pytest.raises(VesselJobsError, match="storage is unavailable"):
        submit(subject, run_id=run_id)
    subject.adapter._publish = publish
    subject.base._stage = lambda *a, **kw: pytest.fail("published identity was restaged")
    fresh = InitializedS2JobsClient(subject.base)
    job = fresh.submit(run_id, 1, subject.manifest)
    assert worker.process_once()
    assert fresh.get_status(job.name) == "completed"
    assert subject.counts == {"initializations": 1, "calls": 1}


def test_interrupted_staging_resumes_before_request_is_published(subject):
    worker = start(subject)
    run_id = str(uuid.uuid4())
    stage = subject.base._stage
    subject.base._stage = lambda *a, **kw: (_ for _ in ()).throw(OSError("copy interrupted"))
    with pytest.raises(VesselJobsError, match="storage is unavailable"):
        submit(subject, run_id=run_id)
    name = subject.base.job_name(run_id, subject.manifest.sensor, 1)
    assert subject.adapter._reference(name) is None
    assert worker.process_once() is False
    subject.base._stage = stage
    job = submit(subject, run_id=run_id)
    assert worker.process_once()
    assert subject.adapter.get_status(job.name) == "completed"


def test_recovered_publication_obeys_queue_capacity(subject):
    worker = start(subject)
    run_id = str(uuid.uuid4())
    publish = subject.adapter._publish
    subject.adapter._publish = lambda _: None
    submit(subject, run_id=run_id)
    subject.adapter._publish = publish
    for _ in range(QUEUE_CAPACITY):
        submit(subject)
    with pytest.raises(VesselJobsBusyError):
        submit(subject, run_id=run_id)
    assert worker.process_once()
    submit(subject, run_id=run_id)
    assert len(worker._queue()) == QUEUE_CAPACITY


def test_concurrent_duplicate_admission_initializes_and_stages_once(subject):
    from concurrent.futures import ThreadPoolExecutor

    worker = start(subject)
    run_id = str(uuid.uuid4())
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = list(executor.map(lambda _: submit(subject, run_id=run_id), range(4)))
    assert len(set(job.name for job in jobs)) == 1
    assert len(worker._queue()) == 1
    assert worker.process_once()
    assert subject.counts == {"initializations": 1, "calls": 1}


def test_profile_replacement_waits_for_old_gpu_job_to_terminate(subject):
    from dataclasses import replace

    worker = start(subject)
    subject.adapter.profile = replace(
        subject.adapter.profile, image=IMAGE.replace("a" * 64, "b" * 64)
    )
    assert subject.adapter.maintain() is False
    assert subject.platform.cancels == [worker.pool.job_name]
    assert subject.adapter.maintain() is False
    assert len(subject.platform.launches) == 1
    subject.platform.jobs[worker.pool.job_name]["status"] = "cancelled"
    assert subject.adapter.maintain() is False
    replacement = read_model(subject.adapter.registry / "current.json", S2PoolConfig)
    assert replacement.generation != worker.pool.generation
    assert replacement.worker_image == subject.adapter.profile.image


def test_ready_provenance_corruption_fails_closed(subject):
    worker = start(subject)
    path = worker.root / "ready.json"
    ready = json.loads(path.read_bytes())
    ready["checkpoint_sha256"] = "b" * 64
    path.write_text(json.dumps(ready))
    with pytest.raises(VesselJobsError) as caught:
        subject.adapter.maintain()
    assert caught.value.retryable is False
    assert len(subject.platform.launches) == 1


def test_oversized_ready_record_is_rejected_before_admission(subject):
    worker = start(subject)
    (worker.root / "ready.json").write_bytes(b" " * (16 * 1024 + 1))
    with pytest.raises(VesselJobsError) as caught:
        submit(subject)
    assert caught.value.retryable is False
    assert worker._queue() == []


def test_gpu_drain_hands_unstarted_requests_to_new_pool_without_new_attempt(subject):
    old_worker = start(subject)
    job = submit(subject)
    request = subject.adapter._reference(job.name)
    root = subject.adapter._pool_root(request.pool)
    (root / "drained").write_text("GPU admission disabled\n")
    subject.platform.jobs[request.pool.job_name]["status"] = "completed"
    assert subject.adapter.maintain() is False
    new_worker = subject.ready()
    assert subject.adapter.get_status(job.name) == "pending"
    moved = subject.adapter._reference(job.name)
    assert moved.pool != request.pool
    assert moved.job_name == request.job_name
    assert moved.input_sha256 == request.input_sha256
    assert new_worker.process_once()
    assert subject.adapter.get_status(job.name) == "completed"
    assert subject.adapter.download_result(job.name).run_id == str(
        uuid.UUID(job.name.split("-")[3])
    )
    old_worker.close()
    new_worker.close()


def test_disabled_idle_warm_worker_does_not_accept_more_work(subject, monkeypatch):
    from geonemo.tools.gpu_admission import GpuUnavailable

    worker = start(subject)
    monkeypatch.setenv("GEONEMO_GPU_ADMISSION_ENDPOINT", "http://offline.invalid")

    def unavailable(*args, **kwargs):
        raise GpuUnavailable("disabled")

    monkeypatch.setattr("geonemo.tools.gpu_control.GpuControlClient.request", unavailable)
    with pytest.raises(GpuUnavailable):
        worker.process_once()
    assert subject.counts["calls"] == 0
    worker.close()


def test_gpu_history_preserves_failed_worker_outcome(subject, monkeypatch):
    worker = start(subject)
    job = submit(subject)
    calls = []
    monkeypatch.setenv("GEONEMO_GPU_ADMISSION_ENDPOINT", "http://offline.invalid")

    def control(self, method, path="", body=None):
        calls.append((path, body))
        return {"request_id": "gpu-request", "uuid": "GPU-one"}

    monkeypatch.setattr("geonemo.tools.gpu_control.GpuControlClient.request", control)
    worker._infer = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline GPU failure"))
    with pytest.raises(RuntimeError, match="inference failed"):
        worker.process_once()
    assert subject.adapter.get_status(job.name) == "failed"
    assert next(body for path, body in calls if path == "/finish")["outcome"] == "failed"
    worker.close()


def test_an_unreadable_existing_pool_job_stays_retryable(subject, monkeypatch):
    from geonemo.tools.gpu_jobs import GpuJobReconcileError

    def unreadable(job):
        raise GpuJobReconcileError("existing GPU job could not be read back", status_code=503)

    monkeypatch.setattr(subject.base.jobs, "submit", unreadable)
    with pytest.raises(VesselJobsError, match="could not be reconciled") as failed:
        subject.adapter.maintain()
    assert failed.value.retryable
