#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline Docker GPU worker + real PostgreSQL/controller integration benchmark.

Platform HTTP allocation is emulated; no production endpoints or volumes are used.
Provide a previously authorized local copy of the source input and a lossless result.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import psycopg

from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef, VesselSensor
from geonemo.packs.maritime.vessel_detection.controller import ProductionVesselController
from geonemo.packs.maritime.vessel_detection.jobs import (
    SdkNeMoPlatformVesselJobsClient,
    VesselJobProfile,
)
from geonemo.packs.maritime.vessel_detection.models import WorkerAsset, WorkerManifest
from geonemo.packs.maritime.vessel_detection.postgres_store import PostgresVesselDetectionStore
from geonemo.packs.maritime.vessel_detection.runtime_contract import (
    VesselWorkerInput,
    verified_assets,
)
from geonemo.packs.maritime.vessel_detection.runtime_profiles import S2
from geonemo.packs.maritime.vessel_detection.runtime_s2_queue import S2PoolConfig, read_model
from geonemo.packs.maritime.vessel_detection.warm_jobs import InitializedS2JobsClient

PROJECT = "eo-isolated-benchmark"
WORKER = "eo-isolated-controller"


def docker(*args):
    return subprocess.check_output(
        ["docker", *map(str, args)], stderr=subprocess.STDOUT, text=True, timeout=60
    ).strip()


class LocalPlatform:
    def __init__(self, root, image, containers, gpu):
        self.root, self.image, self.containers, self.gpu = root, image, containers, gpu
        self.jobs = {}

    def handle(self, request):
        name = request.url.path.split("/")[-1]
        if request.method == "POST" and name == "jobs":
            body = json.loads(request.content)
            pool = S2PoolConfig.model_validate(body["spec"])
            if pool.job_name in self.jobs:
                return httpx.Response(409)
            folder = self.root / "jobs/default" / pool.job_name
            config = self.root / (pool.generation + ".json")
            config.write_text(pool.model_dump_json())
            container = "eo88-warm-" + pool.generation
            self.containers.append(container)
            docker(
                "run",
                "-d",
                "--name",
                container,
                "--network",
                "none",
                "--user",
                "1000:1000",
                "--cpus",
                "8",
                "--memory",
                "32g",
                "--shm-size",
                "1g",
                "--gpus",
                "device=" + self.gpu,
                "-v",
                f"{folder}:/job",
                "-v",
                f"{config}:/config.json:ro",
                "-e",
                "NEMO_JOB_PERSISTENT_JOB_STORAGE_PATH=/job",
                "-e",
                "NEMO_JOB_STEP_CONFIG_FILE_PATH=/config.json",
                "-e",
                "GEONEMO_VESSEL_WORKER_IMAGE=" + pool.worker_image,
                "--entrypoint",
                "python3",
                self.image,
                "-m",
                "geonemo_services.tools.vessel_detection.runtime_s2_pool",
            )
            self.jobs[pool.job_name] = {"container": container, "spec": body["spec"]}
            return httpx.Response(201, json={"status": "active"})
        if request.method == "POST" and name == "cancel":
            job = self.jobs[request.url.path.split("/")[-2]]
            docker("stop", "-t", "2", job["container"])
            return httpx.Response(202)
        if name not in self.jobs:
            return httpx.Response(404)
        job = self.jobs[name]
        state = json.loads(docker("inspect", "--format", "{{json .State}}", job["container"]))
        status = "active" if state["Running"] else "failed" if state["ExitCode"] else "completed"
        return httpx.Response(200, json={"status": status, "spec": job["spec"]})


class LocalResolver:
    def __init__(self, request, input_root):
        self.request, self.input_root = request, input_root
        self.timings = []

    def resolve(self, sensor, source):
        started = time.perf_counter()
        request = self.request
        assert sensor == request.sensor
        assert source.collection == request.source.collection
        assert source.record_id == request.source.record_id
        paths = verified_assets(request, self.input_root)
        manifest = WorkerManifest(
            sensor=sensor,
            source=source,
            canonical_product_name=request.source.canonical_product_name,
            product_type=request.source.product_type,
            inventory_sha256=request.source.inventory_sha256,
            tree_sha256=request.source.tree_sha256,
            assets=tuple(
                WorkerAsset(**asset.model_dump(), path=paths[asset.id]) for asset in request.assets
            ),
        )
        self.timings.append(time.perf_counter() - started)
        return manifest


class MeasuredJobs(InitializedS2JobsClient):
    def __init__(self, base):
        super().__init__(base)
        self.staging_seconds = []

    def submit(self, *args, **kwargs):
        started = time.perf_counter()
        result = super().submit(*args, **kwargs)
        self.staging_seconds.append(time.perf_counter() - started)
        return result


def make_controller(store, resolver, jobs):
    return ProductionVesselController(
        store,
        resolver,
        jobs,
        worker_id=WORKER,
        enabled_sensors=(VesselSensor.SENTINEL_2,),
        lease_seconds=30,
    )


def wait_run(store, controller, run_id):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        controller.process_once()
        run = store.get_run(run_id, project_id=PROJECT)
        if run.status in {"succeeded", "failed", "cancelled"}:
            return run
        time.sleep(1)  # Match the deployed controller's default polling interval.
    raise TimeoutError("isolated durable benchmark timed out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local staged input directory")
    parser.add_argument("--reference-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New isolated scratch directory")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--postgres-image", default="geonemo-services/postgres:16-postgis-3.4"
    )
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    root.chmod(0o755)
    request = VesselWorkerInput.model_validate_json((args.input / "request.json").read_bytes())
    assert request.profile == S2.name
    reference = json.loads(args.reference_result.read_text())
    image_id = docker("image", "inspect", "--format", "{{.Id}}", args.image)
    worker_image = "local-review/s2@" + image_id  # Local image ID, not a published registry digest.
    containers = []
    native = None
    try:
        db = "eo88-postgres-" + uuid.uuid4().hex
        containers.append(db)
        docker(
            "run",
            "-d",
            "--name",
            db,
            "--user",
            "postgres",
            "--tmpfs",
            "/tmp:rw,size=1g",
            "-p",
            "127.0.0.1::5432",
            "--entrypoint",
            "sh",
            args.postgres_image,
            "-c",
            "initdb -D /tmp/data -A trust >/tmp/init.log && "
            "echo 'host all all 0.0.0.0/0 trust' >> /tmp/data/pg_hba.conf && "
            'exec postgres -D /tmp/data -c listen_addresses="*"',
        )
        port = docker("port", db, "5432/tcp").split(":")[-1]
        dsn = f"postgresql://postgres@127.0.0.1:{port}/postgres"
        for _ in range(100):
            try:
                with psycopg.connect(dsn, connect_timeout=1):
                    break
            except psycopg.OperationalError:
                time.sleep(0.1)
        store = PostgresVesselDetectionStore(dsn)
        store.ensure_schema()
        source = CollectionRecordRef(
            collection=request.source.collection, record_id=request.source.record_id
        )
        # Verify actual SQL backpressure and a concurrent public cancellation.
        deferred = store.create_run(
            project_id=PROJECT, sensor=request.sensor, source=source, idempotency_key="defer-probe"
        )
        claim = dict(worker_id=WORKER, enabled_sensors=(request.sensor,), lease_seconds=30)
        assert store.claim_run(**claim).attempt == 1
        assert store.defer_run(deferred.id, worker_id=WORKER).status == "queued"
        assert store.claim_run(**claim) is None
        time.sleep(2.1)
        assert store.claim_run(**claim).attempt == 1
        store.cancel_run(deferred.id, project_id=PROJECT)
        assert store.defer_run(deferred.id, worker_id=WORKER).status == "cancelled"
        platform = LocalPlatform(root, image_id, containers, args.gpu)
        native = httpx.Client(transport=httpx.MockTransport(platform.handle))
        base = SdkNeMoPlatformVesselJobsClient(
            sdk=SimpleNamespace(),
            native_client=native,
            endpoint="http://platform.invalid",
            workspace="default",
            staging_root=root,
            profiles={
                request.sensor: VesselJobProfile(
                    sensor=request.sensor,
                    name=S2.name,
                    image=worker_image,
                )
            },
        )
        jobs = MeasuredJobs(base)
        started = time.perf_counter()
        jobs.initialize()
        startup_seconds = time.perf_counter() - started
        pool = read_model(jobs.registry / "current.json", S2PoolConfig)
        ready = json.loads((jobs._pool_root(pool) / "ready.json").read_text())
        print(json.dumps({"startup_seconds": startup_seconds, "ready": ready}), flush=True)
        calls = []
        for index in range(2):
            # Recreate the controller and adapter between calls, retaining only durable state.
            jobs = MeasuredJobs(base)
            resolver = LocalResolver(request, args.input / "product")
            controller = make_controller(store, resolver, jobs)
            started = time.perf_counter()
            run = store.create_run(
                project_id=PROJECT,
                sensor=request.sensor,
                source=source,
                idempotency_key=f"fresh-call-{index}",
            )
            assert wait_run(store, controller, run.id).status == "succeeded"
            elapsed = time.perf_counter() - started
            result = store.get_result(run.id, project_id=PROJECT)
            actual = result.model_dump(mode="json")
            assert actual["source"] == reference["source"]
            assert actual["detections"] == reference["detections"]
            assert result.provenance.worker_image == worker_image and result.total == 150
            record = jobs._reference(base.job_name(run.id, request.sensor, 1))
            status = jobs._status(record)
            worker_seconds = status.updated_at - status.started_at
            report = dict(
                run_id=run.id,
                controller_to_persisted_result_seconds=elapsed,
                worker_seconds=worker_seconds,
                source_validation_seconds=list(resolver.timings),
                staging_seconds=list(jobs.staging_seconds),
                remaining_controller_queue_result_seconds=(
                    elapsed - worker_seconds - sum(resolver.timings) - sum(jobs.staging_seconds)
                ),
                candidate_count=result.total,
                exact_candidate_equality=True,
            )
            calls.append(report)
            (root / f"result-{index}.json").write_text(result.model_dump_json(indent=2))
            print(json.dumps(report), flush=True)
        cancelled = store.create_run(
            project_id=PROJECT, sensor=request.sensor, source=source, idempotency_key="cancel-probe"
        )
        controller.process_once()
        store.cancel_run(cancelled.id, project_id=PROJECT)
        assert wait_run(store, controller, cancelled.id).status == "cancelled"
        assert len(platform.jobs) == 1 and jobs.maintain()
        report = dict(
            scope="isolated PostgreSQL/controller/queue/GPU worker; emulated Platform allocation",
            local_image_id=image_id,
            startup_seconds=startup_seconds,
            model_initialization_seconds=ready["initialization_seconds"],
            calls=calls,
            allocated_workers=len(platform.jobs),
            controller_restart_reuse=True,
            cancellation_preserves_worker=True,
            sql_defer_and_cancellation_verified=True,
        )
        (root / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        if native is not None:
            native.close()
        for container in reversed(containers):
            try:
                (root / f"{container}.log").write_text(docker("logs", container))
                docker("rm", "-f", container)
            except subprocess.CalledProcessError:
                pass


if __name__ == "__main__":
    main()
