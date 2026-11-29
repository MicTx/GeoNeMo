#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check vessel lease transitions in a disposable service database, without Jobs."""

from __future__ import annotations

import argparse
import json
import uuid

from geonemo.core.config import get_settings
from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselRunPhase,
    VesselRunStatus,
    VesselSensor,
)
from geonemo.packs.maritime.vessel_detection.postgres_store import PostgresVesselDetectionStore


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check(store: PostgresVesselDetectionStore, project: str) -> dict:
    checked = []
    for sensor in VesselSensor:
        source = CollectionRecordRef(collection="ci-reconciliation", record_id=sensor.value)
        key = uuid.uuid4().hex
        run = store.create_run(
            project_id=project, sensor=sensor, source=source, idempotency_key=key
        )
        worker = "ci-before-restart"
        lease = store.claim_run(worker_id=worker, enabled_sensors=(sensor,), max_attempts=2)
        require(lease is not None and lease.run.id == run.id, "unexpected leased run")
        require(
            lease.run.status is VesselRunStatus.VALIDATING
            and lease.run.phase is VesselRunPhase.SOURCE_VALIDATION
            and lease.attempt == 1,
            "unsubmitted run did not enter source validation",
        )
        started_at = lease.run.started_at
        store.yield_lease(run.id, worker_id=worker)
        lease = store.claim_run(worker_id=worker, enabled_sensors=(sensor,), max_attempts=2)
        require(lease is not None and lease.attempt == 2, "unsubmitted retry did not advance")
        store.attach_platform_job(
            run.id, worker_id=worker, job_name="ci-" + key, input_sha256="a" * 64
        )
        for owner in (worker, "ci-after-restart"):
            store.yield_lease(run.id, worker_id=worker)
            worker = owner
            lease = store.claim_run(worker_id=worker, enabled_sensors=(sensor,), max_attempts=2)
            require(lease is not None and lease.run.id == run.id, "attached job was lost")
            require(
                lease.run.status is VesselRunStatus.RUNNING
                and lease.run.phase is VesselRunPhase.INFERENCE
                and lease.attempt == 2
                and lease.run.started_at == started_at
                and lease.platform_job_name == "ci-" + key,
                "attached job regressed during reconciliation or recovery",
            )
            store.set_platform_status(run.id, worker_id=worker, status="running")
            require(
                store.get_run(run.id, project_id=project).status is VesselRunStatus.RUNNING,
                "API-visible inference state regressed",
            )
        require(
            store.create_run(
                project_id=project, sensor=sensor, source=source, idempotency_key=key
            ).id
            == run.id,
            "reconciliation broke idempotency",
        )
        store.cancel_run(run.id, project_id=project)
        store.yield_lease(run.id, worker_id=worker)
        lease = store.claim_run(worker_id=worker, enabled_sensors=(sensor,), max_attempts=2)
        require(lease is not None and lease.run.cancel_requested, "cancellation was lost")
        store.finalize_cancel(run.id, worker_id=worker)
        require(
            store.get_run(run.id, project_id=project).status is VesselRunStatus.CANCELLED,
            "cancellation did not become terminal",
        )
        checked.append(sensor.value)
    return {"status": "ready", "sensors": checked, "jobs_submitted": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    settings = get_settings()
    require(
        settings.environment_identity == "isolated-development"
        and args.project.startswith("geonemo-services-ci-"),
        "reconciliation smoke requires an explicitly disposable CI plane",
    )
    store = PostgresVesselDetectionStore(settings.resolve_tools_database_url())
    print(json.dumps(check(store, args.project)))


if __name__ == "__main__":
    main()
