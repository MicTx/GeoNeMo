# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest

from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef, VesselSensor
from geonemo.packs.maritime.vessel_detection.input_cleanup import InputCleanupIntent
from geonemo.packs.maritime.vessel_detection.jobs import (
    SdkNeMoPlatformVesselJobsClient,
    VesselJobProfile,
    VesselJobProfileChangedError,
    VesselJobsError,
)
from geonemo.packs.maritime.vessel_detection.models import WorkerAsset, WorkerManifest
from geonemo.packs.maritime.vessel_detection.runtime_contract import (
    VesselWorkerInput,
    verified_assets,
)


class _Results:
    def list(self, *_args, **_kwargs):
        return {"data": []}


def test_staged_s2_l2a_manifest_round_trips_into_private_job_contract(tmp_path) -> None:
    source_file = tmp_path / "source" / "B02.jp2"
    source_file.parent.mkdir()
    source_file.write_bytes(b"verified-band")
    digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
    manifest = WorkerManifest(
        sensor=VesselSensor.SENTINEL_2,
        source=CollectionRecordRef(collection="imagery", record_id="S2_TEST"),
        canonical_product_name="S2A_MSIL2A_20260915T000000_N0511_R000_T00AAA.SAFE",
        product_type="Sentinel-2 MSI2A",
        inventory_sha256="1" * 64,
        tree_sha256="2" * 64,
        assets=(
            WorkerAsset(
                id="B02",
                path=source_file,
                relative_path="GRANULE/test/IMG_DATA/B02.jp2",
                semantic_role="spectral-band",
                media_type="image/jp2",
                byte_size=source_file.stat().st_size,
                sha256=digest,
                spectral_band="B02",
                resolution_m=10,
            ),
        ),
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(201, json={"status": "created"})

    native = httpx.Client(transport=httpx.MockTransport(handler))
    client = SdkNeMoPlatformVesselJobsClient(
        sdk=SimpleNamespace(jobs=SimpleNamespace(results=_Results())),
        native_client=native,
        endpoint="http://platform.invalid",
        workspace="default",
        staging_root=tmp_path / "jobs-volume",
        profiles={
            VesselSensor.SENTINEL_2: VesselJobProfile(
                sensor=VesselSensor.SENTINEL_2,
                name="s2-allenai-nine-band-v1",
                image="registry.invalid/s2@sha256:" + "a" * 64,
            )
        },
    )
    try:
        job = client.submit("12345678-1234-1234-1234-123456789abc", 1, manifest)
    finally:
        native.close()

    job_root = tmp_path / "jobs-volume" / "jobs" / "default" / job.name
    request = VesselWorkerInput.model_validate_json(
        (job_root / "input" / "request.json").read_bytes()
    )
    assert request.processing_level == "L2A"
    assert request.processing_baseline == 511
    staged = verified_assets(request, job_root / "input" / "product")
    assert staged["B02"].read_bytes() == b"verified-band"

    body = json.loads(requests[0].content)
    step = body["platform_spec"]["steps"][0]
    assert VesselWorkerInput.model_validate(step["config"]) == request
    assert step["executor"]["provider"] == "gpu"
    assert step["executor"]["resources"]["num_gpus"] == 1
    assert step["executor"]["container"] == {
        "image": "registry.invalid/s2@sha256:" + "a" * 64,
        "entrypoint": [
            "python3",
            "-m",
            "geonemo_services.tools.vessel_detection.runtime_entrypoint",
        ],
    }
    assert step["environment"] == [
        {"name": "NEMO_JOB_PERSISTENT_JOB_STORAGE_PATH", "value": "/job"},
        {
            "name": "GEONEMO_VESSEL_WORKER_IMAGE",
            "value": "registry.invalid/s2@sha256:" + "a" * 64,
        },
    ]


def test_vessel_job_name_fits_platform_fileset_limit() -> None:
    run_id = "12345678-1234-1234-1234-123456789abc"
    name = SdkNeMoPlatformVesselJobsClient.job_name(run_id, VesselSensor.SENTINEL_2, 1)

    assert name == "geonemo-vsl-s2-12345678123412341234123456789abc-1"
    assert len("job-fileset-" + name) <= 63


@pytest.mark.parametrize("sensor", list(VesselSensor))
@pytest.mark.parametrize("old_image", [False, True])
def test_submission_profile_detects_deployment_handover(tmp_path, sensor, old_image):
    from geonemo.packs.maritime.vessel_detection.runtime_profiles import S1, S2

    run_id = "12345678-1234-1234-1234-123456789abc"
    runtime = S1 if sensor is VesselSensor.SENTINEL_1 else S2
    image = "registry.invalid/worker@sha256:" + "a" * 64
    submitted_image = image.replace("a" * 64, "b" * 64) if old_image else image
    payload = {
        "spec": {
            "schema": "vessel-job/v1",
            "run_id": run_id,
            "profile": runtime.name,
            "input_sha256": "c" * 64,
        },
        "platform_spec": {
            "steps": [
                {
                    "name": "detect-vessels",
                    "executor": {"container": {"image": submitted_image}},
                    "environment": [
                        {"name": "GEONEMO_VESSEL_WORKER_IMAGE", "value": submitted_image}
                    ],
                }
            ],
        },
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    ) as native:
        client = SdkNeMoPlatformVesselJobsClient(
            sdk=SimpleNamespace(),
            native_client=native,
            endpoint="http://platform.invalid",
            workspace="default",
            staging_root=tmp_path,
            profiles={sensor: VesselJobProfile(sensor=sensor, name=runtime.name, image=image)},
        )
        name = client.job_name(run_id, sensor, 1)
        if old_image:
            with pytest.raises(VesselJobProfileChangedError, match="replaced by deployment"):
                client.validate_job_profile(name, sensor, run_id, "c" * 64)
        else:
            client.validate_job_profile(name, sensor, run_id, "c" * 64)
        # An old image alone cannot turn different input into a retryable handover.
        with pytest.raises(VesselJobsError, match="inconsistent") as mismatch:
            client.validate_job_profile(name, sensor, run_id, "d" * 64)
        assert mismatch.value.retryable is False
        payload["platform_spec"]["steps"][0]["environment"][0]["value"] = image + "invalid"
        with pytest.raises(VesselJobsError) as invalid:
            client.validate_job_profile(name, sensor, run_id, "c" * 64)
        assert invalid.value.retryable is False


def test_completed_job_result_is_read_from_its_isolated_persistent_path(tmp_path) -> None:
    name = SdkNeMoPlatformVesselJobsClient.job_name(
        "12345678-1234-1234-1234-123456789abc", VesselSensor.SENTINEL_2, 1
    )
    result_path = tmp_path / "jobs" / "default" / name / "output" / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps(
            {
                "schema_version": "vessel-detection-result/v1",
                "run_id": "12345678-1234-1234-1234-123456789abc",
                "sensor": "sentinel-2",
                "source": {
                    "collection": "imagery",
                    "record_id": "S2_TEST",
                    "product_type": "S2MSI2A",
                    "canonical_product_name": "S2A_TEST.SAFE",
                    "inventory_sha256": "1" * 64,
                    "tree_sha256": "2" * 64,
                },
                "detections": [],
                "total": 0,
                "limitations": [],
                "provenance": {
                    "service_version": "test",
                    "tool_version": "test",
                    "preprocessing_profile": "test",
                    "model": "test",
                    "model_revision": "test",
                    "checkpoint_sha256": "3" * 64,
                    "worker_image": "registry.invalid/s2@sha256:" + "4" * 64,
                },
                "completed_at": datetime(2026, 9, 16, tzinfo=UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    native = httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(500)))
    client = SdkNeMoPlatformVesselJobsClient(
        sdk=SimpleNamespace(jobs=SimpleNamespace(results=_Results())),
        native_client=native,
        endpoint="http://platform.invalid",
        workspace="default",
        staging_root=tmp_path,
        profiles={
            VesselSensor.SENTINEL_2: VesselJobProfile(
                sensor=VesselSensor.SENTINEL_2,
                name="s2-allenai-nine-band-v1",
                image="registry.invalid/s2@sha256:" + "a" * 64,
            )
        },
    )
    try:
        result = client.download_result(name)
    finally:
        native.close()

    assert result.run_id == "12345678-1234-1234-1234-123456789abc"
    assert result.total == 0


@pytest.mark.parametrize("status", ["active", "cancelling", "failed", "completed"])
def test_one_shot_cleanup_requires_completed_job_and_keeps_result(tmp_path, status):
    run_id = "12345678-1234-1234-1234-123456789abc"
    name = SdkNeMoPlatformVesselJobsClient.job_name(run_id, VesselSensor.SENTINEL_1, 1)
    root = tmp_path / "jobs" / "default" / name
    product = root / "input" / "product"
    product.mkdir(parents=True)
    (product / "image.tif").write_bytes(b"input copy")
    encoded = b"immutable manifest"
    (root / "input" / "request.json").write_bytes(encoded)
    output = root / "output" / "result.json"
    output.parent.mkdir()
    output.write_bytes(b"recoverable result")
    native = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"status": status}))
    )
    client = SdkNeMoPlatformVesselJobsClient(
        sdk=SimpleNamespace(),
        native_client=native,
        endpoint="http://platform.invalid",
        workspace="default",
        staging_root=tmp_path,
        profiles={
            VesselSensor.SENTINEL_1: VesselJobProfile(
                sensor=VesselSensor.SENTINEL_1,
                name="s1-circlenet-b5-fold0-v2",
                image="registry.invalid/s1@sha256:" + "a" * 64,
            )
        },
    )
    intent = InputCleanupIntent(
        run_id=run_id,
        project_id="default",
        job_name=name,
        input_sha256=hashlib.sha256(encoded).hexdigest(),
    )
    try:
        client.prepare_input_cleanup(intent)
        if status == "completed":
            client.cleanup_input(intent)
            client.cleanup_input(intent)
            assert not product.exists()
            assert client.pending_input_cleanups() == []
        else:
            with pytest.raises(RuntimeError, match="completed"):
                client.cleanup_input(intent)
            assert (product / "image.tif").read_bytes() == b"input copy"
            assert client.pending_input_cleanups() == [intent]
        assert output.read_bytes() == b"recoverable result"
        assert (root / "input" / "request.json").read_bytes() == encoded
    finally:
        native.close()
