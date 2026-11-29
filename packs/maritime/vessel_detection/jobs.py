# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private, typed NeMo Platform Jobs adapter for vessel workers.

This module has no API router. Callers select only a sensor; image, command,
resources, workspace, storage, and GPU count remain server-owned policy.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import httpx

from geonemo.packs.maritime.client.vessel_detection import VesselDetectionResult, VesselSensor
from geonemo.tools.gpu_jobs import (
    JOB_STATUSES,
    TERMINAL_JOB_STATUSES,
    GpuJobBusyError,
    GpuJobError,
    GpuJobProfileChangedError,
    GpuJobReconcileError,
    GpuJobSpec,
    GpuJobUnavailableError,
    PlatformJobsBackend,
)

from .input_cleanup import InputCleanupIntent, InputCleanupQueue, remove_staged_product
from .models import WorkerManifest
from .preflight import validate_s1_manifest
from .runtime_profiles import PROFILES, S1_PROFILE, S2_PROFILE

_DIGEST_IMAGE = re.compile(r"^[^\s]+@sha256:[0-9a-f]{64}$")
_JOB = re.compile(r"^geonemo-vsl-(s1|s2)-[0-9a-f]{32}-[1-9][0-9]{0,2}$")
_STATUS = JOB_STATUSES
_TERMINAL = TERMINAL_JOB_STATUSES
_MAX_RESULT_BYTES = 64 * 1024 * 1024
_S2_BASELINE = re.compile(r"(?:^|_)N([0-9]{4})(?:_|$)")
_WORKER_ENTRYPOINT = [
    "python3",
    "-m",
    "geonemo_services.tools.vessel_detection.runtime_entrypoint",
]


class _JobResults(Protocol):
    with_streaming_response: Any

    def list(self, name: str, *, workspace: str) -> Any: ...


class _Jobs(Protocol):
    results: _JobResults


class _Sdk(Protocol):
    jobs: _Jobs


@dataclass(frozen=True)
class VesselJobProfile:
    sensor: VesselSensor
    name: str
    image: str
    timeout_seconds: int = 3600
    cpu_request: str = "2"
    cpu_limit: str = "8"
    memory_request: str = "8Gi"
    memory_limit: str = "32Gi"

    def __post_init__(self) -> None:
        if not _DIGEST_IMAGE.fullmatch(self.image):
            raise ValueError("vessel worker image must be digest-pinned")
        if not 60 <= self.timeout_seconds <= 14_400:
            raise ValueError("vessel worker timeout is outside the reviewed bounds")


@dataclass(frozen=True)
class VesselJob:
    name: str
    status: str
    input_sha256: str


@dataclass(frozen=True)
class VesselExpectedProfile:
    """Result provenance fixed by one server-owned worker profile."""

    preprocessing_profile: str
    model: str
    model_revision: str
    checkpoint_sha256: str
    worker_image: str


class VesselJobsError(GpuJobError):
    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class VesselJobsBusyError(VesselJobsError, GpuJobBusyError):
    """The initialized worker is starting or its bounded queue is full."""


class VesselJobProfileChangedError(VesselJobsError, GpuJobProfileChangedError):
    """Trusted submission metadata pins a worker replaced by deployment."""


class VesselJobsClient(Protocol):
    def expected_profile(self, sensor: VesselSensor) -> VesselExpectedProfile: ...

    def validate_job_profile(
        self, name: str, sensor: VesselSensor, run_id: str, input_sha256: str
    ) -> None: ...

    def submit(self, run_id: str, attempt: int, manifest: WorkerManifest) -> VesselJob: ...

    def get_status(self, name: str) -> str: ...

    def cancel(self, name: str) -> str: ...

    def download_result(self, name: str) -> VesselDetectionResult: ...

    def prepare_input_cleanup(self, intent: InputCleanupIntent) -> None: ...

    def pending_input_cleanups(self) -> list[InputCleanupIntent]: ...

    def cleanup_input(self, intent: InputCleanupIntent) -> None: ...


def _value(payload: Any, name: str, default: Any = None) -> Any:
    if isinstance(payload, Mapping):
        return payload.get(name, default)
    return getattr(payload, name, default)


def _items(payload: Any) -> list[Any]:
    data = _value(payload, "data", payload if not isinstance(payload, Mapping) else None)
    try:
        return list(data)
    except TypeError as exc:
        raise VesselJobsError("Platform Jobs returned an invalid collection") from exc


class SdkNeMoPlatformVesselJobsClient:
    """Narrow private adapter over one reviewed GPU profile per sensor."""

    def __init__(
        self,
        *,
        sdk: _Sdk,
        native_client: httpx.Client,
        endpoint: str,
        workspace: str,
        staging_root: Path,
        profiles: Mapping[VesselSensor, VesselJobProfile],
    ) -> None:
        if not profiles:
            raise ValueError("at least one vessel profile is required")
        if any(profile.sensor is not sensor for sensor, profile in profiles.items()):
            raise ValueError("vessel profile sensor mapping is inconsistent")
        for sensor, profile in profiles.items():
            expected_name = S1_PROFILE if sensor is VesselSensor.SENTINEL_1 else S2_PROFILE
            if profile.name != expected_name or profile.name not in PROFILES:
                raise ValueError("vessel profile is not the compiled sensor profile")
        self.sdk = sdk
        self.client = native_client
        self.endpoint = endpoint.rstrip("/")
        self.workspace = workspace
        # The GPU job port (gpu_jobs.py); Platform Jobs is its adapter.
        self.jobs = PlatformJobsBackend(native_client, endpoint=endpoint, workspace=workspace)
        self.staging_root = staging_root
        self.profiles = dict(profiles)
        self.input_cleanup = InputCleanupQueue(staging_root)

    def prepare_input_cleanup(self, intent: InputCleanupIntent) -> None:
        self.input_cleanup.prepare(intent)

    def pending_input_cleanups(self) -> list[InputCleanupIntent]:
        return self.input_cleanup.pending()

    def cleanup_input(self, intent: InputCleanupIntent) -> None:
        self._require_name(intent.job_name)
        if self.get_status(intent.job_name) != "completed":
            raise VesselJobsError("input cleanup requires a completed worker")
        remove_staged_product(
            self.staging_root,
            ("jobs", self.workspace, intent.job_name),
            input_sha256=intent.input_sha256,
        )
        self.input_cleanup.acknowledge(intent)

    def expected_profile(self, sensor: VesselSensor) -> VesselExpectedProfile:
        worker = self.profiles[sensor]
        runtime = PROFILES[worker.name]
        return VesselExpectedProfile(
            preprocessing_profile=runtime.preprocessing,
            model=runtime.model,
            model_revision=runtime.model_revision,
            checkpoint_sha256=runtime.checkpoint_sha256,
            worker_image=worker.image,
        )

    @staticmethod
    def job_name(run_id: str, sensor: VesselSensor, attempt: int) -> str:
        token = "s1" if sensor is VesselSensor.SENTINEL_1 else "s2"
        try:
            compact_run_id = uuid.UUID(run_id).hex
        except ValueError as exc:
            raise ValueError("invalid vessel run identity or attempt") from exc
        name = f"geonemo-vsl-{token}-{compact_run_id}-{attempt}"
        if not _JOB.fullmatch(name):
            raise ValueError("invalid vessel run identity or attempt")
        return name

    @staticmethod
    def _require_name(name: str) -> None:
        if not _JOB.fullmatch(name):
            raise ValueError("job is not owned by the vessel Jobs adapter")

    def job_spec(
        self,
        name: str,
        *,
        identity: Mapping[str, Any],
        step: str,
        image: str,
        entrypoint: list[str],
        config: Mapping[str, Any],
        profile: VesselJobProfile,
        staleness_timeout_seconds: int,
    ) -> GpuJobSpec:
        """A single-GPU vessel worker job on ``profile``'s resources."""
        return GpuJobSpec(
            name=name,
            source="geonemo-services-vessel-detection",
            identity=identity,
            step=step,
            image=image,
            entrypoint=tuple(entrypoint),
            environment=(
                ("NEMO_JOB_PERSISTENT_JOB_STORAGE_PATH", "/job"),
                ("GEONEMO_VESSEL_WORKER_IMAGE", image),
            ),
            requests={"cpu": profile.cpu_request, "memory": profile.memory_request},
            limits={"cpu": profile.cpu_limit, "memory": profile.memory_limit},
            config=config,
            staleness_timeout_seconds=staleness_timeout_seconds,
        )

    def _lookup(self, name: str, http_message: str):
        """The Platform job, translating port errors into this adapter's messages."""
        try:
            record = self.jobs.get(name)
        except GpuJobUnavailableError as exc:
            raise VesselJobsError(str(exc)) from exc
        except GpuJobError as exc:
            raise VesselJobsError(http_message.format(status=exc.status_code)) from exc
        if record is None:
            raise VesselJobsError(http_message.format(status=404))
        return record

    def _stage(
        self,
        job_name: str,
        run_id: str,
        manifest: WorkerManifest,
        profile: VesselJobProfile,
        *,
        job_root: Path | None = None,
    ) -> tuple[str, dict[str, Any]]:
        request = self._input_request(run_id, manifest, profile)
        job_root = job_root or self.staging_root / "jobs" / self.workspace / job_name
        input_root = job_root / "input"
        product_root = input_root / "product"
        product_root.mkdir(parents=True, exist_ok=True)
        for asset in manifest.assets:
            relative = PurePosixPath(asset.relative_path)
            if relative.is_absolute() or ".." in relative.parts:
                raise VesselJobsError(
                    "worker manifest contains an unsafe relative path", retryable=False
                )
            target = product_root.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            total = 0
            with asset.path.open("rb") as source, target.open("wb") as destination:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    total += len(chunk)
                    destination.write(chunk)
            if total != asset.byte_size or digest.hexdigest() != asset.sha256:
                target.unlink(missing_ok=True)
                raise VesselJobsError("catalog asset changed during staging", retryable=False)
        encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
        (input_root / "request.json").write_bytes(encoded)
        return hashlib.sha256(encoded).hexdigest(), request

    @staticmethod
    def _input_request(run_id: str, manifest: WorkerManifest, profile: VesselJobProfile) -> dict:
        product_upper = f"{manifest.product_type} {manifest.canonical_product_name}".upper()
        match = _S2_BASELINE.search(manifest.canonical_product_name.upper())
        if manifest.sensor is VesselSensor.SENTINEL_2 and match is None:
            raise VesselJobsError("S2 product metadata has no processing baseline", retryable=False)
        request = {
            "schema_version": "vessel-worker-input/v1",
            "run_id": run_id,
            "profile": profile.name,
            "sensor": manifest.sensor.value,
            "source": {
                "collection": manifest.source.collection,
                "record_id": manifest.source.record_id,
                "canonical_product_name": manifest.canonical_product_name,
                "product_type": manifest.product_type,
                "inventory_sha256": manifest.inventory_sha256,
                "tree_sha256": manifest.tree_sha256,
            },
            "processing_level": (
                "GRD"
                if manifest.sensor is VesselSensor.SENTINEL_1
                else "L2A"
                if "MSI2A" in product_upper or "L2A" in product_upper
                else "L1C"
            ),
            "processing_baseline": (
                int(match.group(1))
                if manifest.sensor is VesselSensor.SENTINEL_2 and match is not None
                else None
            ),
            "assets": [
                asset.model_dump(mode="json", exclude={"path"}) for asset in manifest.assets
            ],
        }
        return request

    @classmethod
    def request_digest(
        cls, run_id: str, manifest: WorkerManifest, profile: VesselJobProfile
    ) -> str:
        """Fingerprint before staging so duplicate submissions never rewrite live inputs."""
        encoded = json.dumps(
            cls._input_request(run_id, manifest, profile), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def submit(self, run_id: str, attempt: int, manifest: WorkerManifest) -> VesselJob:
        if manifest.sensor is VesselSensor.SENTINEL_1:
            validate_s1_manifest(manifest)
        profile = self.profiles[manifest.sensor]
        name = self.job_name(run_id, manifest.sensor, attempt)
        digest, request = self._stage(name, run_id, manifest, profile)
        job = self.job_spec(
            name,
            identity={
                "schema": "vessel-job/v1",
                "run_id": run_id,
                "profile": profile.name,
                "input_sha256": digest,
            },
            step="detect-vessels",
            image=profile.image,
            entrypoint=_WORKER_ENTRYPOINT,
            config=request,
            profile=profile,
            staleness_timeout_seconds=profile.timeout_seconds,
        )
        try:
            record = self.jobs.submit(job)
        except GpuJobReconcileError as exc:
            raise VesselJobsError("idempotent vessel job could not be reconciled") from exc
        except GpuJobUnavailableError as exc:
            raise VesselJobsError(str(exc)) from exc
        except GpuJobError as exc:
            raise VesselJobsError(
                f"Platform vessel job submission returned HTTP {exc.status_code}"
            ) from exc
        if not record.created:
            spec = record.identity
            if (
                not isinstance(spec, Mapping)
                or spec.get("input_sha256") != digest
                or spec.get("run_id") != run_id
            ):
                raise VesselJobsError("vessel job name belongs to different input", retryable=False)
        status = record.status
        if status not in _STATUS:
            raise VesselJobsError("Platform Jobs returned an invalid status")
        return VesselJob(name=name, status=status, input_sha256=digest)

    def get_status(self, name: str) -> str:
        self._require_name(name)
        status = self._lookup(name, "Platform vessel status returned HTTP {status}").status
        if status not in _STATUS:
            raise VesselJobsError("Platform Jobs returned an invalid status")
        return status

    def validate_job_profile(
        self, name: str, sensor: VesselSensor, run_id: str, input_sha256: str
    ) -> None:
        """Distinguish a deployment handover from untrusted result provenance.

        Only Platform's immutable submitted specification can establish that
        the image changed. A worker result cannot authorize its own retry.
        """
        self._require_name(name)
        token = "s1" if sensor is VesselSensor.SENTINEL_1 else "s2"
        if not name.startswith(f"geonemo-vsl-{token}-{uuid.UUID(run_id).hex}-"):
            raise VesselJobsError("vessel job identity changed", retryable=False)
        record = self._lookup(name, "Platform vessel submission profile is unavailable")
        try:
            submitted = self.jobs.submission(record)
            spec = submitted.identity
            image = submitted.image
            injected_images = [
                value
                for variable, value in submitted.environment
                if variable == "GEONEMO_VESSEL_WORKER_IMAGE"
            ]
            valid = (
                spec["schema"] == "vessel-job/v1"
                and spec["run_id"] == run_id
                and spec["input_sha256"] == input_sha256
                and spec["profile"] == self.profiles[sensor].name
                and submitted.steps == 1
                and submitted.step == "detect-vessels"
                and _DIGEST_IMAGE.fullmatch(image)
                and injected_images == [image]
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise VesselJobsError("vessel submission profile is invalid", retryable=False) from exc
        if not valid:
            raise VesselJobsError("vessel submission profile is inconsistent", retryable=False)
        if image != self.profiles[sensor].image:
            raise VesselJobProfileChangedError(
                "submitted worker image was replaced by deployment; retry on the current profile"
            )

    def cancel(self, name: str) -> str:
        current = self.get_status(name)
        if current in _TERMINAL:
            return current
        try:
            self.jobs.cancel(name)
        except GpuJobUnavailableError as exc:
            raise VesselJobsError(str(exc)) from exc
        except GpuJobError as exc:
            raise VesselJobsError(
                f"Platform vessel cancellation returned HTTP {exc.status_code}"
            ) from exc
        return "cancelling"

    def download_result(self, name: str) -> VesselDetectionResult:
        self._require_name(name)
        job_root = (self.staging_root / "jobs" / self.workspace / name).resolve()
        candidate = job_root / "output" / "result.json"
        try:
            result_path = candidate.resolve(strict=True)
        except (FileNotFoundError, RuntimeError) as exc:
            raise VesselJobsError(
                "vessel job did not produce a persistent result", retryable=False
            ) from exc
        if (
            candidate.is_symlink()
            or not result_path.is_relative_to(job_root)
            or not result_path.is_file()
        ):
            raise VesselJobsError("vessel result path is invalid", retryable=False)
        try:
            if result_path.stat().st_size > _MAX_RESULT_BYTES:
                raise VesselJobsError("vessel result exceeds the download bound", retryable=False)
            content = result_path.read_bytes()
        except VesselJobsError:
            raise
        except OSError as exc:
            raise VesselJobsError("persistent vessel result read failed") from exc
        if len(content) > _MAX_RESULT_BYTES:
            raise VesselJobsError("vessel result exceeds the download bound", retryable=False)
        try:
            return VesselDetectionResult.model_validate_json(content)
        except Exception as exc:
            raise VesselJobsError("persistent vessel result is invalid", retryable=False) from exc

    def close(self) -> None:
        self.client.close()


__all__ = [
    "SdkNeMoPlatformVesselJobsClient",
    "VesselJob",
    "VesselJobProfile",
    "VesselJobsClient",
    "VesselJobsError",
]
