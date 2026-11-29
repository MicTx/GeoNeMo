# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The GPU job backend port (design decision 8) and its NeMo Platform Jobs adapter.

A tool family describes one GPU job as a ``GpuJobSpec``: its image, entrypoint,
environment, resources and immutable config, and the identity it reads back to reconcile
a retried submission. A ``GpuJobBackend`` runs it. NeMo Platform Jobs (``/apis/jobs/v2``)
is the adapter today, so tool families never build Platform request bodies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote

import httpx

JOB_STATUSES = frozenset(
    {"created", "pending", "active", "cancelled", "cancelling", "error", "failed", "completed"}
)
TERMINAL_JOB_STATUSES = frozenset({"cancelled", "error", "failed", "completed"})


class GpuJobError(RuntimeError):
    """A GPU job call failed; ``status_code`` is the backend's HTTP status, if it sent one."""

    def __init__(
        self, message: str, *, status_code: int | None = None, retryable: bool = True
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class GpuJobUnavailableError(GpuJobError):
    """The backend could not be reached."""


class GpuJobReconcileError(GpuJobError):
    """A job with the same name exists, but it could not be read back."""


class GpuJobBusyError(GpuJobError):
    """The GPU capacity is busy; the run waits without spending an attempt."""


class GpuJobProfileChangedError(GpuJobError):
    """The job's worker profile was replaced by a deployment; retry on the current one."""


@dataclass(frozen=True)
class GpuJobSpec:
    """One single-step GPU job, as a tool family describes it."""

    name: str
    source: str
    identity: Mapping[str, Any]
    step: str
    image: str
    entrypoint: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    requests: Mapping[str, str]
    limits: Mapping[str, str]
    config: Mapping[str, Any]
    staleness_timeout_seconds: int
    gpus: int = 1
    shm_size: str = "1Gi"


@dataclass(frozen=True)
class GpuJobRecord:
    """A job as the backend reports it. ``created`` is False when it already existed."""

    name: str
    status: str
    identity: Any
    payload: Any
    created: bool = True


@dataclass(frozen=True)
class SubmittedGpuJob:
    """What was actually submitted for a job, read back from the backend."""

    identity: Mapping[str, Any]
    steps: int
    step: str
    image: str
    environment: tuple[tuple[str, str], ...]


class GpuJobBackend(Protocol):
    def submit(self, job: GpuJobSpec) -> GpuJobRecord: ...

    def get(self, name: str) -> GpuJobRecord | None: ...

    def submission(self, record: GpuJobRecord) -> SubmittedGpuJob: ...

    def cancel(self, name: str) -> None: ...

    def close(self) -> None: ...


def _value(payload: Any, name: str, default: Any = None) -> Any:
    if isinstance(payload, Mapping):
        return payload.get(name, default)
    return getattr(payload, name, default)


class PlatformJobsBackend:
    """The GPU job port over one NeMo Platform workspace's Jobs API."""

    def __init__(self, client: httpx.Client, *, endpoint: str, workspace: str) -> None:
        self.client = client
        self.endpoint = endpoint.rstrip("/")
        self.workspace = workspace

    def _path(self, name: str | None = None, suffix: str = "") -> str:
        path = f"/apis/jobs/v2/workspaces/{quote(self.workspace, safe='')}/jobs"
        if name is not None:
            path += f"/{quote(name, safe='')}"
        return path + suffix

    def _request(
        self, method: str, path: str, *, json_body: dict[str, Any] | None = None
    ) -> httpx.Response:
        try:
            return self.client.request(method, self.endpoint + path, json=json_body)
        except httpx.RequestError as exc:
            raise GpuJobUnavailableError("private NeMo Platform is unavailable") from exc

    @staticmethod
    def _record(name: str, payload: Any, *, created: bool, default_status: str) -> GpuJobRecord:
        status = str(_value(payload, "status", default_status)).casefold()
        return GpuJobRecord(name, status, _value(payload, "spec"), payload, created)

    @staticmethod
    def body(job: GpuJobSpec) -> dict[str, Any]:
        """The Platform request for ``job``."""
        return {
            "name": job.name,
            "source": job.source,
            "spec": dict(job.identity),
            "platform_spec": {
                "steps": [
                    {
                        "name": job.step,
                        "environment": [
                            {"name": name, "value": value} for name, value in job.environment
                        ],
                        "executor": {
                            "provider": "gpu",
                            "profile": "default",
                            # Platform 0.5 explicitly replaces the image's Docker
                            # ENTRYPOINT. Carry the reviewed entrypoint in the server-owned
                            # spec so its jobs launcher always receives an executable command.
                            "container": {"image": job.image, "entrypoint": list(job.entrypoint)},
                            "resources": {
                                "requests": dict(job.requests),
                                "limits": dict(job.limits),
                                "num_nodes": 1,
                                "num_gpus": job.gpus,
                                "shm_size": job.shm_size,
                            },
                        },
                        # Platform writes this immutable config into its read-only task
                        # config volume; the job validates it.
                        "config": dict(job.config),
                        "lifecycle": {"staleness_timeout_seconds": job.staleness_timeout_seconds},
                    },
                ]
            },
        }

    def submit(self, job: GpuJobSpec) -> GpuJobRecord:
        """Create ``job``. A job that already exists under its name is read back instead."""
        response = self._request("POST", self._path(), json_body=self.body(job))
        if response.status_code == 409:
            existing = self._request("GET", self._path(job.name))
            if existing.status_code != 200:
                raise GpuJobReconcileError(
                    "existing GPU job could not be read back", status_code=existing.status_code
                )
            return self._record(job.name, existing.json(), created=False, default_status="created")
        if response.status_code not in {200, 201, 202}:
            raise GpuJobError(
                f"GPU job submission returned HTTP {response.status_code}",
                status_code=response.status_code,
            )
        return self._record(job.name, response.json(), created=True, default_status="created")

    def get(self, name: str) -> GpuJobRecord | None:
        """The job, or None when the backend has no job of that name."""
        response = self._request("GET", self._path(name))
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise GpuJobError(
                f"GPU job lookup returned HTTP {response.status_code}",
                status_code=response.status_code,
            )
        return self._record(name, response.json(), created=False, default_status="")

    def submission(self, record: GpuJobRecord) -> SubmittedGpuJob:
        """Read the submitted step back; raises KeyError, IndexError or TypeError if malformed."""
        steps = record.payload["platform_spec"]["steps"]
        step = steps[0]
        return SubmittedGpuJob(
            identity=record.payload["spec"],
            steps=len(steps),
            step=step["name"],
            image=step["executor"]["container"]["image"],
            environment=tuple((item["name"], item.get("value")) for item in step["environment"]),
        )

    def cancel(self, name: str) -> None:
        response = self._request("POST", self._path(name, "/cancel"), json_body={})
        if response.status_code not in {200, 202, 204}:
            raise GpuJobError(
                f"GPU job cancellation returned HTTP {response.status_code}",
                status_code=response.status_code,
            )

    def close(self) -> None:
        self.client.close()


__all__ = [
    "JOB_STATUSES",
    "TERMINAL_JOB_STATUSES",
    "GpuJobBackend",
    "GpuJobBusyError",
    "GpuJobError",
    "GpuJobProfileChangedError",
    "GpuJobReconcileError",
    "GpuJobRecord",
    "GpuJobSpec",
    "GpuJobUnavailableError",
    "PlatformJobsBackend",
    "SubmittedGpuJob",
]
