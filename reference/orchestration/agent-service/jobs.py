# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded internal port over NeMo Platform's native Agent and Jobs contracts.

This module deliberately defines no FastAPI router. Product APIs may call this
port only after resolving a GeoNeMo registration to a server-owned Platform
Agent/environment target; callers cannot provide a generic Job spec, image,
profile, workspace, extension, mount, command, or resource request.
"""

from __future__ import annotations

import copy
import hashlib
import re
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from geonemo.client.telemetry_sanitization import sanitize_text

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_JOB = re.compile(r"^geonemo-agent-[a-z0-9-]{1,80}-[0-9a-f]{20}$")
_TERMINAL = {"cancelled", "completed", "error"}
_STATUS = {
    "created",
    "pending",
    "active",
    "cancelled",
    "cancelling",
    "error",
    "completed",
    "paused",
    "pausing",
    "resuming",
}
_RESULTS = {
    "input_workdir",
    "output_workdir",
    "output_artifacts",
    "fabric_run_result",
    "fabric_error",
}
_MAX_INPUT_BYTES = 65_536
_MAX_LOG_LIMIT = 500
_MAX_CURSOR_BYTES = 512
_MAX_RESULT_BYTES = 512 * 1024 * 1024


class _JobsResults(Protocol):
    with_streaming_response: Any

    def list(self, name: str, *, workspace: str) -> Any: ...


class _JobsResource(Protocol):
    results: _JobsResults

    def retrieve(self, name: str, *, workspace: str) -> Any: ...

    def get_status(self, name: str, *, workspace: str) -> Any: ...

    def get_logs(
        self,
        name: str,
        *,
        workspace: str,
        limit: int,
        page_cursor: str | None = None,
    ) -> Any: ...

    def cancel(self, name: str, *, workspace: str) -> Any: ...


class _PlatformSdk(Protocol):
    jobs: _JobsResource


@dataclass(frozen=True)
class RegisteredAgentJobTarget:
    """Server-owned native execution target resolved from a GeoNeMo registration."""

    registration_id: str
    platform_agent_name: str
    environment: Mapping[str, object]


@dataclass(frozen=True)
class AgentJob:
    name: str
    status: str


@dataclass(frozen=True)
class AgentJobLog:
    timestamp: str
    step: str
    task: str
    message: str


@dataclass(frozen=True)
class AgentJobLogPage:
    items: tuple[AgentJobLog, ...]
    next_cursor: str | None


@dataclass(frozen=True)
class AgentJobResult:
    name: str
    created_at: str | None
    updated_at: str | None


class NeMoPlatformJobsError(RuntimeError):
    pass


def _value(payload: Any, name: str, default: Any = None) -> Any:
    if isinstance(payload, Mapping):
        return payload.get(name, default)
    return getattr(payload, name, default)


def _items(payload: Any) -> list[Any]:
    data = _value(payload, "data")
    if data is None and not isinstance(payload, Mapping):
        data = payload
    if isinstance(data, (list, tuple)):
        return list(data)
    try:
        return list(data)
    except TypeError as exc:
        raise NeMoPlatformJobsError("Platform Jobs returned an invalid collection") from exc


def _timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)[:128]


def _status(payload: Any) -> str:
    value = str(_value(payload, "status", "")).casefold()
    if value not in _STATUS:
        raise NeMoPlatformJobsError("Platform Jobs returned an invalid status")
    return value


class SdkNeMoPlatformJobsClient:
    """Narrow adapter using the official SDK for standard Jobs operations."""

    def __init__(
        self,
        *,
        sdk: _PlatformSdk,
        native_client: httpx.Client,
        endpoint: str,
        targets: Mapping[str, RegisteredAgentJobTarget],
        workspace: str = "default",
        poll_seconds: float = 0.5,
        cancel_timeout_seconds: float = 30.0,
        sleep: Any = time.sleep,
    ) -> None:
        if not _ID.fullmatch(workspace):
            raise ValueError("invalid server-selected Platform workspace")
        self.sdk = sdk
        self.native_client = native_client
        self.endpoint = endpoint.rstrip("/")
        self.workspace = workspace
        self.poll_seconds = max(0.01, min(float(poll_seconds), 5.0))
        self.cancel_timeout_seconds = max(1.0, min(float(cancel_timeout_seconds), 60.0))
        self.sleep = sleep
        self.targets: dict[str, RegisteredAgentJobTarget] = {}
        for key, target in targets.items():
            if key != target.registration_id or not _ID.fullmatch(key):
                raise ValueError("invalid registered Agent target identifier")
            if not _ID.fullmatch(target.platform_agent_name):
                raise ValueError("invalid registered Platform Agent name")
            environment = copy.deepcopy(dict(target.environment))
            environment_spec = environment.get("environment_spec")
            compute_spec = environment.get("compute_spec")
            if (
                not isinstance(environment_spec, Mapping)
                or environment_spec.get("provider") != "local"
            ):
                raise ValueError("registered Agent environment must use local Fabric")
            if not isinstance(compute_spec, Mapping):
                raise ValueError("registered Agent target requires server-owned compute")
            resources = compute_spec.get("resources")
            if (
                not isinstance(resources, Mapping)
                or resources.get("requests")
                != {
                    "cpu": "1",
                    "memory": "1Gi",
                }
                or resources.get("limits")
                != {
                    "cpu": "4",
                    "memory": "8Gi",
                }
            ):
                raise ValueError("registered Agent target has unreviewed compute resources")
            self.targets[key] = RegisteredAgentJobTarget(
                registration_id=key,
                platform_agent_name=target.platform_agent_name,
                environment=environment,
            )

    @staticmethod
    def _job_name(registration_id: str, idempotency_key: str) -> str:
        if not _ID.fullmatch(idempotency_key):
            raise ValueError("invalid idempotency key")
        stem = re.sub(r"[^a-z0-9]+", "-", registration_id.casefold()).strip("-")[:40]
        digest = hashlib.sha256(f"{registration_id}\0{idempotency_key}".encode()).hexdigest()[:20]
        return f"geonemo-agent-{stem}-{digest}"

    @staticmethod
    def _require_job_name(name: str) -> None:
        if not _JOB.fullmatch(name):
            raise ValueError("job is not owned by the bounded Agent Jobs adapter")

    @staticmethod
    def _sdk_call(operation: str, call: Any) -> Any:
        try:
            return call()
        except NeMoPlatformJobsError:
            raise
        except Exception as exc:
            raise NeMoPlatformJobsError(f"Platform Jobs {operation} failed") from exc

    @staticmethod
    def _validate_existing_execution(
        payload: Any,
        *,
        target: RegisteredAgentJobTarget,
        input_text: str,
        timeout_seconds: int,
    ) -> None:
        spec = _value(payload, "spec")
        request = spec.get("request") if isinstance(spec, Mapping) else None
        environment = request.get("environment") if isinstance(request, Mapping) else None
        environment_spec = (
            environment.get("environment_spec") if isinstance(environment, Mapping) else None
        )
        compute_spec = environment.get("compute_spec") if isinstance(environment, Mapping) else None
        target_compute = target.environment.get("compute_spec")
        target_resources = (
            target_compute.get("resources") if isinstance(target_compute, Mapping) else None
        )
        existing_timeout = request.get("timeout_seconds") if isinstance(request, Mapping) else None
        if (
            _value(payload, "source") != "nemo-agents-plugin-execute"
            or not isinstance(request, Mapping)
            or request.get("agent") != target.platform_agent_name
            or request.get("input") != input_text
            or not isinstance(existing_timeout, (int, float))
            or existing_timeout != timeout_seconds
            or not isinstance(environment_spec, Mapping)
            or environment_spec.get("provider") != "local"
            or not isinstance(compute_spec, Mapping)
            or compute_spec.get("resources") != target_resources
        ):
            raise NeMoPlatformJobsError(
                "idempotent Agent job name belongs to a different execution"
            )

    def execute_agent(
        self,
        registration_id: str,
        input_text: str,
        *,
        idempotency_key: str,
        timeout_seconds: int = 3600,
    ) -> AgentJob:
        target = self.targets.get(registration_id)
        if target is None:
            raise ValueError("unknown registered Agent target")
        if not isinstance(input_text, str) or not input_text.strip():
            raise ValueError("Agent input must not be empty")
        if len(input_text.encode("utf-8")) > _MAX_INPUT_BYTES:
            raise ValueError("Agent input exceeds the bounded request size")
        if not 60 <= timeout_seconds <= 3600:
            raise ValueError("Agent timeout must be between 60 and 3600 seconds")
        name = self._job_name(registration_id, idempotency_key)
        path = f"/apis/agents/v2/workspaces/{quote(self.workspace, safe='')}/jobs/execute"
        try:
            response = self.native_client.post(
                self.endpoint + path,
                json={
                    "name": name,
                    "profile": "default",
                    "spec": {
                        "agent": target.platform_agent_name,
                        "input": input_text,
                        "environment": copy.deepcopy(dict(target.environment)),
                        "timeout_seconds": timeout_seconds,
                    },
                },
            )
        except httpx.RequestError as exc:
            raise NeMoPlatformJobsError("private NeMo Platform is unavailable") from exc
        if response.status_code == 409:
            existing = self._sdk_call(
                "retrieve",
                lambda: self.sdk.jobs.retrieve(name, workspace=self.workspace),
            )
            self._validate_existing_execution(
                existing,
                target=target,
                input_text=input_text,
                timeout_seconds=timeout_seconds,
            )
            return AgentJob(name=name, status=_status(existing))
        if response.status_code not in {200, 201, 202}:
            raise NeMoPlatformJobsError(
                f"native Agent execution returned HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise NeMoPlatformJobsError(
                "native Agent execution returned an invalid response"
            ) from exc
        return AgentJob(name=name, status=_status(payload))

    def get_job(self, name: str) -> AgentJob:
        self._require_job_name(name)
        payload = self._sdk_call(
            "retrieve",
            lambda: self.sdk.jobs.retrieve(name, workspace=self.workspace),
        )
        return AgentJob(name=name, status=_status(payload))

    def get_job_status(self, name: str) -> str:
        self._require_job_name(name)
        return _status(
            self._sdk_call(
                "status",
                lambda: self.sdk.jobs.get_status(name, workspace=self.workspace),
            )
        )

    def tail_job_logs(
        self,
        name: str,
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> AgentJobLogPage:
        self._require_job_name(name)
        if not 1 <= limit <= _MAX_LOG_LIMIT:
            raise ValueError("log limit must be between 1 and 500")
        if cursor is not None and len(cursor.encode("utf-8")) > _MAX_CURSOR_BYTES:
            raise ValueError("log cursor is too large")
        kwargs: dict[str, Any] = {"workspace": self.workspace, "limit": limit}
        if cursor is not None:
            kwargs["page_cursor"] = cursor
        payload = self._sdk_call(
            "logs",
            lambda: self.sdk.jobs.get_logs(name, **kwargs),
        )
        logs = tuple(
            AgentJobLog(
                timestamp=_timestamp(_value(row, "timestamp")) or "",
                step=str(_value(row, "job_step", ""))[:128],
                task=str(_value(row, "job_task", ""))[:128],
                message=sanitize_text(str(_value(row, "message", ""))),
            )
            for row in _items(payload)
        )
        next_cursor = _value(payload, "next_page_cursor") or _value(payload, "next_cursor")
        if next_cursor is not None:
            next_cursor = str(next_cursor)
            if len(next_cursor.encode("utf-8")) > _MAX_CURSOR_BYTES:
                raise NeMoPlatformJobsError("Platform Jobs returned an oversized cursor")
        return AgentJobLogPage(items=logs, next_cursor=next_cursor)

    def list_job_results(self, name: str) -> tuple[AgentJobResult, ...]:
        self._require_job_name(name)
        payload = self._sdk_call(
            "result listing",
            lambda: self.sdk.jobs.results.list(name, workspace=self.workspace),
        )
        results: list[AgentJobResult] = []
        for row in _items(payload):
            result_name = str(_value(row, "name", ""))
            if result_name not in _RESULTS:
                raise NeMoPlatformJobsError("Platform returned an unrecognized Agent result")
            results.append(
                AgentJobResult(
                    name=result_name,
                    created_at=_timestamp(_value(row, "created_at")),
                    updated_at=_timestamp(_value(row, "updated_at")),
                )
            )
        return tuple(results)

    def download_job_result(
        self,
        name: str,
        result_name: str,
        *,
        chunk_size: int = 64 * 1024,
    ) -> Iterator[bytes]:
        self._require_job_name(name)
        if result_name not in _RESULTS:
            raise ValueError("unrecognized Agent result name")
        if not 1024 <= chunk_size <= 1024 * 1024:
            raise ValueError("result chunk size is outside the supported bounds")
        total = 0
        try:
            streaming = self.sdk.jobs.results.with_streaming_response.download(
                result_name,
                job=name,
                workspace=self.workspace,
            )
            with streaming as response:
                for chunk in response.iter_bytes(chunk_size=chunk_size):
                    total += len(chunk)
                    if total > _MAX_RESULT_BYTES:
                        raise NeMoPlatformJobsError("Agent result exceeds the download bound")
                    if chunk:
                        yield chunk
        except NeMoPlatformJobsError:
            raise
        except Exception as exc:
            raise NeMoPlatformJobsError("Platform Jobs result download failed") from exc

    def cancel_job(self, name: str) -> str:
        self._require_job_name(name)
        current = self.get_job_status(name)
        if current in _TERMINAL:
            return current
        self._sdk_call(
            "cancel",
            lambda: self.sdk.jobs.cancel(name, workspace=self.workspace),
        )
        deadline = time.monotonic() + self.cancel_timeout_seconds
        while time.monotonic() < deadline:
            current = self.get_job_status(name)
            if current in _TERMINAL:
                return current
            self.sleep(self.poll_seconds)
        raise NeMoPlatformJobsError("Agent job cancellation did not become terminal")


__all__ = [
    "AgentJob",
    "AgentJobLog",
    "AgentJobLogPage",
    "AgentJobResult",
    "NeMoPlatformJobsError",
    "RegisteredAgentJobTarget",
    "SdkNeMoPlatformJobsClient",
]
