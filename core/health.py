# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declarative service probes and persisted health record types."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol
from uuid import uuid4

import httpx

from geonemo.client.operational_records import copy_context_callable, normalize_timestamp
from geonemo.client.telemetry_sanitization import (
    sanitize_status_detail,
    sanitize_text,
    truncate_utf8,
)

_PROBE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_MAX_PROBE_TIMEOUT_SECONDS = 4.0
_MAX_AGGREGATE_DEADLINE_SECONDS = 4.0
_MAX_PROBE_WORKERS = 16


class ProbeState(StrEnum):
    READY = "ready"
    DEGRADED = "degraded"
    FAILED = "failed"
    DISABLED = "disabled"
    UNKNOWN = "unknown"


class IncidentStatus(StrEnum):
    OPEN = "open"
    CLOSED = "closed"


@dataclass(frozen=True)
class ServiceProbeResult:
    service_id: str
    display_name: str
    required: bool
    state: ProbeState
    observed_at: str
    latency_ms: float
    detail: str

    @property
    def ok(self) -> bool:
        return self.state is ProbeState.READY

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["state"] = self.state.value
        result["ok"] = self.ok
        return result


ProbeCallable = Callable[[], tuple[ProbeState, str]]


@dataclass(frozen=True)
class ServiceProbe:
    """One injected readiness dependency; construction performs no I/O."""

    service_id: str
    display_name: str
    required: bool
    probe: ProbeCallable
    enabled: bool = True
    timeout_seconds: float = 3.0

    def __post_init__(self) -> None:
        if not _PROBE_ID.fullmatch(self.service_id):
            raise ValueError(
                "service_id must be 1-128 lowercase letters, digits, dots, underscores, or hyphens"
            )
        display_name = sanitize_text(self.display_name, limit=128)
        if not display_name:
            raise ValueError("display_name must not be empty")
        object.__setattr__(self, "display_name", display_name)
        object.__setattr__(
            self,
            "timeout_seconds",
            max(0.001, min(float(self.timeout_seconds), _MAX_PROBE_TIMEOUT_SECONDS)),
        )


def _result(
    probe: ServiceProbe,
    state: ProbeState,
    detail: object,
    *,
    started: float,
) -> ServiceProbeResult:
    return ServiceProbeResult(
        service_id=probe.service_id,
        display_name=probe.display_name,
        required=probe.required,
        state=state,
        observed_at=datetime.now(UTC).isoformat(),
        latency_ms=round(max(0.0, (time.monotonic() - started) * 1_000), 3),
        detail=sanitize_status_detail(detail),
    )


def _run_probe(probe: ServiceProbe) -> ServiceProbeResult:
    started = time.monotonic()
    try:
        state, detail = probe.probe()
    except Exception as exc:  # noqa: BLE001 - target failures are observations
        return _result(probe, ProbeState.FAILED, type(exc).__name__, started=started)
    if not isinstance(state, ProbeState):
        return _result(probe, ProbeState.FAILED, "invalid probe state", started=started)
    return _result(probe, state, detail, started=started)


def probe_component(component: Any) -> tuple[ProbeState, str]:
    """Probe a store or client by its ``ping``, ``healthcheck`` or ``get_collections``."""
    if component is None:
        raise RuntimeError("component unavailable")
    for method_name in ("ping", "healthcheck"):
        method = getattr(component, method_name, None)
        if method is None:
            continue
        result = method()
        if result is False:
            return ProbeState.FAILED, "RuntimeError"
        return ProbeState.READY, "database query succeeded"
    client = getattr(component, "client", None)
    get_collections = getattr(client, "get_collections", None)
    if get_collections is not None:
        get_collections()
        return ProbeState.READY, "database query succeeded"
    return ProbeState.READY, "database query succeeded"


def run_probes(
    probes: list[ServiceProbe] | tuple[ServiceProbe, ...],
    *,
    deadline_seconds: float = 4.0,
    max_workers: int = 4,
) -> list[ServiceProbeResult]:
    """Run enabled probes concurrently and convert failures/timeouts to data."""

    service_ids = [probe.service_id for probe in probes]
    if len(service_ids) != len(set(service_ids)):
        raise ValueError("service probe IDs must be unique")
    ordered: dict[str, ServiceProbeResult] = {}
    enabled = [probe for probe in probes if probe.enabled]
    for probe in probes:
        if not probe.enabled:
            ordered[probe.service_id] = _result(
                probe,
                ProbeState.DISABLED,
                "disabled by configuration",
                started=time.monotonic(),
            )
    if not enabled:
        return [ordered[probe.service_id] for probe in probes]

    executor = ThreadPoolExecutor(
        max_workers=max(1, min(max_workers, len(enabled), _MAX_PROBE_WORKERS))
    )
    try:
        futures: dict[Future[ServiceProbeResult], ServiceProbe] = {}
        submitted_at: dict[Future[ServiceProbeResult], float] = {}
        for probe in enabled:
            future = executor.submit(copy_context_callable(_run_probe, probe))
            futures[future] = probe
            submitted_at[future] = time.monotonic()

        aggregate_deadline = time.monotonic() + max(
            0.001,
            min(float(deadline_seconds), _MAX_AGGREGATE_DEADLINE_SECONDS),
        )
        pending = set(futures)
        while pending:
            now = time.monotonic()
            for future in tuple(pending):
                probe = futures[future]
                if now - submitted_at[future] < probe.timeout_seconds:
                    continue
                future.cancel()
                ordered[probe.service_id] = _result(
                    probe,
                    ProbeState.UNKNOWN,
                    "probe timeout exceeded",
                    started=submitted_at[future],
                )
                pending.remove(future)
            if not pending:
                break

            remaining = aggregate_deadline - time.monotonic()
            if remaining <= 0:
                for future in pending:
                    probe = futures[future]
                    future.cancel()
                    ordered[probe.service_id] = _result(
                        probe,
                        ProbeState.UNKNOWN,
                        "aggregate probe deadline exceeded",
                        started=submitted_at[future],
                    )
                pending.clear()
                break

            until_next_timeout = min(
                max(
                    0.0,
                    futures[future].timeout_seconds - (time.monotonic() - submitted_at[future]),
                )
                for future in pending
            )
            done, _ = wait(
                pending,
                timeout=min(remaining, until_next_timeout),
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                probe = futures[future]
                try:
                    ordered[probe.service_id] = future.result()
                except Exception as exc:  # noqa: BLE001 - defensive future boundary
                    ordered[probe.service_id] = _result(
                        probe,
                        ProbeState.FAILED,
                        type(exc).__name__,
                        started=submitted_at[future],
                    )
                pending.remove(future)
        return [ordered[probe.service_id] for probe in probes]
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def readiness_status(results: list[ServiceProbeResult]) -> ProbeState:
    enabled = [result for result in results if result.state is not ProbeState.DISABLED]
    if any(
        result.required and result.state in {ProbeState.FAILED, ProbeState.UNKNOWN}
        for result in enabled
    ):
        return ProbeState.FAILED
    if any(result.state is not ProbeState.READY for result in enabled):
        return ProbeState.DEGRADED
    return ProbeState.READY


def readiness_payload(results: list[ServiceProbeResult]) -> dict[str, object]:
    status = readiness_status(results)
    return {
        "status": status.value,
        "ready": status is not ProbeState.FAILED,
        "observed_at": datetime.now(UTC).isoformat(),
        "services": [result.to_dict() for result in results],
    }


def probe_http_endpoint(url: str, *, timeout_seconds: float = 3.0) -> tuple[ProbeState, str]:
    """Probe an HTTP endpoint without reading or retaining its response body or URL."""

    timeout = max(0.001, min(float(timeout_seconds), _MAX_PROBE_TIMEOUT_SECONDS))
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        with client.stream("GET", url) as response:
            status_code = response.status_code
    state = ProbeState.READY if status_code < 400 else ProbeState.FAILED
    return state, f"HTTP {status_code}"


def probe_gkb_projection(
    catalog: Any,
    *,
    now: datetime | None = None,
) -> tuple[ProbeState, str]:
    """Summarize projection backlog and worker freshness without exposing payloads."""

    if catalog is None:
        raise RuntimeError("projection catalog unavailable")
    payload = catalog.projection_health()
    dead = payload.get("dead_letters")
    if isinstance(dead, list) and dead:
        return ProbeState.DEGRADED, f"{len(dead)} dead-letter projection item(s)"
    pending = payload.get("pending_holes")
    pending_count = len(pending) if isinstance(pending, list) else 0
    if pending_count == 0:
        return ProbeState.READY, "no pending projection work"

    current = (now or datetime.now(UTC)).astimezone(UTC)
    workers = payload.get("workers")
    if isinstance(workers, list):
        for worker in workers:
            if not isinstance(worker, Mapping):
                continue
            raw = worker.get("heartbeat_at") or worker.get("lease_until")
            if raw is None:
                continue
            try:
                timestamp = normalize_timestamp(raw)
            except (TypeError, ValueError):
                continue
            if abs((current - datetime.fromisoformat(timestamp)).total_seconds()) <= 180:
                return (
                    ProbeState.READY,
                    f"{pending_count} pending item(s) with current worker activity",
                )
    return (
        ProbeState.DEGRADED,
        f"{pending_count} pending item(s) without current worker activity",
    )


def probe_gkb_maintenance(repository: Any) -> tuple[ProbeState, str]:
    """Report canonical filesystem reconciliation state without performing maintenance."""

    if repository is None:
        raise RuntimeError("canonical repository unavailable")
    orphan_count = max(0, int(repository.catalog_orphan_count()))
    if orphan_count:
        return ProbeState.DEGRADED, f"{orphan_count} catalog orphan(s) require maintenance"
    return ProbeState.READY, "no outstanding catalog maintenance"


def probe_gkb_writer_set(
    lease: Any,
    *,
    now: datetime | None = None,
) -> tuple[ProbeState, str]:
    """Inspect canonical-root ownership without acquiring or refreshing the lease."""

    if lease is None:
        raise RuntimeError("writer-set lease unavailable")
    state = lease.inspect(lease.root)
    if state is None or not state.is_active(now=now):
        return ProbeState.READY, "canonical root is available to configured writer set"
    if state.writer_set_id != lease.writer_set_id:
        return ProbeState.FAILED, "canonical root is owned by another active writer set"
    return ProbeState.READY, "configured writer set owns the canonical root"


@dataclass(frozen=True)
class ServiceObservation:
    id: str
    service_id: str
    container_id: str
    display_name: str
    required: bool
    state: ProbeState
    observed_at: str
    latency_ms: float
    detail: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", truncate_utf8(self.id or f"obs_{uuid4().hex}", 128))
        if not _PROBE_ID.fullmatch(self.service_id):
            raise ValueError("invalid observation service_id")
        container_id = self.container_id or self.service_id
        if not _PROBE_ID.fullmatch(container_id):
            raise ValueError("invalid observation container_id")
        object.__setattr__(self, "container_id", container_id)
        object.__setattr__(
            self,
            "display_name",
            sanitize_text(self.display_name or self.service_id, limit=128),
        )
        object.__setattr__(self, "state", ProbeState(self.state))
        object.__setattr__(self, "observed_at", normalize_timestamp(self.observed_at))
        latency = float(self.latency_ms)
        if not math.isfinite(latency) or latency < 0:
            raise ValueError("observation latency_ms must be finite and non-negative")
        object.__setattr__(self, "latency_ms", round(latency, 3))
        object.__setattr__(self, "detail", sanitize_status_detail(self.detail))

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> ServiceObservation:
        values = dict(payload)
        values.setdefault("id", f"obs_{uuid4().hex}")
        values.setdefault("container_id", values.get("service_id", ""))
        values.setdefault("display_name", values.get("service_id", ""))
        values.setdefault("required", False)
        values.setdefault("state", ProbeState.UNKNOWN)
        values.setdefault("observed_at", datetime.now(UTC).isoformat())
        values.setdefault("latency_ms", 0.0)
        values.setdefault("detail", "diagnostic detail omitted")
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in values.items() if key in allowed})

    @classmethod
    def from_probe_result(
        cls,
        result: ServiceProbeResult,
        *,
        container_id: str | None = None,
    ) -> ServiceObservation:
        return cls(
            id=f"obs_{uuid4().hex}",
            service_id=result.service_id,
            container_id=container_id or result.service_id,
            display_name=result.display_name,
            required=result.required,
            state=result.state,
            observed_at=result.observed_at,
            latency_ms=result.latency_ms,
            detail=result.detail,
        )

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["state"] = self.state.value
        return result


@dataclass(frozen=True)
class ServiceIncident:
    incident_id: str
    service_id: str
    opened_at: str
    detected_at: str
    recovered_at: str | None
    current_state: ProbeState
    worst_state: ProbeState
    status: IncidentStatus

    def __post_init__(self) -> None:
        object.__setattr__(self, "incident_id", truncate_utf8(self.incident_id, 512))
        if not _PROBE_ID.fullmatch(self.service_id):
            raise ValueError("invalid incident service_id")
        object.__setattr__(self, "opened_at", normalize_timestamp(self.opened_at))
        object.__setattr__(self, "detected_at", normalize_timestamp(self.detected_at))
        if self.recovered_at is not None:
            object.__setattr__(self, "recovered_at", normalize_timestamp(self.recovered_at))
        object.__setattr__(self, "current_state", ProbeState(self.current_state))
        object.__setattr__(self, "worst_state", ProbeState(self.worst_state))
        object.__setattr__(self, "status", IncidentStatus(self.status))

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["current_state"] = self.current_state.value
        result["worst_state"] = self.worst_state.value
        result["status"] = self.status.value
        return result


@dataclass(frozen=True)
class WindowStats:
    coverage: float
    availability: float | None
    proportions: dict[str, float]
    timeline: list[dict[str, str]]
    total_seconds: float
    observed_seconds: float
    ready_seconds: float


@dataclass(frozen=True)
class Page[T]:
    items: list[T]
    limit: int
    offset: int
    total: int


@dataclass(frozen=True)
class ServiceWindowSnapshot:
    latest: ServiceObservation | None
    stats: WindowStats


@dataclass(frozen=True)
class SummarySnapshot:
    last_cycle_at: datetime | None
    services: dict[str, ServiceWindowSnapshot]


# Incident queries cover at most this many days. Monitoring's telemetry store keeps a copy
# it no longer uses, because the live rollout fingerprints that module's constants (P27).
MAX_INCIDENT_RANGE_DAYS = 366


class StatusStore(Protocol):
    """Core's status store (``runtime.status_store``, ``status_store.py``).

    The health monitor records observations, background processes record heartbeats, and
    the status API and the readiness probes read them.
    """

    def ping(self) -> bool: ...

    def record_observations(
        self,
        observations: Iterable[ServiceObservation],
        *,
        cycle_at: str | datetime | None = None,
    ) -> None: ...

    def record_heartbeat(self, service_id: str, *, observed_at: datetime | None = None) -> None: ...

    def latest_heartbeat(self, service_id: str) -> datetime | None: ...

    def last_cycle_at(self) -> datetime | None: ...

    def latest_observation(self, service_id: str) -> ServiceObservation | None: ...

    def list_observations(
        self,
        service_id: str,
        *,
        from_time: str | datetime | None = None,
        to_time: str | datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ServiceObservation]: ...

    def window_stats(self, service_id: str, *, start: datetime, end: datetime) -> WindowStats: ...

    def summary_snapshot(
        self,
        service_ids: Iterable[str] | None = None,
        *,
        start: datetime,
        end: datetime,
    ) -> SummarySnapshot: ...

    def list_incidents(
        self,
        *,
        service_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        state: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[ServiceIncident]: ...

    def prune(self) -> dict[str, int]: ...


def rollup_status(services: list[dict[str, Any]]) -> ProbeState:
    """Aggregate enabled services without letting optional failure block readiness."""

    enabled = [item for item in services if item.get("enabled", True)]
    if not enabled:
        return ProbeState.DISABLED
    if any(
        item.get("required") and item.get("state") == ProbeState.FAILED.value for item in enabled
    ):
        return ProbeState.FAILED
    if any(item.get("state") == ProbeState.UNKNOWN.value for item in enabled):
        return ProbeState.UNKNOWN
    if any(
        item.get("state") in {ProbeState.DEGRADED.value, ProbeState.FAILED.value}
        for item in enabled
    ):
        return ProbeState.DEGRADED
    return ProbeState.READY
